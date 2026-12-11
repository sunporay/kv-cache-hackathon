# SPDX-License-Identifier: Apache-2.0
# KVzap predictor: NVIDIA/KVzap-linear-Qwen3-8B, Apache-2.0.
# https://huggingface.co/nvidia/KVzap-linear-Qwen3-8B
# Revision: bfb0a917d20bac7d66b10773b89442038c4c794c
# Local adaptation: global token budget (or KVzap threshold) + NVFP4 KV codec.
"""KVzap-Linear token selection + NVFP4 KV codec.

Upload this compress.py AND its assets.pt (the KVzap-Linear predictor, the same
file as kvzap_linear_int4/assets.pt).

Selection
  observe_prefill feeds each layer's attention-input hidden states to KVzap-Linear,
  which predicts a log importance score for every (layer, KV head, token). The first
  sink_tokens and the last recent_tokens tokens are always kept. The rest is chosen
  by one top-k over all layers and heads together, so heads keep different counts
  and the average is keep_ratio of the prompt. With threshold set, every token whose
  score reaches it is kept instead (the adaptive rule of the KVzap paper).

Codec (NVFP4)
  Every kept K and V vector is cut into blocks of 16 values along head_dim. A block
  stores one FP8 E4M3 scale and sixteen 4-bit E2M1 codes (0, 0.5, 1, 1.5, 2, 3, 4, 6
  and their negatives). One FP32 scale per layer and per K/V keeps the block scales
  inside the E4M3 range: 4.5 bits per value. Each block tries every magnitude in
  scale_targets as the image of its largest value and keeps the scale with the lower
  squared error. (6.0,) is textbook NVFP4; the decoder is the same either way.
  A lossless Huffman pass over the bytes follows.

Payload
  Per-head kept counts, the FP32 scales and one uint8 blob. Positions are not stored:
  keys already carry RoPE, so each head's kept tokens are packed at the front of its
  row and the rest of the row is masked out. Every row is as wide as the longest one
  (the layout of the officially graded kvzap_linear_int4 and kvzap_v2).
"""
import math
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F

FORMAT = "kvzap-nvfp4-v1"
BLOCK = 16
E2M1_MAX = 6.0
E4M3_MAX = 448.0
# E2M1 magnitudes, indexed by the low 3 bits of a code. Bit 3 is the sign.
E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Round-to-nearest boundaries: midpoints between neighbouring magnitudes.
E2M1_EDGES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _select(scores, keep_ratio, threshold, sink_tokens, recent_tokens):
    """scores [L, H, T] -> keep mask [L, H, T]."""
    length = scores.shape[-1]
    recent = min(recent_tokens, length)
    prefix = length - recent
    sinks = min(sink_tokens, prefix)
    keep = torch.zeros_like(scores, dtype=torch.bool)
    keep[..., :sinks] = True
    keep[..., prefix:] = True
    if threshold is not None:
        return keep | (scores >= threshold)
    budget = min(length, max(math.ceil(length * keep_ratio), recent + sinks))
    extra = keep[..., 0].numel() * budget - int(keep.sum())
    if extra > 0:
        free = scores.masked_fill(keep, -torch.inf).flatten()
        keep.view(-1)[free.topk(extra).indices] = True
    return keep


def _e2m1_table(device):
    """(values of all 16 codes, rounding edges) on `device`."""
    levels = torch.tensor(E2M1_LEVELS, device=device)
    return torch.cat((levels, -levels)), torch.tensor(E2M1_EDGES, device=device)


def _nvfp4_encode(rows, targets):
    """rows: float32 [N, D], D a multiple of BLOCK.

    Returns codes uint8 [N, D/2] (two per byte, low nibble first), block scales as
    E4M3 bits uint8 [N, D/BLOCK] and the float32 global scale (0-dim tensor).
    """
    n, d = rows.shape
    x = rows.view(n, d // BLOCK, BLOCK)
    amax = x.abs().amax(dim=-1, keepdim=True)
    gscale = amax.max() / (E2M1_MAX * E4M3_MAX)
    gscale = torch.where(gscale > 0, gscale, torch.ones_like(gscale))
    table, edges = _e2m1_table(rows.device)
    best = None
    for target in targets:
        scale = (amax / (target * gscale)).clamp_(max=E4M3_MAX).to(torch.float8_e4m3fn)
        step = scale.float() * gscale
        # A scale that underflows E4M3 marks a block too small to matter: all zero.
        scaled = torch.where(step > 0, x / step, torch.zeros_like(x))
        mag = torch.bucketize(scaled.abs(), edges)
        codes = mag + 8 * ((scaled < 0) & (mag > 0))
        # Same arithmetic as _nvfp4_decode, so this is the exact reconstruction error.
        error = (table[codes] * step - x).square().sum(dim=-1, keepdim=True)
        bits = scale.view(torch.uint8)
        if best is None:
            best = (error, codes, bits)
        else:
            better = error < best[0]
            best = (torch.where(better, error, best[0]), torch.where(better, codes, best[1]),
                    torch.where(better, bits, best[2]))
    codes = best[1].view(n, d)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    return packed, best[2].view(n, -1), gscale


def _huffman(data):
    """Deflate with Huffman coding only. Quantized codes have skewed frequencies but
    almost no repeats: on Qwen3-8B KV this beat zlib level 6 in size and ran 2.6x faster."""
    z = zlib.compressobj(9, zlib.DEFLATED, 15, 9, zlib.Z_HUFFMAN_ONLY)
    return z.compress(data) + z.flush()


def _nvfp4_decode(packed, scales, gscale):
    """Inverse of _nvfp4_encode: float32 [N, D]."""
    n = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).view(n, -1, BLOCK)
    table, _ = _e2m1_table(packed.device)
    step = scales.view(torch.float8_e4m3fn).float() * gscale
    return (table[codes.long()] * step.unsqueeze(-1)).view(n, -1)


class KVCompressor:
    keep_ratio = 0.125          # average kept fraction per head, sinks and recent included
    threshold = None            # e.g. -4.0: keep by KVzap score instead of a fixed budget
    sink_tokens = 16
    recent_tokens = 128
    scale_targets = (6.0, 4.0)  # (6.0,) is textbook NVFP4 block scaling
    query_window = 1            # queries are unused; observe_prefill sees every prompt token

    def __init__(self, model, tokenizer):
        path = Path(__file__).resolve().with_name("assets.pt")
        self.params = torch.load(path, map_location="cpu", weights_only=True)
        count = len(self.params) // 2
        if not count or set(self.params) != {
                f"layers.{i}.{kind}" for i in range(count) for kind in ("weight", "bias")}:
            raise ValueError("invalid KVzap predictor assets")
        for i in range(count):
            w, b = self.params[f"layers.{i}.weight"], self.params[f"layers.{i}.bias"]
            if w.ndim != 2 or b.shape != (w.shape[0],):
                raise ValueError("invalid KVzap predictor dimensions")
        self._scores = [[] for _ in range(count)]
        # Copies of the fixed predictor weights per device and dtype, not Qwen weights.
        self._device_params = {}

    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        if not 0 <= layer_idx < len(self._scores):
            raise ValueError("unexpected layer index")
        if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
            raise ValueError("expected hidden states [1, tokens, hidden_dim]")
        spec = (layer_idx, hidden_states.device, hidden_states.dtype)
        if spec not in self._device_params:
            self._device_params[spec] = tuple(
                self.params[f"layers.{layer_idx}.{kind}"].to(
                    device=hidden_states.device, dtype=hidden_states.dtype)
                for kind in ("weight", "bias"))
        # [1, tokens, heads] -> [heads, tokens]. Prefill may arrive in chunks.
        scores = F.linear(hidden_states, *self._device_params[spec])[0].t().float()
        self._scores[layer_idx].append(scores)

    def _take_scores(self, device):
        """This prompt's scores [L, H, T]. Always resets: one instance serves many prompts."""
        parts, self._scores = self._scores, [[] for _ in self._scores]
        if any(not p for p in parts):
            raise ValueError("observe_prefill must run for every layer before compress")
        return torch.stack([torch.cat(p, dim=-1).to(device) for p in parts])

    @torch.no_grad()
    def compress(self, kv, queries, info):
        device = kv[0][0].device
        scores = self._take_scores(device)
        length = info["context_length"]
        heads, dim = kv[0][0].shape[1], kv[0][0].shape[3]
        if scores.shape != (len(kv), heads, length) or not torch.isfinite(scores).all():
            raise ValueError("observed scores do not match this prompt's KV cache")
        for k, v in kv:
            if k.shape != (1, heads, length, dim) or v.shape != k.shape:
                raise ValueError("expected matching [1, heads, context_length, dim] K and V")
        if dim % BLOCK:
            raise ValueError("head_dim must be a multiple of 16")
        keep = _select(scores, self.keep_ratio, self.threshold,
                       self.sink_tokens, self.recent_tokens)
        codes, scales, gscales = [], [], []
        for layer, (key, value) in enumerate(kv):
            rows = keep[layer].to(key.device)
            for x in (key, value):
                c, s, g = _nvfp4_encode(x[0][rows].float(), self.scale_targets)
                codes.append(c.flatten().to(device))
                scales.append(s.flatten().to(device))
                gscales.append(g.to(device))
        blob = _huffman(torch.cat(codes + scales).cpu().numpy().tobytes())
        # A uint8 tensor, never bytes: torch.save pickles bytes as a ~1.5x larger string.
        return {"format": FORMAT, "dim": dim,
                "blob": torch.frombuffer(bytearray(blob), dtype=torch.uint8),
                "counts": keep.sum(dim=-1).to(torch.int32).cpu(),
                "gscales": torch.stack(gscales).view(len(kv), 2).cpu()}

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed["format"] != FORMAT:
            raise ValueError("unsupported payload")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        blob = zlib.decompress(compressed["blob"].cpu().numpy().tobytes())
        # One host-to-device copy for the whole payload.
        blob = torch.frombuffer(bytearray(blob), dtype=torch.uint8).to(device)
        counts = compressed["counts"].to(device=device, dtype=torch.long)
        gscales = compressed["gscales"].to(device)
        dim = compressed["dim"]
        heads = counts.shape[1]
        rows = counts.sum(dim=-1).tolist()
        code_bytes, scale_bytes = dim // 2, dim // BLOCK
        split = 2 * sum(rows) * code_bytes
        if blob.numel() != split + 2 * sum(rows) * scale_bytes:
            raise ValueError("payload size does not match its counts")
        codes, scales = blob[:split], blob[split:]
        # One width for every layer keeps stock cache lengths uniform.
        width = int(counts.max())
        slots = torch.arange(width, device=device)
        result = []
        for layer, n in enumerate(rows):
            mask = slots < counts[layer, :, None]  # [H, width]
            pair = []
            for kind in range(2):
                c, codes = codes[:n * code_bytes].view(n, code_bytes), codes[n * code_bytes:]
                s, scales = scales[:n * scale_bytes].view(n, scale_bytes), scales[n * scale_bytes:]
                x = torch.zeros((heads, width, dim), dtype=torch.bfloat16, device=device)
                x[mask] = _nvfp4_decode(c, s, gscales[layer, kind]).to(torch.bfloat16)
                pair.append(x.unsqueeze(0))
            result.append((pair[0], pair[1], mask.unsqueeze(0)))
        return result
