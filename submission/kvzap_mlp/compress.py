# SPDX-License-Identifier: Apache-2.0
# KVzap predictor: NVIDIA/KVzap-mlp-Qwen3-8B, Apache-2.0.
# https://huggingface.co/nvidia/KVzap-mlp-Qwen3-8B
# Revision: bd5c5917846617da4311539859c137a262a6348b
# Local adaptation: first-layer weights stored as int8, global token budget,
# configurable low-bit codec (unchanged from kvzap_v2_k20_k3).
"""KVzap-MLP token selection + the low-bit KV codec of kvzap_v2_k20_k3 (15% retention, K3V2).

Upload this compress.py AND its assets.pt (the KVzap-MLP predictor, 75 MiB).

Only the scorer differs from kvzap_v2_k20_k3. Each layer's attention-input hidden
states go through KVzap-MLP, Linear(4096, 512) -> GELU -> Linear(512, 8), as in
kvpress KVzapModel, instead of KVzap-Linear. The published fp32 weights are 302 MB,
over the 100 MiB assets limit, so assets.pt stacks the 36 layers as
  w1        int8 [36, 512, 4096]  symmetric, one scale per 128 input channels
  w1_scale  fp32 [36, 512, 32]    w1 = w1_int8 * w1_scale (per group of 128)
  b1        fp32 [36, 512]
  w2        fp32 [36, 8, 512]
  b2        fp32 [36, 8]
The int8 weights differ from the originals by 0.56% RMS per row on average (1.03% at
worst). The predictor runs in fp32.

Every knob is a class attribute so a sweep can set them before instantiation:
  keep_ratio    aggregate fraction of prompt tokens kept per head (sinks + recent included)
  k_bits        bits for retained K outside the recent window (1..8)
  v_bits        bits for retained V outside the recent window (1..8)
  recent_bits   bits for the recent window, or 16 to keep it as raw bf16
  k_group       K is grouped across tokens per channel (KIVI style)
  v_group       V is grouped across channels per token; must divide head_dim
  k_quant       "minmax" (uniform levels over [min, max]) or
  v_quant       "gauss" (Lloyd-Max levels for a normal distribution, scaled by
                the group's mean/std; lower error at the same bit width once
                the Hadamard rotation has made the data near-Gaussian)
  rotate        multiply K/V by an orthonormal Hadamard matrix before quantizing
  entropy       lossless zlib pass over the packed bytes: "zlib" or "none"

Payload: one uint8 tensor plus a small int16 table of per-head token counts.
Scales and offsets are fp16. The last partial group of a row is never padded
on disk. Token positions are not stored: keys already carry RoPE, so retained
tokens are simply packed contiguously and the rest of the row is masked out.
"""
import math
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F

FORMAT = "kvzap-v2.1"

# Lloyd-Max reconstruction levels for N(0, 1), positive half (symmetric).
_GAUSS_LEVELS = {
    1: (0.7979,),
    2: (0.4528, 1.5104),
    3: (0.2451, 0.7560, 1.3440, 2.1520),
    4: (0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326),
}


def _allocate(scores, keep_ratio, sink_tokens, recent_tokens):
    layers, batch, heads, length = scores.shape
    if batch != 1 or not torch.isfinite(scores).all():
        raise ValueError("finite scores and batch size 1 required")
    recent = min(recent_tokens, length)
    prefix = length - recent
    sinks = min(sink_tokens, prefix)
    budget = min(length, max(math.ceil(length * keep_ratio), recent + sinks))
    selected = torch.zeros_like(scores, dtype=torch.bool)
    selected[..., :sinks] = True
    selected[..., prefix:] = True
    count = layers * heads * budget - int(selected.sum())
    if count:
        remaining = scores.masked_fill(selected, -torch.inf).flatten()
        selected.view(-1)[remaining.topk(count).indices] = True
    return [[selected[l, 0, h].nonzero().flatten() for h in range(heads)]
            for l in range(layers)]


def _hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    if h.shape[0] != n:
        raise ValueError("Hadamard rotation needs a power-of-two head_dim")
    return h / math.sqrt(n)


def _pack(codes, bits):
    """Flat uint8 codes (count * bits divisible by 8) -> packed uint8 bytes."""
    codes = codes.reshape(-1)
    if bits == 8:
        return codes
    shifts = torch.arange(bits, device=codes.device, dtype=torch.uint8)
    planes = ((codes.unsqueeze(-1) >> shifts) & 1).reshape(-1, 8).to(torch.int32)
    weights = 1 << torch.arange(8, device=codes.device, dtype=torch.int32)
    return (planes * weights).sum(-1).to(torch.uint8)


def _unpack(data, bits, count):
    if bits == 8:
        return data[:count]
    shifts = torch.arange(8, device=data.device, dtype=torch.uint8)
    planes = ((data.unsqueeze(-1) >> shifts) & 1).reshape(-1, bits).to(torch.int32)
    weights = 1 << torch.arange(bits, device=data.device, dtype=torch.int32)
    return (planes * weights).sum(-1)[:count].to(torch.uint8)


def _gauss_table(bits, device):
    half = torch.tensor(_GAUSS_LEVELS[bits], device=device)
    levels = torch.cat((-half.flip(0), half))
    return levels, (levels[1:] + levels[:-1]) / 2


def _quantize(x, bits, group, mode):
    """Quantize float rows [R, N] in groups of `group` along N.

    Returns (codes [R, N] uint8, scale fp16 [R, G], offset fp16 [R, G]).
    Codes are computed against the fp16-rounded scale/offset actually stored.
    """
    rows, n = x.shape
    pad = (-n) % group
    if pad:  # Repeating the last element leaves min/max of the last group unchanged.
        x = torch.cat((x, x[:, -1:].expand(rows, pad)), dim=1)
    x = x.view(rows, -1, group)
    if mode == "minmax":
        levels = (1 << bits) - 1
        offset = x.amin(dim=-1, keepdim=True).half()
        scale = ((x.amax(dim=-1, keepdim=True) - offset.float()) / levels).half()
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        codes = ((x - offset.float()) / scale.float()).round_().clamp_(0, levels)
    elif mode == "gauss":
        valid = torch.ones(rows, n + pad, device=x.device)
        if pad:  # Padding must not bias the last group's mean/std.
            valid[:, n:] = 0
        valid = valid.view(rows, -1, group)
        count = valid.sum(dim=-1, keepdim=True)
        mean = (x * valid).sum(dim=-1, keepdim=True) / count
        var = ((x - mean).square() * valid).sum(dim=-1, keepdim=True) / count
        offset = mean.half()
        scale = var.sqrt().half()
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        _, edges = _gauss_table(bits, x.device)
        codes = torch.bucketize((x - offset.float()) / scale.float(), edges)
    else:
        raise ValueError(f"unknown quantizer {mode!r}")
    codes = codes.to(torch.uint8).view(rows, -1)[:, :n]
    return codes, scale.view(rows, -1), offset.view(rows, -1)


def _dequantize(codes, scale, offset, group, bits, mode):
    rows, n = codes.shape
    pad = (-n) % group
    if pad:
        codes = torch.cat((codes, codes.new_zeros(rows, pad)), dim=1)
    codes = codes.view(rows, -1, group)
    if mode == "gauss":
        levels, _ = _gauss_table(bits, codes.device)
        x = levels[codes.long()]
    else:
        x = codes.float()
    x = x * scale.float().unsqueeze(-1) + offset.float().unsqueeze(-1)
    return x.view(rows, -1)[:, :n]


def _recent_specs(k_group, k_quant, v_group, v_quant, recent_bits):
    """Gauss tables stop at 4 bits; wider recent windows fall back to minmax."""
    wide = recent_bits > 4
    return ((k_group, "minmax" if wide else k_quant),
            (v_group, "minmax" if wide else v_quant))


class _Writer:
    def __init__(self):
        self.parts = []

    def add(self, tensor):
        self.parts.append(tensor.contiguous().reshape(-1).view(torch.uint8))

    def blob(self):
        if not self.parts:
            return torch.zeros(0, dtype=torch.uint8)
        return torch.cat(self.parts).cpu()


class _Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def take(self, nbytes, dtype=torch.uint8):
        chunk = self.data[self.pos:self.pos + nbytes]
        if chunk.numel() != nbytes:
            raise ValueError("truncated payload")
        self.pos += nbytes
        # Clone so a wider dtype view never depends on the slice's byte offset.
        return chunk if dtype == torch.uint8 else chunk.clone().view(dtype)

    def done(self):
        if self.pos != self.data.numel():
            raise ValueError("payload has trailing bytes")


class KVCompressor:
    keep_ratio = 0.15
    k_bits = 3
    v_bits = 2
    recent_bits = 4
    k_group = 128
    v_group = 128
    k_quant = "minmax"
    v_quant = "gauss"
    rotate = True
    entropy = "zlib"
    query_window = 1  # Queries unused; observe_prefill sees all prompt tokens.
    sink_tokens = 16
    recent_tokens = 128

    def __init__(self, model, tokenizer):
        path = Path(__file__).resolve().with_name("assets.pt")
        assets = torch.load(path, map_location="cpu", weights_only=True)
        names = ("w1", "w1_scale", "b1", "w2", "b2")
        if set(assets) != set(names):
            raise ValueError("invalid KVzap-MLP assets")
        w1, w1_scale, b1, w2, b2 = (assets[name] for name in names)
        if (w1.dtype != torch.int8 or w1.ndim != 3 or w1_scale.ndim != 3 or w2.ndim != 3
                or w1_scale.shape[:2] != w1.shape[:2] or w1.shape[2] % w1_scale.shape[2]
                or b1.shape != w1.shape[:2] or (w2.shape[0], w2.shape[2]) != w1.shape[:2]
                or b2.shape != w2.shape[:2]):
            raise ValueError("invalid KVzap-MLP dimensions")
        self._predictor = (w1, w1_scale, b1, w2, b2)
        count = w1.shape[0]
        for name in ("k", "v"):
            bits, mode = getattr(self, f"{name}_bits"), getattr(self, f"{name}_quant")
            if mode not in ("minmax", "gauss"):
                raise ValueError(f"{name}_quant must be minmax or gauss")
            if not 1 <= bits <= (4 if mode == "gauss" else 8):
                raise ValueError(f"{name}_bits out of range for {mode}")
        if not 1 <= self.recent_bits <= 8 and self.recent_bits != 16:
            raise ValueError("recent_bits must be in 1..8 or 16")
        if self.k_group <= 0 or self.v_group <= 0:
            raise ValueError("group sizes must be positive")
        if self.entropy not in ("none", "zlib"):
            raise ValueError("entropy must be none or zlib")
        self._parts = [[] for _ in range(count)]
        # Copies of fixed predictor assets on the scoring device, not Qwen weights.
        self._device_predictor = {}
        self._rotations = {}

    # ----------------------------------------------------------------- scoring
    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        if not 0 <= layer_idx < len(self._parts):
            raise ValueError("unexpected layer index")
        if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
            raise ValueError("expected hidden states [1, tokens, hidden_dim]")
        device = hidden_states.device
        if device not in self._device_predictor:
            self._device_predictor[device] = [t.to(device) for t in self._predictor]
        q, scale, b1, w2, b2 = (t[layer_idx] for t in self._device_predictor[device])
        w1 = (q.view(*scale.shape, -1).float() * scale.unsqueeze(-1)).view(q.shape)
        hidden = F.gelu(F.linear(hidden_states.float(), w1, b1))
        predicted = F.linear(hidden, w2, b2).transpose(1, 2)
        self._parts[layer_idx].append(predicted.cpu())

    def _compute_scores(self, kv, info):
        try:
            if any(not parts for parts in self._parts):
                raise ValueError("observe_prefill must supply every layer before compress")
            scores = torch.stack([torch.cat(parts, dim=-1) for parts in self._parts])
            expected = (len(kv), 1, kv[0][0].shape[1], info["context_length"])
            if tuple(scores.shape) != expected:
                raise ValueError("observed scores do not match this prompt's KV cache")
            return scores
        finally:
            # One instance serves successive prompts; nothing may leak between them.
            self._parts = [[] for _ in self._parts]

    # ------------------------------------------------------------------- codec
    def _rotation(self, dim, device):
        key = (dim, str(device))
        if key not in self._rotations:
            self._rotations[key] = _hadamard(dim).to(device)
        return self._rotations[key]

    @staticmethod
    def _encode(out, x, bits, group, mode):
        """x: float rows [R, N] grouped along N."""
        if bits == 16:
            out.add(x.to(torch.bfloat16))
            return
        codes, scale, offset = _quantize(x, bits, group, mode)
        out.add(_pack(codes, bits))
        out.add(scale)
        out.add(offset)

    @staticmethod
    def _decode(reader, rows, n, bits, group, mode):
        if bits == 16:
            return reader.take(rows * n * 2, torch.bfloat16).float().view(rows, n)
        groups = -(-n // group)
        packed = reader.take(rows * n * bits // 8)
        scale = reader.take(rows * groups * 2, torch.float16).view(rows, groups)
        offset = reader.take(rows * groups * 2, torch.float16).view(rows, groups)
        codes = _unpack(packed, bits, rows * n).view(rows, n)
        return _dequantize(codes, scale, offset, group, bits, mode)

    # ------------------------------------------------------------ interface
    @torch.no_grad()
    def compress(self, kv, queries, info):
        if not kv or len(kv) != len(self._parts):
            raise ValueError("one KV pair per model layer required")
        length = info["context_length"]
        if info["input_ids"].shape != (1, length):
            raise ValueError("input_ids must cover the complete compressed prompt")
        for k, v in kv:
            if k.ndim != 4 or k.shape != v.shape or k.shape[0] != 1 or k.shape[2] != length:
                raise ValueError("expected matching [1, heads, context_length, dim] KV")
        heads, dim = kv[0][0].shape[1], kv[0][0].shape[3]
        if dim % self.v_group:
            raise ValueError("v_group must divide head_dim")
        scores = self._compute_scores(kv, info).float().cpu()
        selected = _allocate(scores, self.keep_ratio, self.sink_tokens, self.recent_tokens)
        recent = min(self.recent_tokens, length)
        prefix = length - recent
        kq = (self.k_group, self.k_quant)
        vq = (self.v_group, self.v_quant)
        rkq, rvq = _recent_specs(*kq, *vq, self.recent_bits)
        counts = torch.zeros((len(kv), heads), dtype=torch.int16)
        out = _Writer()
        for layer_idx, ((key, value), head_sel) in enumerate(zip(kv, selected)):
            rot = self._rotation(dim, key.device) if self.rotate else None
            for h, indices in enumerate(head_sel):
                indices = indices[indices < prefix].to(key.device)
                counts[layer_idx, h] = len(indices)
                if not len(indices):
                    continue
                k = key[0, h].index_select(0, indices).float()
                v = value[0, h].index_select(0, indices).float()
                if rot is not None:
                    k, v = k @ rot, v @ rot
                # K: one row per channel, grouped across tokens. V: one row per token.
                self._encode(out, k.t().contiguous(), self.k_bits, *kq)
                self._encode(out, v, self.v_bits, *vq)
            if recent:
                rk = key[0, :, prefix:].float()
                rv = value[0, :, prefix:].float()
                if rot is not None and self.recent_bits != 16:
                    rk, rv = rk @ rot, rv @ rot
                for h in range(heads):
                    if self.recent_bits == 16:
                        self._encode(out, rk[h], 16, *rkq)
                    else:
                        self._encode(out, rk[h].t().contiguous(), self.recent_bits, *rkq)
                    self._encode(out, rv[h], self.recent_bits, *rvq)
        raw = out.blob()
        if self.entropy == "zlib":
            raw = torch.frombuffer(bytearray(zlib.compress(raw.numpy().tobytes(), 9)),
                                   dtype=torch.uint8)
        # Kept as a uint8 tensor, never a bytes object: torch.save pickles with
        # protocol 2, which stores bytes as a latin-1 string about 1.5x larger.
        config = (self.k_bits, self.v_bits, self.recent_bits, self.k_group, self.v_group,
                  self.k_quant, self.v_quant, bool(self.rotate), self.entropy)
        return {"format": FORMAT, "config": config, "length": length, "recent": recent,
                "dim": dim, "counts": counts, "blob": raw}

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed["format"] != FORMAT:
            raise ValueError("unsupported payload")
        (k_bits, v_bits, recent_bits, k_group, v_group,
         k_quant, v_quant, rotate, entropy) = compressed["config"]
        kq, vq = (k_group, k_quant), (v_group, v_quant)
        rkq, rvq = _recent_specs(*kq, *vq, recent_bits)
        device =torch.device("cuda" if torch.cuda.is_available() else "cpu")
        blob = compressed["blob"]
        if entropy == "zlib":
            blob = torch.frombuffer(bytearray(zlib.decompress(blob.cpu().numpy().tobytes())),
                                    dtype=torch.uint8)
        reader = _Reader(blob.to(device))  # One host-to-device copy for the whole payload.
        counts = compressed["counts"].tolist()
        recent, dim = compressed["recent"], compressed["dim"]
        heads = len(counts[0])
        rot = self._rotation(dim, device) if rotate else None
        # A common physical length per layer keeps stock cache positions uniform.
        width = max(c for row in counts for c in row) + recent
        result = []
        for row in counts:
            k_out = torch.zeros((1, heads, width, dim), dtype=torch.bfloat16, device=device)
            v_out = torch.zeros_like(k_out)
            mask = torch.zeros((1, heads, width), dtype=torch.bool, device=device)
            for h, count in enumerate(row):
                if not count:
                    continue
                k = self._decode(reader, dim, count, k_bits, *kq).t()
                v = self._decode(reader, count, dim, v_bits, *vq)
                if rot is not None:  # Orthonormal and symmetric: H^-1 = H.
                    k, v = k @ rot, v @ rot
                k_out[0, h, :count] = k.to(torch.bfloat16)
                v_out[0, h, :count] = v.to(torch.bfloat16)
            for h, count in enumerate(row):
                if recent:
                    if recent_bits == 16:
                        k = self._decode(reader, recent, dim, 16, *rkq)
                    else:
                        k = self._decode(reader, dim, recent, recent_bits, *rkq).t()
                    v = self._decode(reader, recent, dim, recent_bits, *rvq)
                    if rot is not None and recent_bits != 16:
                        k, v = k @ rot, v @ rot
                    k_out[0, h, count:count + recent] = k.to(torch.bfloat16)
                    v_out[0, h, count:count + recent] = v.to(torch.bfloat16)
                mask[0, h, :count + recent] = True
            result.append((k_out, v_out, mask))
        reader.done()
        return result
