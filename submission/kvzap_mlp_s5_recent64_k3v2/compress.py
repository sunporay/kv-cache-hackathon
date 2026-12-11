# SPDX-License-Identifier: Apache-2.0
# KVzap predictor: NVIDIA/KVzap-mlp-Qwen3-8B, Apache-2.0.
# https://huggingface.co/nvidia/KVzap-mlp-Qwen3-8B
# Revision: bd5c5917846617da4311539859c137a262a6348b
# Local adaptation: global token budget + configurable low-bit codec.
"""S5: KVzap-MLP Hybrid + recent64 + history refill, unchanged K3V2.

Upload this file and the companion assets.pt. The current input's nominal
10% Hybrid/recent128 packed size is recomputed as the byte budget. No local
experiment JSON or case-specific table is required. Only the final S5 payload
is returned. Decompression is model-free and uses only that payload.
"""
import io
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
        self.parts.append(tensor.contiguous().reshape(-1).view(torch.uint8).cpu())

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


class _KVCodec:
    keep_ratio = 0.145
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
        asset = torch.load(path, map_location="cpu", weights_only=True)
        if asset["format"] != "kvzap-mlp-assets-v1":
            raise ValueError("invalid MLP predictor assets")
        self.asset = asset
        self.params = asset["state_dict"]
        self._parts = [[] for _ in range(36)]
        self._device_params = {}
        self._rotations = {}

    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        spec = (layer_idx, hidden_states.device, hidden_states.dtype)
        if spec not in self._device_params:
            params = []
            for part in ("0.weight", "0.bias", "2.weight", "2.bias"):
                key = f"layers.{layer_idx}.{part}"
                value = self.params[key]
                if value.dtype == torch.int8:
                    value = value.float() * self.params[key + ".scale"].float()
                params.append(value.to(device=hidden_states.device, dtype=hidden_states.dtype))
            self._device_params[spec] = params
        w1, b1, w2, b2 = self._device_params[spec]
        predicted = F.linear(F.gelu(F.linear(hidden_states, w1, b1), approximate="none"), w2, b2)
        self._parts[layer_idx].append(predicted.transpose(1, 2).float().cpu())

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


def history_bounds(length, sink=16, recent=128):
    end = max(0, length - recent)
    return min(sink, end), end


def pool_history(scores, window=3, recent=128, sink=16):
    if window < 1 or window % 2 != 1:
        raise ValueError('pool window must be positive and odd')
    start, end = history_bounds(scores.shape[-1], sink=sink, recent=recent)
    result = scores.clone()
    if end > start:
        x = scores[..., start:end]
        result[..., start:end] = F.max_pool1d(x.reshape(-1, 1, end-start), window,
            stride=1, padding=window//2).reshape_as(x)
    return result


@torch.no_grad()
def snap_scores(kv, queries, window=64, pooling=5, query_chunk=16, recent=128, sink=16):
    """Causally masked tail attention; average GQA queries then local maxpool."""
    results = []
    for (key, _), query in zip(kv, queries):
        batch, heads, length, dim = key.shape
        query = query[..., -window:, :]
        w = query.shape[-2]
        groups = query.shape[1] // heads
        q = query.reshape(batch, heads, groups, w, dim)
        kt = key.float().transpose(-1, -2).unsqueeze(2)
        positions = torch.arange(length, device=key.device)
        score = torch.zeros((batch, heads, length), device=key.device)
        for first in range(0, w, query_chunk):
            last = min(w, first+query_chunk)
            logits = q[..., first:last, :].float() @ kt / math.sqrt(dim)
            qp = torch.arange(length-w+first, length-w+last, device=key.device)
            logits.masked_fill_(positions[None, :] > qp[:, None], -torch.inf)
            score.add_(logits.softmax(-1).sum((2, 3)))
        score /= groups*w
        results.append(pool_history(score.cpu(), pooling, recent=recent, sink=sink))
    return torch.stack(results)


def hybrid(scores, attention, alpha=.1, cap=8., recent=128, sink=16):
    if not 0 <= alpha < 1:
        raise ValueError('alpha must preserve a positive baseline floor')
    if alpha == 0:
        return scores.clone()
    start, end = history_bounds(scores.shape[-1], sink=sink, recent=recent)
    result = scores.clone()
    if end > start:
        a = attention[..., start:end]
        a = (a / a.mean(-1, keepdim=True).clamp_min(1e-12)).clamp(0, cap)
        result[..., start:end] += ((1-alpha)+alpha*a).log()
    return result


def serialized_size(packed):
    stream = io.BytesIO()
    torch.save(packed, stream)
    return stream.tell()


def match_budget(pack, target, initial, minimum, maximum, slope,
                 max_attempts=8, utilization=.995):
    """Return the best feasible measured payload, not a monotonicity claim.

    pack(n) returns (payload, torch.save byte count). n is the average token
    budget per head. Search uses only sizes, never answers or evaluation scores.
    Entropy coding can be nonmonotonic; every returned payload is measured.
    """
    if not 0 < target or not 0 < minimum <= maximum or slope <= 0:
        raise ValueError('invalid byte budget')
    n = min(max(int(initial), minimum), maximum)
    history, best, seen = [], None, set()
    for attempt in range(max_attempts):
        packed, size = pack(n)
        if size <= 0:
            raise ValueError('invalid serialized size')
        history.append(dict(tokens_per_head=n, serialized_bytes=size))
        seen.add(n)
        if size <= target and (best is None or size > best[1]):
            best = (packed, size, n)
        if best is not None and best[1] >= utilization * target:
            break
        if len(history) > 1:
            prev = history[-2]
            delta_n = n - prev['tokens_per_head']
            measured = (size-prev['serialized_bytes'])/delta_n if delta_n else 0
            if measured > 0:
                slope = measured
        # Aim slightly below the ceiling to avoid an extra packing pass.
        delta = (target*.998-size)/slope
        proposed = n + (math.floor(delta) if size > target else math.ceil(delta))
        if proposed == n:
            proposed += -1 if size > target else 1
        proposed = min(max(proposed, minimum), maximum)
        if proposed in seen:
            # Try an unvisited midpoint of the closest measured bracket.
            lower = max((h['tokens_per_head'] for h in history
                         if h['serialized_bytes'] <= target), default=minimum-1)
            upper = min((h['tokens_per_head'] for h in history
                         if h['serialized_bytes'] > target and h['tokens_per_head'] > lower),
                        default=maximum+1)
            proposed = (lower+upper)//2
            if proposed in seen or not minimum <= proposed <= maximum:
                if best is not None:
                    break
                proposed = minimum
                if proposed in seen:
                    break
        # Reserve a final safe attempt if no feasible candidate has been found.
        if attempt == max_attempts-2 and best is None:
            proposed = minimum
        n = proposed
    if best is None:
        raise RuntimeError(f'No payload fits {target} bytes; attempts={history}')
    return best[0], dict(target_bytes=target, measured_bytes=best[1],
        selected_tokens_per_head=best[2], utilization=best[1]/target,
        within_half_percent=best[1] >= utilization*target, attempts=history)


class KVCompressor(_KVCodec):
    """S5: recent64 with history refill under the same-input baseline bytes.

    Recomputes the nominal 10% / recent128 Hybrid payload during compression
    to obtain a general-purpose byte ceiling. No saved case IDs, results,
    prompts, answers, or external experiment files are used.
    """
    keep_ratio = .1
    query_window = 64
    recent_tokens = 64
    sink_tokens = 16
    hybrid_alpha = .1
    hybrid_cap = 8.
    snap_pooling = 5

    def __init__(self, model, tokenizer):
        if model is None:
            # Decompression needs only the payload, never predictor assets.
            self._parts = [[] for _ in range(36)]
            self._device_params = {}
            self._rotations = {}
        else:
            super().__init__(model, tokenizer)
        self._active_scores = None
        self.last_budget = None

    def _compute_scores(self, kv, info):
        if self._active_scores is None:
            raise RuntimeError('Missing compression scores; observe_prefill is required')
        return self._active_scores

    @torch.no_grad()
    def compress(self, kv, queries, info):
        if not kv or len(queries) != len(kv):
            raise ValueError('one query tensor per KV layer is required')
        length = info['context_length']
        if any(q.shape[-2] < min(64, length) for q in queries):
            raise ValueError('S5 requires the last 64 prompt queries')
        if (self.k_bits, self.v_bits, self.recent_bits) != (3, 2, 4):
            raise ValueError('This submission fixes the K3V2 / recent K4V4 codec')
        scores = super()._compute_scores(kv, info)
        self.last_budget = None
        try:
            # Reproduce the Phase 2 baseline ceiling for this input. No decode.
            self.keep_ratio, self.recent_tokens = .1, 128
            attention = snap_scores(kv, queries, window=64, pooling=self.snap_pooling,
                                    recent=128, sink=self.sink_tokens)
            self._active_scores = hybrid(scores, attention, self.hybrid_alpha,
                                         self.hybrid_cap, recent=128, sink=self.sink_tokens)
            baseline = super().compress(kv, queries, info)
            target = serialized_size(baseline)
            del baseline, attention

            self.recent_tokens = 64
            attention = snap_scores(kv, queries, window=64, pooling=self.snap_pooling,
                                    recent=64, sink=self.sink_tokens)
            self._active_scores = hybrid(scores, attention, self.hybrid_alpha,
                                         self.hybrid_cap, recent=64, sink=self.sink_tokens)
            del attention, scores
            recent = min(length, 64)
            protected = recent + min(self.sink_tokens, length-recent)
            initial = math.ceil(length*.1) + round((128-64)*3/5)
            layers, heads, dim = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
            codec_compress = super().compress

            def pack(n):
                self.keep_ratio = (n-.25)/length
                payload = codec_compress(kv, queries, info)
                if int(payload['counts'].sum())+layers*heads*payload['recent'] != layers*heads*n:
                    raise RuntimeError('token budget mismatch')
                return payload, serialized_size(payload)

            packed, detail = match_budget(pack, target, initial, protected, length,
                slope=layers*heads*(dim*5/8+4), max_attempts=8, utilization=.995)
            self.last_budget = detail  # Scalars only; never used for decompression.
            return packed
        finally:
            self._active_scores = None
            self._parts = [[] for _ in self._parts]
            self.keep_ratio, self.recent_tokens = .1, 64
