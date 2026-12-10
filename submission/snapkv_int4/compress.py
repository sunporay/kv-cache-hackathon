"""Submission baseline: query-guided eviction + packed affine INT4.

Only this file is needed by the grader. No assets, model calls, hooks, network,
or prompt-dependent state are used during reconstruction.
"""

import math

import torch
import torch.nn.functional as F


class KVCompressor:
    query_window = 64
    keep_ratio = 0.50
    sink_tokens = 16
    recent_tokens = 128
    group_size = 64
    pooling_kernel = 5
    query_chunk_size = 16

    def __init__(self, model, tokenizer):
        # Keep the interface, but retain neither model weights nor test data.
        if not 0 < self.keep_ratio <= 1:
            raise ValueError("keep_ratio must be in (0, 1]")
        if self.group_size <= 0 or self.group_size % 2:
            raise ValueError("group_size must be a positive even integer")
        if self.pooling_kernel <= 0 or self.pooling_kernel % 2 == 0:
            raise ValueError("pooling_kernel must be a positive odd integer")
        if min(self.sink_tokens, self.recent_tokens) < 0 or self.query_chunk_size <= 0:
            raise ValueError("invalid token/window settings")

    @torch.no_grad()
    def _select_prefix(self, key, query, prefix_length, keep):
        """Choose equal budgets per KV head, preserving original RoPE values."""
        batch, heads, length, dim = key.shape
        if keep == prefix_length:
            return torch.arange(keep, device=key.device).view(1, 1, -1).expand(batch, heads, -1)
        sinks = min(self.sink_tokens, prefix_length, keep)
        fixed = torch.arange(sinks, device=key.device).view(1, 1, -1).expand(batch, heads, -1)
        if keep == sinks:
            return fixed
        if query.ndim != 4 or query.shape[0] != batch or query.shape[-1] != dim:
            raise ValueError("query shape is incompatible with keys")
        if query.shape[1] % heads or not 0 < query.shape[2] <= length:
            raise ValueError("invalid grouped-query heads or observation window")

        groups = query.shape[1] // heads
        window = query.shape[2]
        q = query.reshape(batch, heads, groups, window, dim)
        kt = key.float().transpose(-1, -2).unsqueeze(2)
        positions = torch.arange(length, device=key.device)
        scores = torch.zeros((batch, heads, length), device=key.device, dtype=torch.float32)
        for start in range(0, window, self.query_chunk_size):
            stop = min(start + self.query_chunk_size, window)
            logits = torch.matmul(q[..., start:stop, :].float(), kt) / math.sqrt(dim)
            # The queries are the last W prompt queries. Mask their future keys.
            query_positions = torch.arange(length - window + start, length - window + stop, device=key.device)
            logits.masked_fill_(positions[None, :] > query_positions[:, None], float("-inf"))
            scores.add_(torch.softmax(logits, dim=-1).sum(dim=(2, 3)))
        scores.div_(groups * window)
        scores = F.max_pool1d(scores[..., :prefix_length], self.pooling_kernel, stride=1, padding=self.pooling_kernel // 2)
        chosen = scores[..., sinks:].topk(keep - sinks, dim=-1).indices + sinks
        return torch.cat((fixed, chosen), dim=-1).sort(dim=-1).values

    @torch.no_grad()
    def _quantize(self, tensor, axis):
        # K: group across retained tokens, independently for each channel.
        # V: group across channels, independently for each retained token.
        x = tensor.movedim(axis, -1).float().contiguous()
        length = x.shape[-1]
        padding = (-length) % self.group_size
        if padding:
            x = torch.cat((x, x[..., -1:].expand(*x.shape[:-1], padding)), dim=-1)
        x = x.reshape(*x.shape[:-1], -1, self.group_size)
        offset = x.amin(dim=-1, keepdim=True)
        span = x.amax(dim=-1, keepdim=True) - offset
        scale = torch.where(span > 0, span / 15.0, torch.ones_like(span))
        codes = ((x - offset) / scale).round().clamp_(0, 15).to(torch.uint8)
        packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
        return {"data": packed.contiguous(), "scale": scale, "offset": offset,
                "length": length, "axis": axis}

    @staticmethod
    @torch.no_grad()
    def _dequantize(encoded):
        packed = encoded["data"]
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
        x = codes.float() * encoded["scale"] + encoded["offset"]
        x = x.flatten(-2)[..., :encoded["length"]]
        return x.movedim(-1, encoded["axis"]).to(torch.bfloat16).contiguous()

    @torch.no_grad()
    def compress(self, kv, queries, info):
        if len(kv) != len(queries) or not kv:
            raise ValueError("one query tensor is required per KV layer")
        layers = []
        for (key, value), query in zip(kv, queries):
            if key.ndim != 4 or key.shape != value.shape or key.shape[-2] < 1:
                raise ValueError("expected matching nonempty [batch, heads, tokens, dim] KV")
            length = key.shape[-2]
            if length != info["context_length"]:
                raise ValueError("context_length does not match the KV cache")
            recent = min(self.recent_tokens, length)
            prefix = length - recent
            budget = min(length, max(math.ceil(length * self.keep_ratio), recent + min(self.sink_tokens, prefix)))
            keep = budget - recent
            if keep:
                indices = self._select_prefix(key, query, prefix, keep)
                indices = indices.unsqueeze(-1).expand(-1, -1, -1, key.shape[-1])
                k = self._quantize(key.gather(2, indices), axis=2)
                v = self._quantize(value.gather(2, indices), axis=3)
            else:
                k = v = None
            # Clone slices so torch.save cannot serialize the full source storage.
            layers.append({"k": k, "v": v,
                           "recent_k": key[..., prefix:, :].to(torch.bfloat16).clone(),
                           "recent_v": value[..., prefix:, :].to(torch.bfloat16).clone()})
        return {"version": 1, "layers": layers}

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed["version"] != 1:
            raise ValueError("unsupported compressed format")
        result = []
        for layer in compressed["layers"]:
            k, v = layer["recent_k"], layer["recent_v"]
            if layer["k"] is not None:
                k = torch.cat((self._dequantize(layer["k"]), k), dim=2)
                v = torch.cat((self._dequantize(layer["v"]), v), dim=2)
            result.append((k, v))
        return result
