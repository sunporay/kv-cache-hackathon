# SPDX-License-Identifier: Apache-2.0
# KVzap predictor: NVIDIA/KVzap-linear-Qwen3-8B, Apache-2.0.
# https://huggingface.co/nvidia/KVzap-linear-Qwen3-8B
# Revision: bfb0a917d20bac7d66b10773b89442038c4c794c
# Local adaptation: fixed global token budget and ragged grouped INT4 codec.
"""Standalone KVzap-Linear + INT4, 25% aggregate token retention.

Upload this compress.py AND its companion assets.pt. No other files needed.
The official observe_prefill callback supplies attention-input hidden states.
Only fixed predictor weights and scalar importance scores are retained.
Decompression uses the serialized payload alone, never the model or observer.
"""
import math
from pathlib import Path
import torch
import torch.nn.functional as F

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

class KVCompressor:
    keep_ratio = 0.25
    query_window = 1  # Queries unused; observe_prefill sees all prompt tokens.
    sink_tokens = 16
    recent_tokens = 128
    group_size = 64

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
        self._parts = [[] for _ in range(count)]
        # These are copies of fixed assets, not Qwen model weight references.
        self._device_params = {}

    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        if not 0 <= layer_idx < len(self._parts):
            raise ValueError("unexpected layer index")
        if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
            raise ValueError("expected hidden states [1, tokens, hidden_dim]")
        spec = (layer_idx, hidden_states.device, hidden_states.dtype)
        if spec not in self._device_params:
            self._device_params[spec] = (
                self.params[f"layers.{layer_idx}.weight"].to(
                    device=hidden_states.device, dtype=hidden_states.dtype),
                self.params[f"layers.{layer_idx}.bias"].to(
                    device=hidden_states.device, dtype=hidden_states.dtype))
        w, b = self._device_params[spec]
        predicted = F.linear(hidden_states, w, b).transpose(1, 2)
        self._parts[layer_idx].append(predicted.float().cpu())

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
            # The same instance handles successive prompts in the official runner.
            # Nothing from one prompt is allowed to affect the next prompt.
            self._parts = [[] for _ in self._parts]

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
        if not kv or len(kv) != len(self._parts):
            raise ValueError("one KV pair per model layer required")
        length = info["context_length"]
        if info["input_ids"].shape != (1, length):
            raise ValueError("input_ids must cover the complete compressed prompt")
        for k, v in kv:
            if k.ndim != 4 or k.shape != v.shape or k.shape[0] != 1 or k.shape[2] != length:
                raise ValueError("expected matching [1, heads, context_length, dim] KV")
        scores = self._compute_scores(kv, info).float().cpu()
        selected = _allocate(scores, self.keep_ratio, self.sink_tokens, self.recent_tokens)
        length = info["context_length"]
        recent = min(self.recent_tokens, length)
        prefix = length - recent
        layers = []
        for (key, value), heads in zip(kv, selected):
            encoded_heads = []
            for h, indices in enumerate(heads):
                indices = indices[indices < prefix].to(key.device)
                if len(indices):
                    k = self._quantize(key[:, h:h+1].index_select(2, indices), axis=2)
                    v = self._quantize(value[:, h:h+1].index_select(2, indices), axis=3)
                else:
                    k = v = None
                encoded_heads.append({"k": k, "v": v, "count": len(indices)})
            layers.append({"heads": encoded_heads,
                           "recent_k": key[..., prefix:, :].to(torch.bfloat16).clone(),
                           "recent_v": value[..., prefix:, :].to(torch.bfloat16).clone()})
        return {"version": "ragged-int4-v1", "layers": layers}

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed["version"] != "ragged-int4-v1":
            raise ValueError("unsupported ragged payload")
        # A common physical length makes stock DynamicCache positions uniform.
        # Only counts and real KV are serialized; padded tensors are created here.
        width = max(h["count"] + layer["recent_k"].shape[2]
                    for layer in compressed["layers"] for h in layer["heads"])
        result = []
        for layer in compressed["layers"]:
            rk, rv = layer["recent_k"], layer["recent_v"]
            batch, heads, recent, dim = rk.shape
            k = torch.zeros((batch, heads, width, dim), dtype=torch.bfloat16, device=rk.device)
            v = torch.zeros_like(k)
            mask = torch.zeros((batch, heads, width), dtype=torch.bool, device=rk.device)
            for h, encoded in enumerate(layer["heads"]):
                count = encoded["count"]
                if count:
                    k[:, h:h+1, :count] = self._dequantize(encoded["k"])
                    v[:, h:h+1, :count] = self._dequantize(encoded["v"])
                k[:, h:h+1, count:count+recent] = rk[:, h:h+1]
                v[:, h:h+1, count:count+recent] = rv[:, h:h+1]
                mask[:, h, :count+recent] = True
            result.append((k, v, mask))
        return result

