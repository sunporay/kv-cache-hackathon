# SPDX-License-Identifier: Apache-2.0
# KVzip scoring adapted from NVIDIA/kvpress (Copyright 1993-2026 NVIDIA).
# Source: https://github.com/NVIDIA/kvpress/blob/main/kvpress/presses/kvzip_press.py
# Local adaptation: physical ragged INT4 packing and competition interface.
# Licensed under Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0
"""Standalone KVzip+ + INT4 submission, 50% aggregate KV-token retention.

Upload only this file as compress.py. No assets or local imports are needed.
Scoring reconstructs the full input in chunks; supplied recent queries are unused.
Decompression needs only the serialized payload and never accesses model weights.
"""

import math
import torch
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import rotate_half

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

def value_output_norm(values, gram):
    """Compute ||W_O v|| through its Gram matrix, avoiding hidden-size expansion."""
    # values: B,H,T,D; gram: H,G,D,D.
    projected = torch.einsum("bhti,hgij->bhgtj", values.float(), gram)
    return (projected * values.float().unsqueeze(2)).sum(-1).clamp_min_(0).sqrt_()

class KVCompressor:
    keep_ratio = 0.50
    query_window = 1  # Ignored: importance comes from full-context reconstruction.
    sink_tokens = 16
    recent_tokens = 128
    group_size = 64
    reconstruction_chunk = 2048
    forward_chunk = 256
    attention_chunk = 32
    scoring_sinks = 4

    def __init__(self, model, tokenizer):
        # A model/module reference is allowed; no weight views or prompt state.
        self.model = model
        self.tokenizer = tokenizer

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
        if not kv or len(kv) != self.model.config.num_hidden_layers:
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

    @torch.no_grad()
    def _compute_scores(self, kv, info):
        model, tokenizer = self.model, self.tokenizer
        if model is None or tokenizer is None:
            raise ValueError("KVzip+ scoring requires a model and tokenizer")
        length = info["context_length"]
        ids = info["input_ids"].detach().cpu()
        dummy = "dummy context"
        separator = "\n" + "#" * len(dummy)
        template = tokenizer.apply_chat_template(
            [{"role": "user", "content": dummy + separator}],
            add_generation_prompt=True, tokenize=False, enable_thinking=False)
        before, suffix = template.split(separator)
        prefix_ids = tokenizer.encode(before.split(dummy)[0], add_special_tokens=False)
        prefix_len = len(prefix_ids)
        if ids[0, :prefix_len].tolist() != prefix_ids:
            # System turns / other valid prompt layouts: reconstruct every input
            # token instead of assuming a single-user prefix.
            prefix_len = 0
        suffix_ids = tokenizer.encode(suffix, return_tensors="pt", add_special_tokens=False)
        chunks = list(ids[:, prefix_len:].split(self.reconstruction_chunk, dim=1))
        cfg = model.config
        heads = cfg.num_key_value_heads
        groups = cfg.num_attention_heads // heads
        scores = torch.zeros((cfg.num_hidden_layers, 1, heads, length), dtype=torch.float32)
        # Work cache has model dtype. Input KV remains immutable BF16.
        cache = DynamicCache.from_legacy_cache(tuple(
            (k.to(next(layer.parameters()).dtype), v.to(next(layer.parameters()).dtype))
            for (k, v), layer in zip(kv, model.model.layers)))
        grams = []
        for layer in model.model.layers:
            attn = layer.self_attn
            weights = attn.o_proj.weight.detach().float().view(cfg.hidden_size, heads, groups, attn.head_dim)
            grams.append(torch.einsum("ohgd,ohge->hgde", weights, weights))
        state = {}

        def capture(module, args, kwargs, output):
            layer_idx = int(module.layer_idx)
            hidden = kwargs["hidden_states"]
            k, v = cache.layers[layer_idx].keys, cache.layers[layer_idx].values
            q_len = hidden.shape[1]
            q = module.q_norm(module.q_proj(hidden).view(1, q_len, -1, module.head_dim)).transpose(1, 2)
            cos, sin = kwargs["position_embeddings"]
            q = q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)
            q = q.view(1, heads, groups, q_len, module.head_dim)
            start, end = state["start"], state["end"]
            sink = min(self.scoring_sinks, start)
            source_k = torch.cat((k[..., :sink, :], k[..., start:end, :], k[..., length:, :]), dim=2)
            kt = source_k.float().transpose(-1, -2).unsqueeze(2)
            # Norm factors outside the scored source chunk need not be computed:
            # normalization is applied after softmax and discarded for other keys.
            norms = value_output_norm(v[..., start:end, :], grams[layer_idx])
            hnorm = hidden.float().norm(dim=-1).clamp_min(1e-12)
            best = torch.zeros((1, heads, end-start), device=k.device)
            prefix_keys = sink + end - start
            replay_positions = torch.arange(k.shape[2]-length, device=k.device)
            for offset in range(0, q_len, self.attention_chunk):
                stop = min(offset + self.attention_chunk, q_len)
                logits = q[..., offset:stop, :].float() @ kt / math.sqrt(module.head_dim)
                positions = torch.arange(state["replay_offset"]+offset,
                                         state["replay_offset"]+stop, device=k.device)
                logits[..., prefix_keys:].masked_fill_(replay_positions[None, :] > positions[:, None], -torch.inf)
                attn = logits.softmax(-1)[..., sink:prefix_keys]
                attn = attn / hnorm[:, None, None, offset:stop, None]
                attn = attn * norms.unsqueeze(-2)
                best = torch.maximum(best, attn.amax(dim=(2, 3)))
            scores[layer_idx, ..., start:end] = torch.maximum(
                scores[layer_idx, ..., start:end], best.cpu())

        handles = [layer.self_attn.register_forward_hook(capture, with_kwargs=True)
                   for layer in model.model.layers]
        start = prefix_len
        try:
            for index, chunk in enumerate(chunks):
                if index == 0:
                    request = tokenizer.encode("\n\nRepeat the previous context exactly.",
                                               return_tensors="pt", add_special_tokens=False)
                else:
                    request = tokenizer.encode("\n\nRepeat the part of the previous context exactly, starting with",
                                               return_tensors="pt", add_special_tokens=False)
                    request = torch.cat((request, chunks[index-1][:, -8:]), dim=1)
                repeat = torch.cat((request, suffix_ids, chunk), dim=1)
                state.update(start=start, end=start+chunk.shape[1])
                for offset in range(0, repeat.shape[1], self.forward_chunk):
                    state["replay_offset"] = offset
                    part = repeat[:, offset:offset+self.forward_chunk].to(model.get_input_embeddings().weight.device)
                    pos = torch.arange(length+offset, length+offset+part.shape[1], device=part.device)
                    model.model(input_ids=part, past_key_values=cache, use_cache=True,
                                position_ids=pos.unsqueeze(0), cache_position=pos)
                # All source KV stays intact; remove only the temporary replay.
                cache.crop(length)
                start += chunk.shape[1]
        finally:
            for handle in handles:
                handle.remove()
            del cache, grams
        return scores
