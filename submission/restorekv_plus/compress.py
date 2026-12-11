# SPDX-License-Identifier: Apache-2.0
# KVzip+ scoring and the RestoreKV restore pass are adapted from NVIDIA/kvpress
# (kvpress/presses/kvzip_press.py, kvpress/presses/restorekv_press.py), Apache-2.0.
# assets.pt holds the RestoreKV+ restore embeddings and LoRA adapter for Qwen3-8B:
# https://huggingface.co/higokri/RestoreKV-Qwen3-8B_plus
# Revision: 22261ed3b671b964e6a50c95fa0d46fe54779d17. License: CC BY-NC 4.0 (non-commercial).
# Paper: RestoreKV, https://arxiv.org/abs/2608.01247
"""RestoreKV+ (KVzip+ scoring + 8 learned restore tokens) with a low-bit KV codec.

Upload this compress.py AND the companion assets.pt (restore embeddings + rank-8 LoRA).

For one prompt of T tokens:
  1. KVzip+ scores every KV pair by replaying the prompt (same scorer as kvzip_plus_int4).
  2. Restore pass: the 8 restore embeddings run through the model at positions T..T+7
     with the LoRA added by temporary forward hooks, attending to the full KV cache.
     Their K/V become 8 extra entries per head. The hooks are removed right after.
  3. Budget-matched eviction: the restore tokens take 8 of each head's slots; a global
     top-k over all layers and heads fills the rest. Sinks and the recent window stay.
  4. Every kept key is rotated back by 8 positions. The first token fed after the cache
     sits at position T and sees it the way kvpress's first token after the restore
     tokens (position T+8) does, whether that token belongs to the prompt or the answer.
  5. Low-bit codec of kvzap_v2_k20_k3, plus one block for the restore tokens.

decompress() returns width T per layer (masked where empty), so the positions are right
whether the grader numbers new tokens from context_length or from the cache width.

Every knob is a class attribute so a sweep can set them before instantiation:
  keep_ratio    average fraction of the T slots kept per head, counting sinks, the
                recent window and the 8 restore tokens
  k_bits        bits for kept K outside the recent window (1..8)
  v_bits        bits for kept V outside the recent window (1..8)
  recent_bits   bits for the recent window, or 16 to keep it as raw bf16
  restore_bits  bits for the restore tokens, or 16 to keep them as raw bf16
  k_group, v_group, k_quant, v_quant, rotate, entropy: as in kvzap_v2_k20_k3
"""
import math
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import rotate_half

FORMAT = "restorekv-plus-v1"
LORA_TARGETS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")

# Lloyd-Max reconstruction levels for N(0, 1), positive half (symmetric).
_GAUSS_LEVELS = {
    1: (0.7979,),
    2: (0.4528, 1.5104),
    3: (0.2451, 0.7560, 1.3440, 2.1520),
    4: (0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326),
}


def _allocate(scores, keep_ratio, sink_tokens, recent_tokens, reserved):
    """Per-head kept indices. `reserved` slots per head belong to the restore tokens.

    Each head also gives up its `reserved` weakest candidates, so kept context plus
    restore tokens never exceed the original length.
    """
    layers, batch, heads, length = scores.shape
    if batch != 1 or not torch.isfinite(scores).all():
        raise ValueError("finite scores and batch size 1 required")
    recent = min(recent_tokens, length)
    prefix = length - recent
    sinks = min(sink_tokens, prefix)
    budget = min(length, max(math.ceil(length * keep_ratio), recent + sinks + reserved))
    selected = torch.zeros_like(scores, dtype=torch.bool)
    selected[..., :sinks] = True
    selected[..., prefix:] = True
    candidates = scores.masked_fill(selected, -torch.inf)
    spare = min(reserved, prefix - sinks)
    if spare:
        weakest = scores[..., sinks:prefix].topk(spare, dim=-1, largest=False).indices + sinks
        candidates.scatter_(-1, weakest, -torch.inf)
    count = layers * heads * (budget - reserved) - int(selected.sum())
    if count > 0:
        selected.view(-1)[candidates.flatten().topk(count).indices] = True
    return [[selected[l, 0, h].nonzero().flatten() for h in range(heads)]
            for l in range(layers)]


def value_output_norm(values, gram):
    """Compute ||W_O v|| through its Gram matrix, avoiding hidden-size expansion."""
    # values: B,H,T,D; gram: H,G,D,D.
    projected = torch.einsum("bhti,hgij->bhgtj", values.float(), gram)
    return (projected * values.float().unsqueeze(2)).sum(-1).clamp_min_(0).sqrt_()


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


def _layout(config):
    """(k_bits, v_bits, k_spec, v_spec) of the kept-context, recent and restore blocks."""
    k_bits, v_bits, recent_bits, restore_bits, k_group, v_group, k_quant, v_quant = config[:8]

    def window(bits):  # Gauss tables stop at 4 bits; wider windows fall back to minmax.
        wide = bits > 4
        return (bits, bits, (k_group, "minmax" if wide else k_quant),
                (v_group, "minmax" if wide else v_quant))

    return ((k_bits, v_bits, (k_group, k_quant), (v_group, v_quant)),
            window(recent_bits), window(restore_bits))


def _encode(out, x, bits, group, mode):
    """x: float rows [R, N] grouped along N."""
    if bits == 16:
        out.add(x.to(torch.bfloat16))
        return
    codes, scale, offset = _quantize(x, bits, group, mode)
    out.add(_pack(codes, bits))
    out.add(scale)
    out.add(offset)


def _decode(reader, rows, n, bits, group, mode):
    if bits == 16:
        return reader.take(rows * n * 2, torch.bfloat16).float().view(rows, n)
    groups = -(-n // group)
    packed = reader.take(rows * n * bits // 8)
    scale = reader.take(rows * groups * 2, torch.float16).view(rows, groups)
    offset = reader.take(rows * groups * 2, torch.float16).view(rows, groups)
    codes = _unpack(packed, bits, rows * n).view(rows, n)
    return _dequantize(codes, scale, offset, group, bits, mode)


def _encode_block(out, k, v, k_bits, v_bits, k_spec, v_spec, rot):
    """k, v: float [tokens, dim]. K is stored one row per channel, grouped across tokens."""
    if rot is not None and k_bits != 16:
        k = k @ rot
    if rot is not None and v_bits != 16:
        v = v @ rot
    _encode(out, k.t().contiguous(), k_bits, *k_spec)
    _encode(out, v, v_bits, *v_spec)


def _decode_block(reader, tokens, dim, k_bits, v_bits, k_spec, v_spec, rot):
    k = _decode(reader, dim, tokens, k_bits, *k_spec).t()
    v = _decode(reader, tokens, dim, v_bits, *v_spec)
    if rot is not None and k_bits != 16:  # Orthonormal and symmetric: H^-1 = H.
        k = k @ rot
    if rot is not None and v_bits != 16:
        v = v @ rot
    return k, v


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
    keep_ratio = 0.125
    k_bits = 3
    v_bits = 2
    recent_bits = 4
    restore_bits = 4
    k_group = 128
    v_group = 128
    k_quant = "minmax"
    v_quant = "gauss"
    rotate = True
    entropy = "zlib"
    query_window = 1  # Ignored: importance comes from full-context reconstruction.
    sink_tokens = 16
    recent_tokens = 128
    reconstruction_chunk = 2048
    forward_chunk = 256
    attention_chunk = 32
    scoring_sinks = 4

    def __init__(self, model, tokenizer):
        # A model/module reference is allowed; no weight views or prompt state.
        self.model = model
        self.tokenizer = tokenizer
        path = Path(__file__).resolve().with_name("assets.pt")
        self.assets = torch.load(path, map_location="cpu", weights_only=True)
        layers = model.model.layers
        expected = {"restore_embeddings", "lora_scaling"} | {
            f"layers.{i}.{target}.lora_{ab}"
            for i in range(len(layers)) for target in LORA_TARGETS for ab in "AB"}
        if set(self.assets) != expected:
            raise ValueError("assets.pt does not match this model's layers")
        for i, layer in enumerate(layers):
            for target in LORA_TARGETS:
                linear = layer.get_submodule(target)
                a = self.assets[f"layers.{i}.{target}.lora_A"]
                b = self.assets[f"layers.{i}.{target}.lora_B"]
                if a.ndim != 2 or a.shape[1] != linear.in_features or b.shape != (
                        linear.out_features, a.shape[0]):
                    raise ValueError(f"LoRA shape mismatch at layers.{i}.{target}")
        embeddings = self.assets["restore_embeddings"]
        if embeddings.ndim != 2 or embeddings.shape[1] != model.config.hidden_size:
            raise ValueError("restore embeddings do not match the hidden size")
        for name in ("k", "v"):
            bits, mode = getattr(self, f"{name}_bits"), getattr(self, f"{name}_quant")
            if mode not in ("minmax", "gauss"):
                raise ValueError(f"{name}_quant must be minmax or gauss")
            if not 1 <= bits <= (4 if mode == "gauss" else 8):
                raise ValueError(f"{name}_bits out of range for {mode}")
        for name in ("recent_bits", "restore_bits"):
            bits = getattr(self, name)
            if not 1 <= bits <= 8 and bits != 16:
                raise ValueError(f"{name} must be in 1..8 or 16")
        if self.k_group <= 0 or self.v_group <= 0:
            raise ValueError("group sizes must be positive")
        if self.entropy not in ("none", "zlib"):
            raise ValueError("entropy must be none or zlib")

    # ----------------------------------------------------------------- scoring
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

    # ----------------------------------------------------------------- restore
    @torch.no_grad()
    def _restore(self, kv, length):
        """Restore-token K/V, each [heads, n, dim], from one LoRA pass over the full cache."""
        model = self.model
        device = kv[0][0].device
        dtype = model.get_input_embeddings().weight.dtype
        cache = DynamicCache()
        for i, (k, v) in enumerate(kv):
            cache.update(k.to(dtype), v.to(dtype), i)
        lora = {name: t.to(device=device, dtype=dtype)
                for name, t in self.assets.items() if name.startswith("layers.")}
        scaling = self.assets["lora_scaling"]

        def adapter(a, b):
            def hook(module, args, output):
                x = args[0]
                return output + F.linear(F.linear(x, a.to(x.device)), b.to(x.device)) * scaling
            return hook

        embeddings = self.assets["restore_embeddings"].to(device=device, dtype=dtype)
        positions = torch.arange(length, length + len(embeddings), device=device)
        handles = []
        try:
            for i, layer in enumerate(model.model.layers):
                for target in LORA_TARGETS:
                    handles.append(layer.get_submodule(target).register_forward_hook(adapter(
                        lora[f"layers.{i}.{target}.lora_A"], lora[f"layers.{i}.{target}.lora_B"])))
            model.model(inputs_embeds=embeddings.unsqueeze(0), past_key_values=cache,
                        position_ids=positions.unsqueeze(0), cache_position=positions, use_cache=True)
        finally:
            for handle in handles:
                handle.remove()
        return [(layer.keys[0, :, length:].float(), layer.values[0, :, length:].float())
                for layer in cache.layers]

    def _key_shift(self, offset, device):
        """cos/sin that move post-RoPE keys by `offset` positions."""
        inv_freq = self.model.model.rotary_emb.inv_freq.float().to(device)
        angle = offset * torch.cat((inv_freq, inv_freq))
        return angle.cos(), angle.sin()

    # ------------------------------------------------------------ interface
    @torch.no_grad()
    def compress(self, kv, queries, info):
        if not kv or len(kv) != len(self.model.model.layers):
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
        if scores.shape != (len(kv), 1, heads, length):
            raise ValueError("scores must cover every layer, KV head and prompt token")
        restore = self._restore(kv, length)
        n = restore[0][0].shape[1]
        selected = _allocate(scores, self.keep_ratio, self.sink_tokens, self.recent_tokens, n)
        recent = min(self.recent_tokens, length)
        prefix = length - recent
        config = (self.k_bits, self.v_bits, self.recent_bits, self.restore_bits, self.k_group,
                  self.v_group, self.k_quant, self.v_quant, bool(self.rotate), self.entropy)
        layout = _layout(config)
        device = kv[0][0].device
        rot = _hadamard(dim).to(device) if self.rotate else None
        cos, sin = self._key_shift(-n, device)
        counts = torch.zeros((len(kv), heads), dtype=torch.int32)
        out = _Writer()
        for layer_idx, ((key, value), head_sel, (restore_k, restore_v)) in enumerate(
                zip(kv, selected, restore)):
            for h, indices in enumerate(head_sel):
                indices = indices[indices < prefix].to(key.device)
                counts[layer_idx, h] = len(indices)
                blocks = ((key[0, h].index_select(0, indices), value[0, h].index_select(0, indices)),
                          (key[0, h, prefix:], value[0, h, prefix:]),
                          (restore_k[h], restore_v[h]))
                for (k, v), spec in zip(blocks, layout):
                    if len(k):
                        k = k.float()
                        _encode_block(out, k * cos + rotate_half(k) * sin, v.float(), *spec, rot)
        raw = out.blob()
        if self.entropy == "zlib":
            raw = torch.frombuffer(bytearray(zlib.compress(raw.numpy().tobytes(), 9)),
                                   dtype=torch.uint8)
        # Kept as a uint8 tensor, never a bytes object: torch.save pickles with
        # protocol 2, which stores bytes as a latin-1 string about 1.5x larger.
        return {"format": FORMAT, "config": config, "length": length, "recent": recent,
                "restore": n, "dim": dim, "counts": counts, "blob": raw}

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed["format"] != FORMAT:
            raise ValueError("unsupported payload")
        config = compressed["config"]
        layout = _layout(config)
        rotate, entropy = config[8], config[9]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        blob = compressed["blob"]
        if entropy == "zlib":
            blob = torch.frombuffer(bytearray(zlib.decompress(blob.cpu().numpy().tobytes())),
                                    dtype=torch.uint8)
        reader = _Reader(blob.to(device))  # One host-to-device copy for the whole payload.
        counts = compressed["counts"].tolist()
        length, recent = compressed["length"], compressed["recent"]
        n, dim = compressed["restore"], compressed["dim"]
        heads = len(counts[0])
        rot = _hadamard(dim).to(device) if rotate else None
        width = max(length, max(map(max, counts)) + recent + n)
        result = []
        for row in counts:
            k_out = torch.zeros((1, heads, width, dim), dtype=torch.bfloat16, device=device)
            v_out = torch.zeros_like(k_out)
            mask = torch.zeros((1, heads, width), dtype=torch.bool, device=device)
            for h, count in enumerate(row):
                start = 0
                for size, spec in zip((count, recent, n), layout):
                    if size:
                        k, v = _decode_block(reader, size, dim, *spec, rot)
                        k_out[0, h, start:start + size] = k.to(torch.bfloat16)
                        v_out[0, h, start:start + size] = v.to(torch.bfloat16)
                        start += size
                mask[0, h, :start] = True
            result.append((k_out, v_out, mask))
        reader.done()
        return result
