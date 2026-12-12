# SPDX-License-Identifier: Apache-2.0
# KVzap predictor: NVIDIA/KVzap-mlp-Qwen3-8B, Apache-2.0.
# https://huggingface.co/nvidia/KVzap-mlp-Qwen3-8B
# Revision: bd5c5917846617da4311539859c137a262a6348b
# Route 1 v3 Codec:
#   - NVIDIA Original Adaptive KVzap-MLP Score Thresholding (score >= score_threshold)
#     with global safety guardrails [min_keep_ratio, max_keep_ratio] and dual-threshold
#     Tier-1/Tier-2 importance splitting (score >= score_threshold + tier1_margin)
#   - Inverse-RoPE Q-Weighted Pre-RoPE Key KLT + W_o-Weighted Value KLT
#   - 36-Layer End-to-End LM-Logit KL-Sensitivity Bit Allocation (L35)
#   - Split Recent Window (recent_hot sharp + recent_warm Tier-1) + Exact BF16 Sink 0
#   - Variance-Bucketed 5-Plane Unary Bitplane + Sparse-Gap + Raw-Sign + zlib Coding
"""KVzap-MLP Adaptive Score-Thresholding + Layer-Weighted KLT Bitplane-ECSQ (v3).

Upload BOTH compress.py and assets.pt (schema: kvzap-klt-assets-v2, ~90.73 MiB <= 100 MiB).

Why adaptive thresholding (v3) beats fixed keep_ratio (v2):
  KVzap-MLP outputs calibrated absolute log-importance scores per (layer, head, token).
  - On sparse/repetitive prompts, few tokens exceed `score_threshold`, so retention
    automatically shrinks to ~3-8% -> 200x-400x ratio with lossless retrieval.
  - On dense/high-entropy prompts (QA, word-counting, dense prose), retention
    automatically expands up to `max_keep_ratio` (~18-22%) -> protects accuracy!

Set `score_threshold = None` to fall back to fixed `keep_ratio` mode (v2 behavior).
All knobs are class attributes so sweeps can override them via --config.
"""
import math
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

FORMAT = "kvzap-klt-ecsq-v3"
ASSET_FORMAT = "kvzap-klt-assets-v2"

# Static variance-bucket boundaries on rho = calibrated_std / layer_delta.
_BUCKET_EDGES = (0.20, 0.28, 0.38, 0.50, 0.68, 0.92, 1.25, 1.70, 2.35, 3.35, 5.00, 1e9)
_N_BUCKETS = len(_BUCKET_EDGES)
_N_UNARY_PLANES = 5


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rope_tables(inv_freq: torch.Tensor, length: int, device: torch.device):
    pos = torch.arange(length, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq.to(device=device, dtype=torch.float32))
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


class _ByteWriter:
    def __init__(self):
        self.parts = []

    def u8(self, v: int):
        self.parts.append(struct.pack("<B", v))

    def u32(self, v: int):
        self.parts.append(struct.pack("<I", v))

    def blob(self, b: bytes):
        self.parts.append(struct.pack("<I", len(b)))
        if b:
            self.parts.append(b)

    def finish(self) -> torch.Tensor:
        raw = b"".join(self.parts)
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8)


class _ByteReader:
    def __init__(self, tensor: torch.Tensor):
        self.buf = memoryview(tensor.detach().cpu().contiguous().numpy().tobytes())
        self.pos = 0
        self.end = len(self.buf)

    def u8(self) -> int:
        v = self.buf[self.pos]
        self.pos += 1
        return int(v)

    def u32(self) -> int:
        v = struct.unpack_from("<I", self.buf, self.pos)[0]
        self.pos += 4
        return int(v)

    def blob(self) -> bytes:
        n = self.u32()
        if self.pos + n > self.end:
            raise ValueError("truncated payload")
        out = self.buf[self.pos : self.pos + n].tobytes()
        self.pos += n
        return out

    def done(self):
        if self.pos != self.end:
            raise ValueError(f"payload has {self.end - self.pos} trailing bytes")


def _encode_bits(bits_bool: np.ndarray, writer: _ByteWriter, level: int):
    """Losslessly encode a 1D bool array using the smallest of {all0, all1, packbits+zlib, sparse-gap+zlib}."""
    n = bits_bool.size
    if n == 0:
        writer.u8(2)
        return
    n_ones = int(bits_bool.sum())
    if n_ones == 0:
        writer.u8(2)
        return
    if n_ones == n:
        writer.u8(3)
        return

    packed_z = zlib.compress(np.packbits(bits_bool).tobytes(), level)
    if n_ones * 4 < n:  # p < 0.25: test sparse gap encoding and pick strictly smaller
        pos = np.flatnonzero(bits_bool)
        gaps = np.empty(n_ones, dtype=np.int32)
        gaps[0] = pos[0]
        if n_ones > 1:
            gaps[1:] = pos[1:] - pos[:-1] - 1
        lo = np.minimum(gaps, 255).astype(np.uint8)
        lo_z = zlib.compress(lo.tobytes(), level)
        hi = gaps[gaps >= 255] - 255
        hi_z = zlib.compress(hi.astype(np.uint32).tobytes(), level) if hi.size > 0 else b""
        if (12 + len(lo_z) + len(hi_z)) < (4 + len(packed_z)):
            writer.u8(1)
            writer.u32(n_ones)
            writer.blob(lo_z)
            writer.blob(hi_z)
            return

    writer.u8(0)
    writer.blob(packed_z)


def _decode_bits(reader: _ByteReader, n: int) -> np.ndarray:
    flag = reader.u8()
    if n == 0:
        return np.zeros(0, dtype=bool)
    if flag == 2:
        return np.zeros(n, dtype=bool)
    if flag == 3:
        return np.ones(n, dtype=bool)
    if flag == 0:
        packed = np.frombuffer(zlib.decompress(reader.blob()), dtype=np.uint8)
        return np.unpackbits(packed)[:n].astype(bool, copy=False)
    if flag == 1:
        n_ones = reader.u32()
        lo = np.frombuffer(zlib.decompress(reader.blob()), dtype=np.uint8).astype(np.int32)
        hi_blob = reader.blob()
        if hi_blob:
            hi = np.frombuffer(zlib.decompress(hi_blob), dtype=np.uint32).astype(np.int32)
            gaps = lo.copy()
            gaps[lo == 255] = 255 + hi
        else:
            gaps = lo
        if gaps.size != n_ones:
            raise ValueError("corrupted sparse gap stream")
        pos = np.cumsum(gaps + 1) - 1
        out = np.zeros(n, dtype=bool)
        out[pos] = True
        return out
    raise ValueError(f"unknown bit-stream flag {flag}")


def _encode_bucket(arr: np.ndarray, sign_chunks: list, writer: _ByteWriter, level: int):
    """Losslessly encode a 1D int16 array via 5 unary bitplanes + raw signs + unbounded escape tail."""
    if arr.size == 0:
        return
    nz = arr != 0
    _encode_bits(nz, writer, level)
    nz_vals = arr[nz]
    if nz_vals.size == 0:
        return
    sign_chunks.append((nz_vals < 0).astype(np.uint8))
    rem = np.abs(nz_vals.astype(np.int32)) - 1
    for _ in range(_N_UNARY_PLANES):
        gt = rem > 0
        _encode_bits(gt, writer, level)
        rem = rem[gt] - 1
        if rem.size == 0:
            return
    lo = np.minimum(rem, 255).astype(np.uint8)
    writer.blob(zlib.compress(lo.tobytes(), level))
    hi = rem[rem >= 255] - 255
    if hi.size > 0:
        writer.blob(zlib.compress(hi.astype(np.uint16).tobytes(), level))
    else:
        writer.blob(b"")


def _decode_bucket(reader: _ByteReader, n: int, signs_all: np.ndarray, sign_pos: int):
    if n == 0:
        return np.zeros(0, dtype=np.int16), sign_pos
    nz = _decode_bits(reader, n)
    n_nz = int(nz.sum())
    if n_nz == 0:
        return np.zeros(n, dtype=np.int16), sign_pos
    neg = signs_all[sign_pos : sign_pos + n_nz]
    sign_pos += n_nz

    plane_masks = []
    cur = n_nz
    for _ in range(_N_UNARY_PLANES):
        gt = _decode_bits(reader, cur)
        plane_masks.append(gt)
        cur = int(gt.sum())
        if cur == 0:
            break

    if cur > 0:
        lo = np.frombuffer(zlib.decompress(reader.blob()), dtype=np.uint8).astype(np.int32)
        hi_blob = reader.blob()
        if hi_blob:
            hi = np.frombuffer(zlib.decompress(hi_blob), dtype=np.uint16).astype(np.int32)
            rem = lo.copy()
            rem[lo == 255] = 255 + hi
        else:
            rem = lo
    else:
        rem = np.zeros(0, dtype=np.int32)

    for gt in reversed(plane_masks):
        full = np.zeros(gt.size, dtype=np.int32)
        if rem.size > 0:
            full[gt] = rem + 1
        rem = full

    mag = (rem + 1).astype(np.int16)
    vals = np.where(neg, -mag, mag)
    out = np.zeros(n, dtype=np.int16)
    out[nz] = vals
    return out, sign_pos


def _build_channel_buckets(stds: torch.Tensor, step_per_layer: torch.Tensor, rho_cut: float):
    """Precompute static channel -> bucket index lists for every (layer, head)."""
    L, H, _ = stds.shape
    edges = np.array(_BUCKET_EDGES, dtype=np.float32)
    stds_np = stds.cpu().numpy()
    steps_np = step_per_layer.cpu().numpy()
    plan = []
    for l in range(L):
        inv_step = 1.0 / float(steps_np[l])
        row = []
        for h in range(H):
            rhos = stds_np[l, h] * inv_step
            active = np.flatnonzero(rhos >= rho_cut)
            b_lists = [np.empty(0, dtype=np.int64) for _ in range(_N_BUCKETS)]
            if active.size > 0:
                b_ids = np.searchsorted(edges, rhos[active], side="left")
                b_ids = np.clip(b_ids, 0, _N_BUCKETS - 1)
                for b in range(_N_BUCKETS):
                    sel = active[b_ids == b]
                    if sel.size > 0:
                        b_lists[b] = sel
            row.append(b_lists)
        plan.append(row)
    return plan


class KVCompressor:
    # Adaptive NVIDIA KVzap thresholding (set score_threshold=None to use fixed keep_ratio)
    score_threshold = -3.2     # Keep free token (l, h, t) iff KVzap-MLP score >= score_threshold
    min_keep_ratio = 0.03      # Safety floor on total retained fraction (prevents collapse on extreme prompts)
    max_keep_ratio = 0.22      # Safety ceiling on total retained fraction (bounds size/latency on dense prompts)
    keep_ratio = 0.16          # Used only if score_threshold is None
    tier1_margin = 1.3         # Kept free token enters Tier-1 iff score >= score_threshold + tier1_margin (<=0 uses tier1_frac)
    tier1_frac = 0.25          # Fallback fraction of kept free tokens in Tier-1 (used if tier1_margin <= 0 or score_threshold is None)

    # Layer-Weighted KLT Quantization Steps (v2-proven crisp Tier-1 + compact Tier-2)
    k_delta_hi = 0.18          # Tier-1 K step (sharp on high-importance tokens + extra sinks + recent_warm)
    v_delta_hi = 0.130         # Tier-1 V step (optimal dV/dK ~ 0.72)
    k_delta_lo = 0.28          # Tier-2 background K step
    v_delta_lo = 0.205         # Tier-2 background V step
    k_delta_rec = 0.12         # Recent-Hot K step (<=0 uses k_delta_hi)
    v_delta_rec = 0.082        # Recent-Hot V step (<=0 uses v_delta_hi)
    layer_weight_power = 1.0   # 1.0 = L35 end-to-end KL sensitivity allocation across 36 layers
    rho_cut = 0.15             # Preserves heavy-tailed rare entity spikes while dropping dead tail dims

    # Sink & Recent Window Guardrails
    exact_sinks = 1            # Token 0 (<|im_start|>) lossless bf16
    sink_tokens = 16           # Tokens 1..15 always kept in Tier-1
    recent_tokens = 96         # Protected recent window (not evicted)
    recent_hot = 48            # Final N tokens at sharp rec precision; prior (recent_tokens - recent_hot) in Tier-1
    zlib_level = 6             # Fast C-speed lossless entropy coding
    query_window = 1           # Queries unused; observe_prefill sees all prompt tokens.

    def __init__(self, model, tokenizer):
        # Strictly zero references to model or tokenizer (two-process isolation).
        path = Path(__file__).resolve().with_name("assets.pt")
        asset = torch.load(path, map_location="cpu", weights_only=True)
        if asset.get("format") != ASSET_FORMAT:
            raise ValueError(f"invalid assets format: {asset.get('format')!r}")

        self.params = asset["state_dict"]
        self.inv_freq = asset["inv_freq"].float()
        self.k_mu = asset["k_mu"]                            # [L, H, D] fp16
        self.k_w = asset["k_w"].float()                      # [L, H, D] fp32
        self.k_V = asset["k_V"]                              # [L, H, D, D] fp16
        self.k_stds = asset["k_stds"].float()                # [L, H, D] fp32
        self.v_mu = asset["v_mu"]                            # [L, H, D] fp16
        self.v_D = asset["v_D"]                              # [L, H, D, D] fp16
        self.v_stds = asset["v_stds"].float()                # [L, H, D] fp32
        self.v_layer_scale = asset["v_layer_scale"].float()  # [L] fp32
        self.layer_k_mult = asset["layer_k_mult"].float()    # [L] fp32
        self.layer_v_mult = asset["layer_v_mult"].float()    # [L] fp32

        self._num_layers, self._num_heads, self._head_dim = self.k_mu.shape
        self._parts = [[] for _ in range(self._num_layers)]
        self._device_params = {}
        self._v_E_cache = {}
        self._plan_cache = {}

    # ----------------------------------------------------------------- scoring
    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        if not 0 <= layer_idx < self._num_layers:
            raise ValueError(f"unexpected layer_idx {layer_idx}")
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
            expected = (self._num_layers, 1, self._num_heads, info["context_length"])
            if tuple(scores.shape) != expected:
                raise ValueError(f"observed scores shape {tuple(scores.shape)} != expected {expected}")
            return scores
        finally:
            self._parts = [[] for _ in range(self._num_layers)]

    # ------------------------------------------------------------- KLT helpers
    def _layer_steps(self, dk: float, dv: float, lw_pow: float):
        if lw_pow == 0.0:
            k_steps = torch.full((self._num_layers,), float(dk), dtype=torch.float32)
            v_steps = self.v_layer_scale * float(dv)
        else:
            km = self.layer_k_mult.pow(float(lw_pow))
            vm = self.layer_v_mult.pow(float(lw_pow))
            k_steps = km * float(dk)
            v_steps = self.v_layer_scale * vm * float(dv)
        return k_steps, v_steps

    def _get_plan(self, dk: float, dv: float, rho_cut: float, lw_pow: float):
        key = (round(float(dk), 6), round(float(dv), 6), round(float(rho_cut), 6), round(float(lw_pow), 4))
        if key not in self._plan_cache:
            k_steps, v_steps = self._layer_steps(dk, dv, lw_pow)
            k_plan = _build_channel_buckets(self.k_stds, k_steps, float(rho_cut))
            v_plan = _build_channel_buckets(self.v_stds, v_steps, float(rho_cut))
            self._plan_cache[key] = (k_plan, v_plan, k_steps.tolist(), v_steps.tolist())
        return self._plan_cache[key]

    def _get_layer_klt_enc(self, l: int, device: torch.device):
        k_mu = self.k_mu[l].to(device=device, dtype=torch.float32)
        k_w = self.k_w[l].to(device=device, dtype=torch.float32)
        k_V = self.k_V[l].to(device=device, dtype=torch.float32)
        k_E = k_w.unsqueeze(-1) * k_V.transpose(-1, -2)

        v_mu = self.v_mu[l].to(device=device, dtype=torch.float32)
        cache_key = (l, str(device))
        if cache_key not in self._v_E_cache:
            v_D = self.v_D[l].to(device=device, dtype=torch.float32)
            self._v_E_cache[cache_key] = torch.linalg.inv(v_D)
        v_E = self._v_E_cache[cache_key]
        return k_mu, k_E, v_mu, v_E

    def _get_layer_klt_dec(self, l: int, device: torch.device):
        k_mu = self.k_mu[l].to(device=device, dtype=torch.float32)
        k_w = self.k_w[l].to(device=device, dtype=torch.float32)
        k_V = self.k_V[l].to(device=device, dtype=torch.float32)
        k_D = k_V / k_w.unsqueeze(-2)

        v_mu = self.v_mu[l].to(device=device, dtype=torch.float32)
        v_D = self.v_D[l].to(device=device, dtype=torch.float32)
        return k_mu, k_D, v_mu, v_D

    def _select_free_tiers(self, free_scores: torch.Tensor, length: int, fixed_per_head: int):
        """Select (t1_mask, t2_mask) over free_scores [L, H, free_len] using adaptive score_threshold
        with [min_keep_ratio, max_keep_ratio] guardrails, or fixed keep_ratio if score_threshold is None.
        """
        L, H, free_len = free_scores.shape
        t1_mask = torch.zeros((L, H, free_len), dtype=torch.bool)
        t2_mask = torch.zeros((L, H, free_len), dtype=torch.bool)
        if free_len == 0:
            return t1_mask, t2_mask

        n_heads_tot = L * H
        total_free = free_scores.numel()
        tau = self.score_threshold

        if tau is not None:
            tau_f = float(tau)
            min_budget = min(length, max(math.ceil(length * float(self.min_keep_ratio)), fixed_per_head))
            max_budget = min(length, max(math.ceil(length * float(self.max_keep_ratio)), min_budget))
            min_free = min(total_free, n_heads_tot * max(0, min_budget - fixed_per_head))
            max_free = min(total_free, n_heads_tot * max(0, max_budget - fixed_per_head))

            kept = free_scores >= tau_f
            n_kept = int(kept.sum().item())
            if n_kept < min_free:
                if min_free > 0:
                    top_idx = free_scores.reshape(-1).topk(min_free, sorted=False).indices
                    kept = torch.zeros_like(kept)
                    kept.view(-1)[top_idx] = True
                    n_kept = min_free
            elif n_kept > max_free:
                kept = torch.zeros_like(kept)
                if max_free > 0:
                    top_idx = free_scores.reshape(-1).topk(max_free, sorted=False).indices
                    kept.view(-1)[top_idx] = True
                n_kept = max_free

            if n_kept == 0:
                return t1_mask, t2_mask

            margin = float(self.tier1_margin)
            if margin > 0.0:
                t1_mask = kept & (free_scores >= (tau_f + margin))
                t2_mask = kept & (~t1_mask)
            else:
                t1_frac = max(0.0, min(1.0, float(self.tier1_frac)))
                n_t1 = int(round(n_kept * t1_frac))
                if n_t1 >= n_kept:
                    t1_mask = kept
                elif n_t1 <= 0:
                    t2_mask = kept
                else:
                    kept_idx = kept.reshape(-1).nonzero(as_tuple=False).flatten()
                    kept_sc = free_scores.reshape(-1).index_select(0, kept_idx)
                    t1_rel = kept_sc.topk(n_t1, sorted=False).indices
                    t1_mask.view(-1)[kept_idx.index_select(0, t1_rel)] = True
                    t2_mask = kept & (~t1_mask)
            return t1_mask, t2_mask

        # Fixed keep_ratio fallback (v2 mode)
        budget_per_head = min(length, max(math.ceil(length * float(self.keep_ratio)), fixed_per_head))
        free_budget_total = min(total_free, n_heads_tot * max(0, budget_per_head - fixed_per_head))
        if free_budget_total <= 0:
            return t1_mask, t2_mask
        top_idx = free_scores.reshape(-1).topk(free_budget_total, sorted=True).indices
        t1_frac = max(0.0, min(1.0, float(self.tier1_frac)))
        n_t1 = int(round(free_budget_total * t1_frac))
        if n_t1 > 0:
            t1_mask.view(-1)[top_idx[:n_t1]] = True
        if n_t1 < free_budget_total:
            t2_mask.view(-1)[top_idx[n_t1:]] = True
        return t1_mask, t2_mask

    # --------------------------------------------------------------- interface
    @torch.no_grad()
    def compress(self, kv, queries, info):
        if not kv or len(kv) != self._num_layers:
            raise ValueError(f"expected {self._num_layers} KV pairs")
        length = int(info["context_length"])
        if info["input_ids"].shape != (1, length):
            raise ValueError("input_ids must cover the complete compressed prompt")
        for k, v in kv:
            if (
                k.ndim != 4
                or k.shape != v.shape
                or k.shape[0] != 1
                or k.shape[1] != self._num_heads
                or k.shape[2] != length
                or k.shape[3] != self._head_dim
            ):
                raise ValueError("unexpected KV tensor shape")

        L, H, D = self._num_layers, self._num_heads, self._head_dim
        device = kv[0][0].device
        scores = self._compute_scores(kv, info)

        exact_s = min(int(self.exact_sinks), length)
        recent_tot = min(int(self.recent_tokens), max(0, length - exact_s))
        recent_hot = min(int(self.recent_hot), recent_tot)
        recent_warm = recent_tot - recent_hot
        hot_start = length - recent_hot
        warm_start = length - recent_tot
        extra_sinks = min(max(0, int(self.sink_tokens) - exact_s), max(0, warm_start - exact_s))
        free_start = exact_s + extra_sinks
        free_len = max(0, warm_start - free_start)

        fixed_per_head = exact_s + extra_sinks + recent_tot
        free_scores = scores[:, 0, :, free_start:warm_start].contiguous()
        t1_mask, t2_mask = self._select_free_tiers(free_scores, length, fixed_per_head)

        kept_free = t1_mask | t2_mask
        has_t2 = bool(t2_mask.any().item())

        dk_hi = float(self.k_delta_hi)
        dv_hi = float(self.v_delta_hi)
        dk_lo = float(self.k_delta_lo)
        dv_lo = float(self.v_delta_lo)
        dk_rec = float(self.k_delta_rec) if float(self.k_delta_rec) > 0 else dk_hi
        dv_rec = float(self.v_delta_rec) if float(self.v_delta_rec) > 0 else dv_hi
        lw_pow = float(self.layer_weight_power)
        rho_cut = float(self.rho_cut)
        zlevel = int(self.zlib_level)

        plans = [
            self._get_plan(dk_hi, dv_hi, rho_cut, lw_pow),
            self._get_plan(dk_lo, dv_lo, rho_cut, lw_pow) if has_t2 else None,
            self._get_plan(dk_rec, dv_rec, rho_cut, lw_pow) if recent_hot > 0 else None,
        ]

        cos_all, sin_all = _rope_tables(self.inv_freq, length, device)

        exact_sink_buf = None
        if exact_s > 0:
            exact_sink_buf = torch.empty((L, H, exact_s, 2, D), dtype=torch.bfloat16, device="cpu")

        extra_pos_gpu = (
            torch.arange(exact_s, free_start, device=device, dtype=torch.long)
            if extra_sinks > 0
            else None
        )
        warm_pos_gpu = (
            torch.arange(warm_start, hot_start, device=device, dtype=torch.long)
            if recent_warm > 0
            else None
        )

        t1_pos_lists = [[None] * H for _ in range(L)]
        t2_pos_lists = [[None] * H for _ in range(L)]
        for l in range(L):
            for h in range(H):
                p1 = t1_mask[l, h].nonzero(as_tuple=False).flatten()
                t1_pos_lists[l][h] = p1 + free_start if p1.numel() else p1
                if has_t2:
                    p2 = t2_mask[l, h].nonzero(as_tuple=False).flatten()
                    t2_pos_lists[l][h] = p2 + free_start if p2.numel() else p2

        staged = [[[] for _ in range(_N_BUCKETS)] for _ in range(3)]

        for l in range(L):
            k_layer, v_layer = kv[l]
            if exact_s > 0:
                exact_sink_buf[l, :, :, 0, :] = k_layer[0, :, :exact_s, :].cpu()
                exact_sink_buf[l, :, :, 1, :] = v_layer[0, :, :exact_s, :].cpu()

            k_mu, k_E, v_mu, v_E = self._get_layer_klt_enc(l, device)

            for g in (0, 1):
                if g == 1 and not has_t2:
                    continue
                k_plan, v_plan, k_steps_l, v_steps_l = plans[g]
                dk_l = k_steps_l[l]
                dv_l = v_steps_l[l]
                for h in range(H):
                    if g == 0:
                        pos_parts = []
                        if extra_pos_gpu is not None:
                            pos_parts.append(extra_pos_gpu)
                        if t1_pos_lists[l][h].numel():
                            pos_parts.append(t1_pos_lists[l][h].to(device))
                        if warm_pos_gpu is not None:
                            pos_parts.append(warm_pos_gpu)
                        if not pos_parts:
                            continue
                        pos = pos_parts[0] if len(pos_parts) == 1 else torch.cat(pos_parts)
                    else:
                        if not t2_pos_lists[l][h].numel():
                            continue
                        pos = t2_pos_lists[l][h].to(device)

                    k_post = k_layer[0, h].index_select(0, pos).float()
                    c_p = cos_all.index_select(0, pos)
                    s_p = sin_all.index_select(0, pos)
                    k_pre = k_post * c_p - _rotate_half(k_post) * s_p
                    zk = (k_pre - k_mu[h]) @ k_E[h]
                    qk_t = torch.round(zk / dk_l).clamp(-32767, 32767).to(torch.int16).t().cpu().numpy()

                    v_sel = v_layer[0, h].index_select(0, pos).float()
                    zv = (v_sel - v_mu[h]) @ v_E[h]
                    qv_t = torch.round(zv / dv_l).clamp(-32767, 32767).to(torch.int16).t().cpu().numpy()

                    kb_lists = k_plan[l][h]
                    vb_lists = v_plan[l][h]
                    for b in range(_N_BUCKETS):
                        k_chs = kb_lists[b]
                        if k_chs.size > 0:
                            staged[g][b].append(qk_t[k_chs].reshape(-1))
                        v_chs = vb_lists[b]
                        if v_chs.size > 0:
                            staged[g][b].append(qv_t[v_chs].reshape(-1))

            if recent_hot > 0:
                k_plan, v_plan, k_steps_l, v_steps_l = plans[2]
                dk_l = k_steps_l[l]
                dv_l = v_steps_l[l]
                rk_post = k_layer[0, :, hot_start:, :].float()
                rc = cos_all[hot_start:].unsqueeze(0)
                rs = sin_all[hot_start:].unsqueeze(0)
                rk_pre = rk_post * rc - _rotate_half(rk_post) * rs
                rzk = torch.bmm((rk_pre - k_mu.unsqueeze(1)), k_E)
                rqk = torch.round(rzk / dk_l).clamp(-32767, 32767).to(torch.int16).transpose(1, 2).cpu().numpy()

                rv_sel = v_layer[0, :, hot_start:, :].float()
                rzv = torch.bmm((rv_sel - v_mu.unsqueeze(1)), v_E)
                rqv = torch.round(rzv / dv_l).clamp(-32767, 32767).to(torch.int16).transpose(1, 2).cpu().numpy()

                for h in range(H):
                    kb_lists = k_plan[l][h]
                    vb_lists = v_plan[l][h]
                    for b in range(_N_BUCKETS):
                        k_chs = kb_lists[b]
                        if k_chs.size > 0:
                            staged[2][b].append(rqk[h, k_chs].reshape(-1))
                        v_chs = vb_lists[b]
                        if v_chs.size > 0:
                            staged[2][b].append(rqv[h, v_chs].reshape(-1))

        writer = _ByteWriter()

        if exact_s > 0:
            raw_sinks = exact_sink_buf.view(torch.uint8).numpy().tobytes()
            writer.blob(zlib.compress(raw_sinks, zlevel))

        if free_len > 0:
            _encode_bits(kept_free.numpy().reshape(-1), writer, zlevel)
            if has_t2:
                _encode_bits(t1_mask[kept_free].numpy(), writer, zlevel)

        sign_chunks = []
        bucket_writer = _ByteWriter()
        for b in range(_N_BUCKETS):
            parts = []
            for g in (0, 1, 2):
                if staged[g][b]:
                    parts.extend(staged[g][b])
            if parts:
                arr = np.concatenate(parts)
                _encode_bucket(arr, sign_chunks, bucket_writer, zlevel)

        if sign_chunks:
            writer.blob(np.packbits(np.concatenate(sign_chunks)).tobytes())
        else:
            writer.blob(b"")
        writer.parts.extend(bucket_writer.parts)

        blob = writer.finish()
        meta = (
            length,
            exact_s,
            extra_sinks,
            recent_tot,
            recent_hot,
            has_t2,
            dk_hi,
            dv_hi,
            dk_lo,
            dv_lo,
            dk_rec,
            dv_rec,
            lw_pow,
            rho_cut,
        )
        return {"format": FORMAT, "meta": meta, "blob": blob}

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed.get("format") != FORMAT:
            raise ValueError(f"unsupported payload format: {compressed.get('format')!r}")
        (
            length,
            exact_s,
            extra_sinks,
            recent_tot,
            recent_hot,
            has_t2,
            dk_hi,
            dv_hi,
            dk_lo,
            dv_lo,
            dk_rec,
            dv_rec,
            lw_pow,
            rho_cut,
        ) = compressed["meta"]

        L, H, D = self._num_layers, self._num_heads, self._head_dim
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        reader = _ByteReader(compressed["blob"])

        recent_warm = recent_tot - recent_hot
        hot_start = length - recent_hot
        warm_start = length - recent_tot
        free_start = exact_s + extra_sinks
        free_len = max(0, warm_start - free_start)

        exact_sink_buf = None
        if exact_s > 0:
            raw_sinks = zlib.decompress(reader.blob())
            exact_sink_buf = (
                torch.frombuffer(bytearray(raw_sinks), dtype=torch.uint8)
                .view(torch.bfloat16)
                .view(L, H, exact_s, 2, D)
            )

        t1_mask = np.zeros((L, H, free_len), dtype=bool)
        t2_mask = np.zeros((L, H, free_len), dtype=bool)
        if free_len > 0:
            kept_free = _decode_bits(reader, L * H * free_len).reshape(L, H, free_len)
            if has_t2:
                n_kept = int(kept_free.sum())
                is_t1_kept = _decode_bits(reader, n_kept)
                t1_mask[kept_free] = is_t1_kept
                t2_mask[kept_free] = ~is_t1_kept
            else:
                t1_mask = kept_free

        extra_arr = np.arange(exact_s, free_start, dtype=np.int64)
        warm_arr = np.arange(warm_start, hot_start, dtype=np.int64)
        t1_pos = [[None] * H for _ in range(L)]
        t2_pos = [[None] * H for _ in range(L)]
        n_t1 = np.zeros((L, H), dtype=np.int32)
        n_t2 = np.zeros((L, H), dtype=np.int32)
        for l in range(L):
            for h in range(H):
                p1_parts = []
                if extra_sinks > 0:
                    p1_parts.append(extra_arr)
                p1_free = np.flatnonzero(t1_mask[l, h]) + free_start
                if p1_free.size > 0:
                    p1_parts.append(p1_free)
                if recent_warm > 0:
                    p1_parts.append(warm_arr)
                p1 = np.concatenate(p1_parts) if p1_parts else np.empty(0, dtype=np.int64)
                t1_pos[l][h] = p1
                n_t1[l, h] = p1.size
                if has_t2:
                    p2 = np.flatnonzero(t2_mask[l, h]) + free_start
                    t2_pos[l][h] = p2
                    n_t2[l, h] = p2.size

        plans = [
            self._get_plan(dk_hi, dv_hi, rho_cut, lw_pow),
            self._get_plan(dk_lo, dv_lo, rho_cut, lw_pow) if has_t2 else None,
            self._get_plan(dk_rec, dv_rec, rho_cut, lw_pow) if recent_hot > 0 else None,
        ]

        bucket_sizes = [0] * _N_BUCKETS
        for g in (0, 1, 2):
            if plans[g] is None:
                continue
            k_plan, v_plan, _, _ = plans[g]
            for l in range(L):
                for h in range(H):
                    nt = int(n_t1[l, h]) if g == 0 else (int(n_t2[l, h]) if g == 1 else recent_hot)
                    if nt == 0:
                        continue
                    kb_lists = k_plan[l][h]
                    vb_lists = v_plan[l][h]
                    for b in range(_N_BUCKETS):
                        bucket_sizes[b] += (kb_lists[b].size + vb_lists[b].size) * nt

        signs_blob = reader.blob()
        if signs_blob:
            signs_all = np.unpackbits(np.frombuffer(signs_blob, dtype=np.uint8)).astype(bool, copy=False)
        else:
            signs_all = np.zeros(0, dtype=bool)
        sign_pos = 0

        bucket_arrays = [None] * _N_BUCKETS
        for b in range(_N_BUCKETS):
            if bucket_sizes[b] > 0:
                bucket_arrays[b], sign_pos = _decode_bucket(reader, bucket_sizes[b], signs_all, sign_pos)
            else:
                bucket_arrays[b] = np.zeros(0, dtype=np.int16)
        reader.done()

        cursors = [0] * _N_BUCKETS
        q_mats = {}
        rec_k_mats = np.zeros((L, H, recent_hot, D), dtype=np.int16) if recent_hot > 0 else None
        rec_v_mats = np.zeros((L, H, recent_hot, D), dtype=np.int16) if recent_hot > 0 else None

        for g in (0, 1, 2):
            if plans[g] is None:
                continue
            k_plan, v_plan, _, _ = plans[g]
            for l in range(L):
                for h in range(H):
                    nt = int(n_t1[l, h]) if g == 0 else (int(n_t2[l, h]) if g == 1 else recent_hot)
                    if nt == 0:
                        continue
                    qk_t = np.zeros((D, nt), dtype=np.int16)
                    qv_t = np.zeros((D, nt), dtype=np.int16)
                    kb_lists = k_plan[l][h]
                    vb_lists = v_plan[l][h]
                    for b in range(_N_BUCKETS):
                        k_chs = kb_lists[b]
                        if k_chs.size > 0:
                            cnt = k_chs.size * nt
                            c0 = cursors[b]
                            qk_t[k_chs] = bucket_arrays[b][c0 : c0 + cnt].reshape(k_chs.size, nt)
                            cursors[b] = c0 + cnt
                        v_chs = vb_lists[b]
                        if v_chs.size > 0:
                            cnt = v_chs.size * nt
                            c0 = cursors[b]
                            qv_t[v_chs] = bucket_arrays[b][c0 : c0 + cnt].reshape(v_chs.size, nt)
                            cursors[b] = c0 + cnt
                    if g == 2:
                        rec_k_mats[l, h] = qk_t.T
                        rec_v_mats[l, h] = qv_t.T
                    else:
                        q_mats[(g, l, h)] = (qk_t.T.copy(), qv_t.T.copy())

        cos_all, sin_all = _rope_tables(self.inv_freq, length, device)
        total_counts = exact_s + n_t1 + n_t2 + recent_hot
        width = max(1, int(total_counts.max()))

        result = []
        for l in range(L):
            k_out = torch.zeros((1, H, width, D), dtype=torch.bfloat16, device=device)
            v_out = torch.zeros_like(k_out)
            mask = torch.zeros((1, H, width), dtype=torch.bool, device=device)

            if exact_s > 0:
                k_out[0, :, :exact_s, :] = exact_sink_buf[l, :, :, 0, :].to(device)
                v_out[0, :, :exact_s, :] = exact_sink_buf[l, :, :, 1, :].to(device)

            k_mu, k_D, v_mu, v_D = self._get_layer_klt_dec(l, device)

            rk_post_bf = None
            rv_rec_bf = None
            if recent_hot > 0:
                _, _, rk_steps, rv_steps = plans[2]
                rzk = torch.from_numpy(rec_k_mats[l]).to(device=device, dtype=torch.float32) * rk_steps[l]
                rzv = torch.from_numpy(rec_v_mats[l]).to(device=device, dtype=torch.float32) * rv_steps[l]
                rk_pre = k_mu.unsqueeze(1) + torch.bmm(rzk, k_D)
                rv_rec_bf = (v_mu.unsqueeze(1) + torch.bmm(rzv, v_D)).to(torch.bfloat16)
                rc = cos_all[hot_start:].unsqueeze(0)
                rs = sin_all[hot_start:].unsqueeze(0)
                rk_post_bf = (rk_pre * rc + _rotate_half(rk_pre) * rs).to(torch.bfloat16)

            for h in range(H):
                off = exact_s
                for g in (0, 1):
                    nt = int(n_t1[l, h]) if g == 0 else int(n_t2[l, h])
                    if nt == 0:
                        continue
                    _, _, k_steps_l, v_steps_l = plans[g]
                    qk_np, qv_np = q_mats[(g, l, h)]
                    zk = torch.from_numpy(qk_np).to(device=device, dtype=torch.float32) * k_steps_l[l]
                    zv = torch.from_numpy(qv_np).to(device=device, dtype=torch.float32) * v_steps_l[l]
                    k_pre = k_mu[h] + zk @ k_D[h]
                    v_rec = v_mu[h] + zv @ v_D[h]

                    pos_arr = t1_pos[l][h] if g == 0 else t2_pos[l][h]
                    pos_t = torch.from_numpy(pos_arr).to(device=device, dtype=torch.long)
                    c_p = cos_all.index_select(0, pos_t)
                    s_p = sin_all.index_select(0, pos_t)
                    k_post = k_pre * c_p + _rotate_half(k_pre) * s_p

                    k_out[0, h, off : off + nt, :] = k_post.to(torch.bfloat16)
                    v_out[0, h, off : off + nt, :] = v_rec.to(torch.bfloat16)
                    off += nt

                if recent_hot > 0:
                    k_out[0, h, off : off + recent_hot, :] = rk_post_bf[h]
                    v_out[0, h, off : off + recent_hot, :] = rv_rec_bf[h]
                    off += recent_hot

                mask[0, h, :off] = True

            result.append((k_out, v_out, mask))

        return result
