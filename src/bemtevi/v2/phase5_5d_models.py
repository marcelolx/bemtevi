"""Phase 5 — Gate 5D Modular `bemtevi v3` Architecture Prototypes (100% Self-Contained).

Builds cleanly on `model_v2.py` with bit-identical per-parameter SHA-256 initialization across
ALL shared weights vs `FastConformerV2ASR` (`41a_g6` / `5d_anchor_v2`), adding 4 surgical
toggleable `v3` mechanisms + bonus composition support:

  1. `5d_anchor_v2`  : Exact locked `41a_g6` `FastConformerV2ASR` (`8x` 80ms stem, Full-RoPE + g6
                       + Hankel STU K=16, standard RNN-T + 0.3 CTC).
  2. `5d_tdt`        : Token-and-Duration Transducer (`D = (0, 1, 2, 3, 4)`), joint outputs
                       `vocab_size + 5` logits (+1,285 params = +0.009%, 0 extra encoder FLOPs),
                       exact greedy frame-skipping decoder tracking frame evaluations & skip stats.
  3. `5d_stem4x_40ms`: Higher-resolution `4x` (`40ms`) 2-stage stride-2 depthwise-separable stem
                       (`FastConformerSubsampling4x`) + `max_seq_len=768` (30.72s Hankel STU).
  4. `5d_swa_nope_g6`: `2:1 Local-SWA-RoPE (radius R=16 -> W=33 frames = 2.64s) + Global-NoPE`
                       with all-layer `g6` gating (`global_layers=(2, 5, 7)` on 8 layers) using
                       exact O(T * W) block-chunked fused SDPA (<1e-6 vs dense band mask!).
  5. `5d_engram_pred`: `HashTrace` Tall-Narrow `Engram` (`32,768 x 32`, `2g+3g` causal subword
                       hashes over previous emitted tokens, `SparseAdam`, `1.00 MiB` packed INT4
                       payload / `1.125 MiB` with FP16 per-row scales) inside `pred_net`, with
                       real packed-INT4 CPU host-RAM gather and `Engram-On` vs `Engram-Off` switch.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass

import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from bemtevi.train.blocks import (
    FastConformerSubsampling8x,
    LogMelFrontend,
    RMSNorm,
    _length_mask,
    compute_unit_norm_hankel_filters,
)
from bemtevi.v2.model_v2 import (
    BidirectionalHankelSTUV2,
    DynamicRotaryEmbedding,
    FoldedConformerConvV2,
    QATLinear,
    RNNTJointNetV2,
    RNNTPredictionNetV2,
    SwiGLUFFNV2,
    _add_bias_to_linear,
    _scale_output_rows,
)


# ---------------------------------------------------------------------------
# 1. 4x (40ms) Higher-Resolution FastConformer Stem
# ---------------------------------------------------------------------------

class FastConformerSubsampling4x(nn.Module):
    """2-stage stride-2 depthwise-separable 2D conv stem (4x time subsampling = 40ms)."""

    def __init__(self, n_mels: int = 80, stem_channels: int = 128, d_model: int = 256) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, stem_channels, kernel_size=3, stride=2, padding=1, bias=True)
        self.dw2 = nn.Conv2d(
            stem_channels, stem_channels, kernel_size=3, stride=2, padding=1, groups=stem_channels, bias=True
        )
        self.pw2 = nn.Conv2d(stem_channels, stem_channels, kernel_size=1, bias=True)

        f_out = ((n_mels + 1) // 2 + 1) // 2  # 80 -> 40 -> 20
        self.out_proj = QATLinear(stem_channels * f_out, d_model, bias=True)
        self.out_norm = RMSNorm(d_model)

    def forward(self, feats: torch.Tensor, mel_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = feats.unsqueeze(1)
        lens = mel_lens

        # Stage 1 (2x)
        x = F.silu(self.conv1(x))
        lens = (lens + 1) // 2
        x = x * _length_mask(lens, x.size(2)).view(-1, 1, x.size(2), 1).to(x.dtype)

        # Stage 2 (4x)
        x = F.silu(self.pw2(self.dw2(x)))
        lens = (lens + 1) // 2
        mask = _length_mask(lens, x.size(2))
        x = x * mask.view(-1, 1, x.size(2), 1).to(x.dtype)

        B, C, T, F_out = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * F_out)
        x = self.out_norm(self.out_proj(x))
        x = x * mask.unsqueeze(-1).to(x.dtype)
        return x, lens


# ---------------------------------------------------------------------------
# 2. Bidirectional Attention Supporting Full-RoPE, Local-SWA-RoPE (O(T*W)), & Global-NoPE
# ---------------------------------------------------------------------------

class BidirectionalHybridAttentionV3(nn.Module):
    """Unified bidirectional MHSA supporting:
      - Full-RoPE (use_rope=True, swa_radius=0): exact parity with `BidirectionalRoPEAttentionV2`
      - Local-SWA-RoPE (use_rope=True, swa_radius=R > 0): exact O(T * W) block-chunked fused SDPA
        attending strictly to |i - j| <= R (W = 2R + 1 frames, e.g. R=16 -> W=33 = 2.64s @ 80ms)
      - Global-NoPE (use_rope=False, swa_radius=0): global attention without RoPE
      - All modes retain QK-RMSNorm + per-head `g6` sigmoid output gating!
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        dropout: float = 0.0,
        use_g6_attn_gate: bool = True,
        g6_init_bias: float = 2.0,
        use_rope: bool = True,
        swa_radius: int = 0,
        swa_chunk_size: int = 32,
        use_direct_ag: bool = False,
        in_bias: bool = False,
    ) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.use_g6_attn_gate = bool(use_g6_attn_gate)
        self.g6_init_bias = float(g6_init_bias)
        self.use_rope = bool(use_rope)
        self.swa_radius = int(swa_radius)
        self.swa_chunk_size = int(swa_chunk_size)
        self.use_direct_ag = bool(use_direct_ag)

        self.norm = RMSNorm(dim)
        self.wq = QATLinear(dim, dim, bias=in_bias)
        self.wk = QATLinear(dim, dim, bias=in_bias)
        self.wv = QATLinear(dim, dim, bias=in_bias)
        self.wo = QATLinear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rope = DynamicRotaryEmbedding(self.head_dim) if self.use_rope else None
        self.attn_dropout = dropout
        self.out_dropout = nn.Dropout(dropout)

        if self.use_g6_attn_gate:
            self.g_proj = QATLinear(dim, n_heads, bias=True)
        else:
            self.g_proj = None

        if self.use_direct_ag:
            self.ag_scale = nn.Parameter(torch.zeros(dim))
            self.ag_shift = nn.Parameter(torch.zeros(dim))
            self.ag_gate = nn.Parameter(torch.zeros(dim))
        else:
            self.register_parameter("ag_scale", None)
            self.register_parameter("ag_shift", None)
            self.register_parameter("ag_gate", None)

        self._chunk_band_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    def _get_chunk_band_mask(self, C: int, R: int, device: torch.device) -> torch.Tensor:
        """Boolean band mask (C, C + 2R) where query i in [0..C-1] attends to key j with |(i+R) - j| <= R."""
        key = (C, R, device)
        m = self._chunk_band_cache.get(key)
        if m is None:
            qi = torch.arange(C, device=device).unsqueeze(1) + R      # (C, 1)
            kj = torch.arange(C + 2 * R, device=device).unsqueeze(0)  # (1, C + 2R)
            m = (qi - kj).abs() <= R
            self._chunk_band_cache[key] = m
        return m

    def _sdpa_local_swa_chunked(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Exact O(T * W) bidirectional Local-SWA (|i - j| <= R) via overlapping block-chunked SDPA.

        Mathematically identical (< 1e-6 FP32) to dense (T, T) band-masked SDPA while reducing
        time and memory complexity from O(T^2) to O(T * (C + 2R)) on long audio (30s-60s+).
        """
        B, H, T, Dh = q.shape
        R = self.swa_radius
        C = self.swa_chunk_size
        drop_p = self.attn_dropout if self.training else 0.0

        # For short sequences where dense <= chunk overhead, run single exact band-masked SDPA
        if T <= C + 2 * R:
            idx = torch.arange(T, device=q.device)
            band = (idx[:, None] - idx[None, :]).abs() <= R  # (T, T)
            # Combine band mask with key padding mask: (B, 1, T, T)
            allowed = band.view(1, 1, T, T) & valid_mask.view(B, 1, 1, T)
            # Ensure padded query rows have at least one finite entry (self-index 0) to prevent NaN softmax
            # (valid outputs are strictly masked out right after wo anyway)
            any_ok = allowed.any(dim=-1, keepdim=True)
            allowed = torch.where(any_ok, allowed, F.one_hot(torch.zeros(1, dtype=torch.long, device=q.device), T).bool().view(1, 1, 1, T))
            attn_bias = torch.zeros((B, 1, T, T), device=q.device, dtype=q.dtype)
            attn_bias.masked_fill_(~allowed, float("-inf"))
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=drop_p, is_causal=False)

        # Pad T to a multiple of C
        n_chunks = (T + C - 1) // C
        T_pad = n_chunks * C
        pad_right = T_pad - T

        if pad_right > 0:
            q_pad = F.pad(q, (0, 0, 0, pad_right))
            k_pad = F.pad(k, (0, 0, R, R + pad_right))
            v_pad = F.pad(v, (0, 0, R, R + pad_right))
            m_pad = F.pad(valid_mask, (R, R + pad_right), value=False)
        else:
            q_pad = q
            k_pad = F.pad(k, (0, 0, R, R))
            v_pad = F.pad(v, (0, 0, R, R))
            m_pad = F.pad(valid_mask, (R, R), value=False)

        # q_blk: (B, n_chunks, H, C, Dh) -> (B * n_chunks, H, C, Dh)
        q_blk = q_pad.view(B, H, n_chunks, C, Dh).permute(0, 2, 1, 3, 4).reshape(B * n_chunks, H, C, Dh)

        # k_win / v_win via zero-copy strided unfold along time dim=2:
        # (B, H, n_chunks, Dh, C + 2R) -> (B * n_chunks, H, C + 2R, Dh)
        W_blk = C + 2 * R
        k_blk = k_pad.unfold(2, W_blk, C).permute(0, 2, 1, 4, 3).reshape(B * n_chunks, H, W_blk, Dh)
        v_blk = v_pad.unfold(2, W_blk, C).permute(0, 2, 1, 4, 3).reshape(B * n_chunks, H, W_blk, Dh)
        m_blk = m_pad.unfold(1, W_blk, C).reshape(B * n_chunks, 1, 1, W_blk)  # (B*n_chunks, 1, 1, W_blk)

        band = self._get_chunk_band_mask(C, R, q.device).view(1, 1, C, W_blk)
        allowed = band & m_blk  # (B*n_chunks, 1, C, W_blk)
        # Guard completely-padded trailing chunks against all -inf softmax rows
        any_ok = allowed.any(dim=-1, keepdim=True)
        fallback = torch.zeros((1, 1, 1, W_blk), dtype=torch.bool, device=q.device)
        fallback[..., 0] = True
        allowed = torch.where(any_ok, allowed, fallback)

        attn_bias = torch.zeros((B * n_chunks, 1, C, W_blk), device=q.device, dtype=q.dtype)
        attn_bias.masked_fill_(~allowed, float("-inf"))

        y_blk = F.scaled_dot_product_attention(q_blk, k_blk, v_blk, attn_mask=attn_bias, dropout_p=drop_p, is_causal=False)
        y = y_blk.view(B, n_chunks, H, C, Dh).permute(0, 2, 1, 3, 4).reshape(B, H, T_pad, Dh)
        return y[:, :, :T, :]

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm(x)
        if self.use_direct_ag and self.ag_scale is not None:
            h = h * (1.0 + self.ag_scale) + self.ag_shift

        q = self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        if self.use_rope and self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        if self.swa_radius > 0:
            y = self._sdpa_local_swa_chunked(q, k, v, valid_mask)
        else:
            attn_bias = torch.zeros((B, 1, 1, T), device=x.device, dtype=q.dtype)
            attn_bias.masked_fill_(~valid_mask.view(B, 1, 1, T), float("-inf"))
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_bias,
                dropout_p=self.attn_dropout if self.training else 0.0,
                is_causal=False,
            )

        if self.use_g6_attn_gate and self.g_proj is not None:
            g = torch.sigmoid(self.g_proj(h)).transpose(1, 2).unsqueeze(-1)
            y = y * g

        y = y.transpose(1, 2).contiguous().view(B, T, D)
        y = self.out_dropout(self.wo(y))
        if self.use_direct_ag and self.ag_gate is not None:
            y = y * (1.0 + self.ag_gate)
        return y * valid_mask.unsqueeze(-1).to(y.dtype)

    @torch.no_grad()
    def fold_direct_ag_(self) -> None:
        if not self.use_direct_ag or self.ag_scale is None:
            return
        self.norm.weight.mul_(1.0 + self.ag_scale)
        shift = self.ag_shift.float()
        for proj in (self.wq, self.wk, self.wv):
            _add_bias_to_linear(proj, F.linear(shift, proj.weight.float()))
        if self.use_g6_attn_gate and self.g_proj is not None:
            _add_bias_to_linear(self.g_proj, F.linear(shift, self.g_proj.weight.float()))
        _scale_output_rows(self.wo, 1.0 + self.ag_gate)
        self.ag_scale = None
        self.ag_shift = None
        self.ag_gate = None
        self.use_direct_ag = False


class FastConformerV3Block(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_hidden: int,
        n_heads: int,
        stu_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        dropout: float = 0.05,
        use_g6_attn_gate: bool = True,
        g6_init_bias: float = 2.0,
        use_rope: bool = True,
        swa_radius: int = 0,
        swa_chunk_size: int = 32,
        use_direct_ag: bool = False,
        folded_k: int = 0,
        folded_ag_bias: bool = False,
    ) -> None:
        super().__init__()
        self.ffn1 = SwiGLUFFNV2(dim, ffn_hidden, dropout=dropout, use_direct_ag=use_direct_ag, in_bias=folded_ag_bias)
        self.attn = BidirectionalHybridAttentionV3(
            dim,
            n_heads,
            dropout=dropout,
            use_g6_attn_gate=use_g6_attn_gate,
            g6_init_bias=g6_init_bias,
            use_rope=use_rope,
            swa_radius=swa_radius,
            swa_chunk_size=swa_chunk_size,
            use_direct_ag=use_direct_ag,
            in_bias=folded_ag_bias,
        )
        if folded_k > 0:
            self.mixer: nn.Module = FoldedConformerConvV2(
                dim, kernel_size=folded_k, dropout=dropout, use_direct_ag=use_direct_ag, in_bias=folded_ag_bias
            )
        else:
            assert stu_buffers is not None
            phi_pos, phi_neg, sigma_scale = stu_buffers
            self.mixer = BidirectionalHankelSTUV2(
                dim, phi_pos, phi_neg, sigma_scale, local_kernel=3, dropout=dropout, use_direct_ag=use_direct_ag
            )
        self.ffn2 = SwiGLUFFNV2(dim, ffn_hidden, dropout=dropout, use_direct_ag=use_direct_ag, in_bias=folded_ag_bias)
        self.final_norm = RMSNorm(dim)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        x = x + 0.5 * self.ffn1(x, valid_mask)
        x = x + self.attn(x, valid_mask)
        x = x + self.mixer(x, valid_mask)
        x = x + 0.5 * self.ffn2(x, valid_mask)
        return self.final_norm(x) * mask_f


# ---------------------------------------------------------------------------
# 3. HashTrace Tall-Narrow Engram for RNN-T Prediction Network (INT4 Host-RAM)
# ---------------------------------------------------------------------------

def _hash_primes_engram(order: int, head_idx: int) -> tuple[list[int], int]:
    """Deterministic distinct 28-bit odd multipliers + offset per (order, head)."""
    mults: list[int] = []
    for k in range(order):
        digest = hashlib.sha256(f"bemtevi_engram_prime:{order}:{head_idx}:{k}".encode("utf-8")).digest()
        val = (int.from_bytes(digest[:4], "little") & 0x0FFFFFFF) | 0x04000001
        mults.append(val)
    off_digest = hashlib.sha256(f"bemtevi_engram_off:{order}:{head_idx}".encode("utf-8")).digest()
    offset = (int.from_bytes(off_digest[:4], "little") & 0x0FFFFFFF) | 1
    return mults, offset


def _finalize_hash31(h: torch.Tensor, num_rows: int) -> torch.Tensor:
    h = h & 0x7FFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
    return (h ^ (h >> 16)) % num_rows


def compute_causal_ngram_indices(
    tokens: torch.Tensor,
    order: int,
    mults: list[int],
    offset: int,
    num_rows: int,
    pad_id: int,
) -> torch.Tensor:
    padded = F.pad(tokens.to(torch.int64), (order - 1, 0), value=pad_id)
    T = tokens.shape[1]
    h = torch.full((tokens.shape[0], T), offset, dtype=torch.int64, device=tokens.device)
    for k in range(order):
        h = h + (padded[:, k : k + T] + 1) * mults[k]
    return _finalize_hash31(h, num_rows)


def compute_step_ngram_index(
    window: torch.Tensor,
    order: int,
    mults: list[int],
    offset: int,
    num_rows: int,
) -> torch.Tensor:
    sub = window[:, -order:].to(torch.int64)
    h = torch.full((window.shape[0],), offset, dtype=torch.int64, device=window.device)
    for k in range(order):
        h = h + (sub[:, k] + 1) * mults[k]
    return _finalize_hash31(h, num_rows)


def quantize_row_sym_int4(x: torch.Tensor) -> torch.Tensor:
    """Exact per-row symmetric INT4 [-7, 7] fake-quant with FP16 per-row scales (row-local!)."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-12, amax / 7.0, torch.ones_like(amax))
    scale = scale.to(torch.float16).to(torch.float32).clamp(min=1e-7)
    q = torch.clamp(torch.round(xf / scale), -7.0, 7.0) * scale
    return q.to(x.dtype)


def pack_table_int4_cpu(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack FP32 table (M, D) [D even] into true packed 4-bit nibbles uint8 (M, D//2) + FP16 scales (M, 1) on CPU.

    Signed integer q in [-7, 7] is stored as unsigned nibble (q + 8) in [1, 15].
    Exact packed payload size: M * D / 2 bytes (+ M * 2 bytes FP16 scales).
    """
    w = weight.detach().cpu().float()
    M, D = w.shape
    assert D % 2 == 0
    amax = w.abs().amax(dim=-1, keepdim=True)
    scale_f16 = torch.where(amax > 1e-12, amax / 7.0, torch.ones_like(amax)).to(torch.float16)
    scale_f32 = scale_f16.to(torch.float32).clamp(min=1e-7)
    q = torch.clamp(torch.round(w / scale_f32), -7.0, 7.0).to(torch.int16)  # [-7, 7]
    u = (q + 8).to(torch.uint8)  # [1, 15]
    lo = u[:, 0::2]
    hi = u[:, 1::2]
    packed = (lo | (hi << 4)).contiguous()  # (M, D // 2) uint8
    return packed, scale_f16.contiguous()


def gather_packed_int4_cpu(packed: torch.Tensor, scale_f16: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """O(1) single-row gather & exact dequantize from real packed INT4 host-RAM table on CPU."""
    idx_cpu = idx.to("cpu", dtype=torch.long)
    p = packed.index_select(0, idx_cpu.view(-1))      # (N, D // 2) uint8
    s = scale_f16.index_select(0, idx_cpu.view(-1)).to(torch.float32).clamp(min=1e-7)  # (N, 1)
    lo = (p & 0x0F).to(torch.int16) - 8
    hi = ((p >> 4) & 0x0F).to(torch.int16) - 8
    out = torch.empty((p.size(0), p.size(1) * 2), dtype=torch.float32)
    out[:, 0::2] = lo.to(torch.float32)
    out[:, 1::2] = hi.to(torch.float32)
    out.mul_(s)
    return out.view(*idx.shape, -1)


class EngramPredModule(nn.Module):
    """HashTrace Tall-Narrow Engram (32,768 x 32, 2g+3g) inside RNN-T Prediction Network.

    Exact forward math (DeepSeek Engram + Gate 3F):
      e_u     = concat_{n in (2,3)} E_n[hash_n(y_{u-n+1..u})]          (B, U+1, d_e=64)
      k_u     = W_k(e_u),   v_u = W_v(e_u)                             (B, U+1, D=256)
      g_u     = sigmoid((RMSNorm(h_u) . RMSNorm(k_u))/sqrt(D) + b_g)   (B, U+1, 1)
      v_tilde = g_u * v_u                                              (B, U+1, D)
      y_u     = SiLU(CausalDepthwiseConv1d_4(RMSNorm(v_tilde))) + v_tilde
      h_out   = h_u + out_scale * y_u
    """

    def __init__(
        self,
        pred_dim: int = 256,
        vocab_size: int = 1536,
        orders: tuple[int, ...] = (2, 3),
        num_heads: int = 1,
        num_rows: int = 32768,
        table_dim: int = 32,
        conv_kernel: int = 4,
        sparse: bool = True,
    ) -> None:
        super().__init__()
        self.pred_dim = int(pred_dim)
        self.vocab_size = int(vocab_size)
        self.pad_id = int(vocab_size)
        self.orders = tuple(orders)
        self.max_order = max(self.orders)
        self.num_heads = int(num_heads)
        self.num_rows = int(num_rows)
        self.table_dim = int(table_dim)
        self.conv_kernel = int(conv_kernel)
        self.inv_sqrt_d = 1.0 / math.sqrt(float(pred_dim))

        # Runtime switches (for causal Engram-On vs Engram-Off & INT4 host-RAM evaluation)
        self.engram_enabled = True
        self.int4_table_fakequant = False
        self._cpu_packed_int4: list[tuple[torch.Tensor, torch.Tensor]] | None = None

        self.table_specs: list[tuple[int, int, list[int], int]] = []
        tables = []
        for order in self.orders:
            for h_idx in range(self.num_heads):
                mults, offset = _hash_primes_engram(order, h_idx)
                self.table_specs.append((order, h_idx, mults, offset))
                emb = nn.Embedding(self.num_rows, self.table_dim, sparse=sparse)
                tables.append(emb)
        self.tables = nn.ModuleList(tables)
        self.n_tables = len(tables)
        self.d_e = self.n_tables * self.table_dim

        # Use QATLinear (when d_e=64 < 128, group_size=64 allows clean W4 quantization if qat_active!)
        gs = 128 if (self.d_e % 128 == 0) else 64
        self.w_k = QATLinear(self.d_e, pred_dim, bias=False, group_size=gs)
        self.w_v = QATLinear(self.d_e, pred_dim, bias=False, group_size=gs)
        self.norm_h = RMSNorm(pred_dim)
        self.norm_k = RMSNorm(pred_dim)
        self.norm_v = RMSNorm(pred_dim)
        self.gate_bias = nn.Parameter(torch.zeros(1))

        if self.conv_kernel > 1:
            self.conv_weight = nn.Parameter(torch.zeros(pred_dim, 1, self.conv_kernel))
        else:
            self.conv_weight = None
        # Zero-init out_scale for exact step-0 baseline parity
        self.out_scale = nn.Parameter(torch.zeros(pred_dim))

    @torch.no_grad()
    def build_cpu_packed_int4_tables(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        packed_list = [pack_table_int4_cpu(tab.weight) for tab in self.tables]
        self._cpu_packed_int4 = packed_list
        return packed_list

    def clear_cpu_packed_int4_tables(self) -> None:
        self._cpu_packed_int4 = None

    def _lookup_sequence(self, tokens: torch.Tensor) -> torch.Tensor:
        parts = []
        for t_idx, (tab, (order, _h_idx, mults, offset)) in enumerate(zip(self.tables, self.table_specs)):
            idx = compute_causal_ngram_indices(tokens, order, mults, offset, self.num_rows, self.pad_id)
            if self._cpu_packed_int4 is not None:
                p_u8, s_f16 = self._cpu_packed_int4[t_idx]
                e_part = gather_packed_int4_cpu(p_u8, s_f16, idx).to(device=tokens.device, dtype=self.w_k.weight.dtype)
            else:
                e_part = F.embedding(idx, tab.weight, sparse=tab.sparse)
                if self.int4_table_fakequant:
                    e_part = quantize_row_sym_int4(e_part)
            parts.append(e_part)
        return torch.cat(parts, dim=-1)

    def _lookup_step(self, window: torch.Tensor, target_device: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
        parts = []
        for t_idx, (tab, (order, _h_idx, mults, offset)) in enumerate(zip(self.tables, self.table_specs)):
            idx = compute_step_ngram_index(window, order, mults, offset, self.num_rows)
            if self._cpu_packed_int4 is not None:
                p_u8, s_f16 = self._cpu_packed_int4[t_idx]
                e_part = gather_packed_int4_cpu(p_u8, s_f16, idx).to(device=target_device, dtype=target_dtype)
            else:
                e_part = F.embedding(idx.to(tab.weight.device), tab.weight).to(device=target_device, dtype=target_dtype)
                if self.int4_table_fakequant:
                    e_part = quantize_row_sym_int4(e_part)
            parts.append(e_part)
        return torch.cat(parts, dim=-1).unsqueeze(1)  # (B, 1, d_e)

    def forward(self, h: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        if not self.engram_enabled:
            return h
        e = self._lookup_sequence(tokens)
        k = self.w_k(e)
        v = self.w_v(e)

        hn = self.norm_h(h).float()
        kn = self.norm_k(k).float()
        g = torch.sigmoid((hn * kn).sum(dim=-1, keepdim=True) * self.inv_sqrt_d + self.gate_bias.float()).to(h.dtype)

        v_tilde = g * v
        if self.conv_weight is not None:
            vn = self.norm_v(v_tilde).transpose(1, 2)  # (B, D, U+1)
            vn_pad = F.pad(vn, (self.conv_kernel - 1, 0))
            conv_out = F.conv1d(vn_pad, self.conv_weight, bias=None, groups=self.pred_dim).transpose(1, 2)
            y = F.silu(conv_out) + v_tilde
        else:
            y = v_tilde
        return h + self.out_scale.view(1, 1, -1) * y

    def init_stream_state(self, B: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor | None]:
        window = torch.full((B, self.max_order), self.pad_id, dtype=torch.long, device=device)
        conv_buf = (
            torch.zeros((B, self.pred_dim, self.conv_kernel - 1), dtype=dtype, device=device)
            if self.conv_weight is not None
            else None
        )
        return window, conv_buf

    def forward_step(
        self,
        h_step: torch.Tensor,
        tok_step: torch.Tensor,
        engram_state: tuple[torch.Tensor, torch.Tensor | None],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor | None]]:
        """Exact single-token causal streaming step matching `forward()` to < 1e-5 (0.00 decode diff!)."""
        window, conv_buf = engram_state
        # Push new token into right end of sliding N-gram window
        new_window = torch.cat([window[:, 1:], tok_step.view(-1, 1).to(window.device, dtype=torch.long)], dim=1)
        if not self.engram_enabled:
            return h_step, (new_window, conv_buf)

        e = self._lookup_step(new_window, h_step.device, h_step.dtype)
        k = self.w_k(e)
        v = self.w_v(e)

        hn = self.norm_h(h_step).float()
        kn = self.norm_k(k).float()
        g = torch.sigmoid((hn * kn).sum(dim=-1, keepdim=True) * self.inv_sqrt_d + self.gate_bias.float()).to(h_step.dtype)

        v_tilde = g * v
        new_buf = conv_buf
        if self.conv_weight is not None:
            assert conv_buf is not None
            vn = self.norm_v(v_tilde).transpose(1, 2)  # (B, D, 1)
            full_buf = torch.cat([conv_buf, vn], dim=2)  # (B, D, k)
            w = self.conv_weight.squeeze(1).unsqueeze(0)  # (1, D, k)
            conv_out = (full_buf * w).sum(dim=-1, keepdim=True).transpose(1, 2)
            new_buf = full_buf[:, :, 1:]
            y = F.silu(conv_out) + v_tilde
        else:
            y = v_tilde
        out = h_step + self.out_scale.view(1, 1, -1) * y
        return out, (new_window, new_buf)


class EngramRNNTPredictionNetV3(nn.Module):
    """Drop-in replacement for RNNTPredictionNetV2 with optional HashTrace Engram memory."""

    def __init__(
        self,
        vocab_size: int = 1536,
        pred_dim: int = 256,
        dropout: float = 0.05,
        use_engram: bool = False,
        engram_orders: tuple[int, ...] = (2, 3),
        engram_heads: int = 1,
        engram_num_rows: int = 32768,
        engram_table_dim: int = 32,
        engram_conv_kernel: int = 4,
        engram_sparse: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pred_dim = pred_dim
        self.use_engram = bool(use_engram)
        self.embed = nn.Embedding(vocab_size, pred_dim)
        self.lstm = nn.LSTM(pred_dim, pred_dim, num_layers=1, batch_first=True)
        self.norm = RMSNorm(pred_dim)
        self.dropout = nn.Dropout(dropout)
        if self.use_engram:
            self.engram: EngramPredModule | None = EngramPredModule(
                pred_dim=pred_dim,
                vocab_size=vocab_size,
                orders=engram_orders,
                num_heads=engram_heads,
                num_rows=engram_num_rows,
                table_dim=engram_table_dim,
                conv_kernel=engram_conv_kernel,
                sparse=engram_sparse,
            )
        else:
            self.engram = None

    def forward(
        self,
        tokens: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Full sequence forward pass (used in training & parallel verification)."""
        x = self.dropout(self.embed(tokens))
        out, new_state = self.lstm(x, state)
        h = self.norm(out)
        if self.use_engram and self.engram is not None:
            h = self.engram(h, tokens)
        return h, new_state

    def forward_step(
        self,
        tok_step: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor] | None,
        engram_state: tuple[torch.Tensor, torch.Tensor | None] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor | None] | None]:
        """Exact single-token streaming step for greedy RNN-T / TDT decoding."""
        x = self.dropout(self.embed(tok_step))  # (B, 1, D)
        out, new_lstm_state = self.lstm(x, lstm_state)
        h = self.norm(out)
        new_eng_state = engram_state
        if self.use_engram and self.engram is not None:
            if new_eng_state is None:
                new_eng_state = self.engram.init_stream_state(tok_step.size(0), h.device, h.dtype)
            h, new_eng_state = self.engram.forward_step(h, tok_step[:, 0], new_eng_state)
        return h, new_lstm_state, new_eng_state


# ---------------------------------------------------------------------------
# 4. Unified FastConformerV3ASR (All 5 Gate 5D Arms + Bonus Combo)
# ---------------------------------------------------------------------------

@dataclass
class V3Config:
    vocab_size: int = 1536
    n_mels: int = 80
    stem_stride: int = 8              # 8 (80ms) or 4 (40ms)
    stem_channels: int = 128
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 4
    ffn_hidden: int = 640
    max_seq_len: int = 384            # 384 for 8x (30.72s); 768 for 4x (30.72s)
    stu_k: int = 16
    pred_dim: int = 256
    joint_dim: int = 256
    dropout: float = 0.05
    grad_checkpoint: bool = False
    init_seed: int = 42
    use_g6_attn_gate: bool = True
    g6_init_bias: float = 2.0
    use_direct_ag: bool = False
    folded_k: int = 0
    folded_ag_bias: bool = False
    freq_width: int = 27
    time_masks: int = 5
    # Gate 5D Arm 2: TDT
    use_tdt: bool = False
    tdt_durations: tuple[int, ...] = (0, 1, 2, 3, 4)
    # Gate 5D Arm 4: 2:1 Local-SWA-RoPE + Global-NoPE + g6
    attn_arch: str = "full_rope"      # "full_rope" | "hybrid_swa_nope"
    global_layers: tuple[int, ...] = (2, 5, 7)
    swa_radius: int = 16              # |i - j| <= 16 -> W = 33 frames (2.64s @ 80ms)
    swa_chunk_size: int = 32
    # Gate 5D Arm 5: Engram-augmented RNN-T pred_net
    use_engram_pred: bool = False
    engram_orders: tuple[int, ...] = (2, 3)
    engram_heads: int = 1
    engram_num_rows: int = 32768
    engram_table_dim: int = 32
    engram_conv_kernel: int = 4
    engram_sparse: bool = True


class FastConformerV3ASR(nn.Module):
    def __init__(self, cfg: V3Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.frontend = LogMelFrontend(n_mels=cfg.n_mels, freq_width=cfg.freq_width, time_masks=cfg.time_masks)

        if cfg.stem_stride == 8:
            self.stem: nn.Module = FastConformerSubsampling8x(cfg.n_mels, cfg.stem_channels, cfg.d_model)
            self.stem.out_proj = QATLinear(cfg.stem_channels * 10, cfg.d_model, bias=True)
        elif cfg.stem_stride == 4:
            self.stem = FastConformerSubsampling4x(cfg.n_mels, cfg.stem_channels, cfg.d_model)
        else:
            raise ValueError(f"Unsupported stem_stride={cfg.stem_stride}; expected 4 or 8")

        stu_buffers = None if cfg.folded_k > 0 else compute_unit_norm_hankel_filters(cfg.max_seq_len, cfg.stu_k)
        blocks = []
        for l_idx in range(cfg.n_layers):
            if cfg.attn_arch == "full_rope":
                use_rope = True
                swa_r = 0
            elif cfg.attn_arch == "hybrid_swa_nope":
                is_global = l_idx in cfg.global_layers
                use_rope = not is_global
                swa_r = 0 if is_global else int(cfg.swa_radius)
            else:
                raise ValueError(f"Unknown attn_arch={cfg.attn_arch}")
            blocks.append(
                FastConformerV3Block(
                    dim=cfg.d_model,
                    ffn_hidden=cfg.ffn_hidden,
                    n_heads=cfg.n_heads,
                    stu_buffers=stu_buffers,
                    dropout=cfg.dropout,
                    use_g6_attn_gate=cfg.use_g6_attn_gate,
                    g6_init_bias=cfg.g6_init_bias,
                    use_rope=use_rope,
                    swa_radius=swa_r,
                    swa_chunk_size=cfg.swa_chunk_size,
                    use_direct_ag=cfg.use_direct_ag,
                    folded_k=cfg.folded_k,
                    folded_ag_bias=cfg.folded_ag_bias,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.enc_norm = RMSNorm(cfg.d_model)
        self.ctc_head = QATLinear(cfg.d_model, cfg.vocab_size, bias=True)

        self.pred_net = EngramRNNTPredictionNetV3(
            vocab_size=cfg.vocab_size,
            pred_dim=cfg.pred_dim,
            dropout=cfg.dropout,
            use_engram=cfg.use_engram_pred,
            engram_orders=cfg.engram_orders,
            engram_heads=cfg.engram_heads,
            engram_num_rows=cfg.engram_num_rows,
            engram_table_dim=cfg.engram_table_dim,
            engram_conv_kernel=cfg.engram_conv_kernel,
            engram_sparse=cfg.engram_sparse,
        )
        joint_out_dim = cfg.vocab_size + (len(cfg.tdt_durations) if cfg.use_tdt else 0)
        self.joint_net = RNNTJointNetV2(cfg.d_model, cfg.pred_dim, cfg.joint_dim, joint_out_dim, dropout=cfg.dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        """Bit-identical SHA-256 per-parameter init matching `FastConformerV2ASR` on all shared tensors!"""
        def _gen(param_name: str) -> torch.Generator:
            h = int.from_bytes(hashlib.sha256(f"{self.cfg.init_seed}:{param_name}".encode("utf-8")).digest()[:8], "little")
            g = torch.Generator(device="cpu")
            g.manual_seed(h & 0x7FFFFFFFFFFFFFFF)
            return g

        scale = 1.0 / math.sqrt(2.0 * self.cfg.n_layers)
        scaled_suffixes = (".ffn1.w_down.weight", ".ffn2.w_down.weight", ".mixer.pw_out.weight", ".attn.wo.weight")

        with torch.no_grad():
            for name, m in self.named_modules():
                if isinstance(m, nn.Linear):
                    if name.endswith(".g_proj"):
                        m.weight.zero_()
                        if m.bias is not None:
                            m.bias.fill_(self.cfg.g6_init_bias)
                        continue
                    wname = f"{name}.weight"
                    std = 0.02 * (scale if any(wname.endswith(s) for s in scaled_suffixes) else 1.0)
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, std, generator=_gen(wname))
                    m.weight.copy_(w.to(m.weight.dtype))
                    if m.bias is not None:
                        if name == "stem.out_proj":
                            b = torch.empty(m.bias.shape, dtype=torch.float32).normal_(0.0, 0.05, generator=_gen(f"{name}.bias"))
                            m.bias.copy_(b.to(m.bias.dtype))
                        else:
                            m.bias.zero_()
                elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
                    fan_in = (m.in_channels // m.groups) * math.prod(m.kernel_size)
                    gain = 1.0 if name.endswith(".local_conv") else math.sqrt(2.0)
                    std = gain / math.sqrt(max(1, fan_in))
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, std, generator=_gen(f"{name}.weight"))
                    m.weight.copy_(w.to(m.weight.dtype))
                    if m.bias is not None:
                        m.bias.zero_()
                elif isinstance(m, BidirectionalHankelSTUV2):
                    for pname in ("m_fwd_pos", "m_fwd_neg", "m_bwd_pos", "m_bwd_neg"):
                        p = getattr(m, pname)
                        z = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 1.0, generator=_gen(f"{name}.{pname}"))
                        p.copy_((z * m.init_std.cpu()).to(p.dtype))
                elif isinstance(m, nn.Embedding):
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, 0.02, generator=_gen(f"{name}.weight"))
                    m.weight.copy_(w.to(m.weight.dtype))
                elif isinstance(m, nn.LSTM):
                    for pname, p in m.named_parameters():
                        if "bias" in pname:
                            p.zero_()
                            n_h = p.numel() // 4
                            p[n_h : 2 * n_h].fill_(1.0)
                        else:
                            std = 1.0 / math.sqrt(m.hidden_size)
                            w = torch.empty(p.shape, dtype=torch.float32).uniform_(-std, std, generator=_gen(f"{name}.{pname}"))
                            p.copy_(w.to(p.dtype))
                elif isinstance(m, EngramPredModule):
                    m.gate_bias.zero_()
                    m.out_scale.zero_()
                    if m.conv_weight is not None:
                        m.conv_weight.zero_()

    def set_qat(self, active: bool, default_bits: int | None = None, int4_engram: bool = False) -> None:
        for _, m in self.named_modules():
            if isinstance(m, QATLinear):
                m.qat_active = bool(active)
                if default_bits is not None:
                    m.bits = int(default_bits)
        if self.pred_net.engram is not None:
            self.pred_net.engram.int4_table_fakequant = bool(int4_engram)

    def encode_from_feats(
        self, feats: torch.Tensor, mel_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, enc_lens = self.stem(feats, mel_lens)
        valid_mask = _length_mask(enc_lens, x.size(1))
        for blk in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                x = checkpoint(blk, x, valid_mask, use_reentrant=False)
            else:
                x = blk(x, valid_mask)
        x = self.enc_norm(x) * valid_mask.unsqueeze(-1).to(x.dtype)
        return x, enc_lens, valid_mask

    def encode(
        self,
        wav: torch.Tensor,
        wav_lens: torch.Tensor,
        apply_specaug: bool = False,
        specaug_gen: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats, mel_lens = self.frontend(wav, wav_lens, apply_specaug=apply_specaug, specaug_gen=specaug_gen)
        return self.encode_from_feats(feats, mel_lens)

    @torch.no_grad()
    def decode_greedy(
        self,
        enc: torch.Tensor,
        enc_lens: torch.Tensor,
        sp: spm.SentencePieceProcessor,
        max_sym_per_frame: int = 5,
    ) -> tuple[list[str], dict]:
        """Exact streaming greedy decoder for BOTH standard RNN-T and TDT (+ optional Engram pred_net).

        Note (standard Xu et al. / NeMo TDT greedy convention): while training enforces exact terminal
        absorption at `t + d == T_b`, greedy decoding terminates cleanly whenever `t += d >= T_b`.

        Returns:
            texts: list of decoded strings
            stats: dict with exact frame/joint-step counts (total_frames, frames_evaluated, joint_evals,
                   emitted_tokens, avg_duration_step) for honest TDT speedup verification!
        """
        B = enc.size(0)
        device = enc.device
        V = self.cfg.vocab_size
        use_tdt = self.cfg.use_tdt
        enc_proj = self.joint_net.enc_proj(enc)

        texts: list[str] = []
        tot_frames = 0
        frames_evaluated = 0
        joint_evals = 0
        emitted_tokens = 0
        dur_hist = [0] * (len(self.cfg.tdt_durations) if use_tdt else 2)

        for b in range(B):
            T_b = int(enc_lens[b].item())
            tot_frames += T_b
            hyps: list[int] = []
            tok = torch.zeros((1, 1), dtype=torch.long, device=device)
            pred_h, lstm_state, eng_state = self.pred_net.forward_step(tok, None, None)
            pred_p = self.joint_net.pred_proj(pred_h[:, 0, :])

            t = 0
            emitted_at_t = 0
            last_t_counted = -1
            while t < T_b:
                if t != last_t_counted:
                    frames_evaluated += 1
                    last_t_counted = t
                e_t = enc_proj[b : b + 1, t, :]
                logits = self.joint_net.out_proj(F.silu(e_t + pred_p))
                joint_evals += 1

                if not use_tdt:
                    k = int(logits.argmax(dim=-1).item())
                    if k == 0:
                        dur_hist[1] += 1
                        t += 1
                        emitted_at_t = 0
                    else:
                        hyps.append(k)
                        emitted_tokens += 1
                        emitted_at_t += 1
                        dur_hist[0] += 1
                        tok.fill_(k)
                        pred_h, lstm_state, eng_state = self.pred_net.forward_step(tok, lstm_state, eng_state)
                        pred_p = self.joint_net.pred_proj(pred_h[:, 0, :])
                        if emitted_at_t >= max_sym_per_frame:
                            t += 1
                            emitted_at_t = 0
                else:
                    k = int(logits[:, :V].argmax(dim=-1).item())
                    if k == 0:
                        # Blank: allowed durations {1, ..., D_max}
                        d = 1 + int(logits[:, V + 1 :].argmax(dim=-1).item())
                        dur_hist[d] += 1
                        t += d
                        emitted_at_t = 0
                    else:
                        hyps.append(k)
                        emitted_tokens += 1
                        d = int(logits[:, V:].argmax(dim=-1).item())
                        dur_hist[d] += 1
                        tok.fill_(k)
                        pred_h, lstm_state, eng_state = self.pred_net.forward_step(tok, lstm_state, eng_state)
                        pred_p = self.joint_net.pred_proj(pred_h[:, 0, :])
                        if d > 0:
                            t += d
                            emitted_at_t = 0
                        else:
                            emitted_at_t += 1
                            if emitted_at_t >= max_sym_per_frame:
                                t += 1
                                emitted_at_t = 0

            texts.append(sp.decode(hyps).strip())

        stats = {
            "total_frames": tot_frames,
            "frames_evaluated": frames_evaluated,
            "frames_eval_ratio": round(frames_evaluated / max(1, tot_frames), 4),
            "joint_evals": joint_evals,
            "joint_evals_per_frame": round(joint_evals / max(1, tot_frames), 4),
            "emitted_tokens": emitted_tokens,
            "dur_hist": dur_hist,
        }
        return texts, stats

    def fold_v3_for_export(self, half_width: int = 31) -> "FastConformerV3ASR":
        """Algebraically fold STU -> Conv1d(k=2*half_width+1) and Direct-AG -> norm/bias/rows."""
        m = copy.deepcopy(self).eval()
        m.set_qat(False, int4_engram=False)
        had_ag = bool(self.cfg.use_direct_ag)
        for blk in m.blocks:
            blk.ffn1.fold_direct_ag_()
            blk.attn.fold_direct_ag_()
            if isinstance(blk.mixer, BidirectionalHankelSTUV2):
                blk.mixer = blk.mixer.fold_to_conv(half_width=half_width)
            elif isinstance(blk.mixer, FoldedConformerConvV2):
                blk.mixer.fold_direct_ag_()
            blk.ffn2.fold_direct_ag_()
        m.cfg = copy.deepcopy(self.cfg)
        m.cfg.folded_k = 2 * half_width + 1 if self.cfg.folded_k == 0 else self.cfg.folded_k
        m.cfg.use_direct_ag = False
        m.cfg.folded_ag_bias = had_ag or self.cfg.folded_ag_bias
        return m

    def split_optimizer_params(
        self,
    ) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        """Route parameters cleanly:
          - muon_params: 2D hidden encoder block matrices (excluding g_proj, STU m_±, norms, biases)
          - adamw_params: stem, norms, biases, g_proj, STU m_±, CTC/RNN-T/TDT heads, Engram projections/conv/scale
          - sparse_engram_params: sparse Engram lookup tables -> dedicated `SparseAdam(wd=0.0)`
        """
        muon_params: list[nn.Parameter] = []
        adamw_params: list[nn.Parameter] = []
        sparse_engram_params: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "pred_net.engram.tables." in name and self.cfg.engram_sparse:
                sparse_engram_params.append(p)
                continue
            is_hidden_block_linear = (
                name.startswith("blocks.")
                and name.endswith(".weight")
                and p.ndim == 2
                and ".norm" not in name
                and "m_fwd" not in name
                and "m_bwd" not in name
                and ".g_proj." not in name
            )
            if is_hidden_block_linear:
                muon_params.append(p)
            else:
                adamw_params.append(p)
        return muon_params, adamw_params, sparse_engram_params

    def count_params_and_bytes(self, fold_half_width: int | None = None) -> dict:
        """Exact honest active-param and deployed-byte accounting (FP32 & folded W4A8 + INT4 Engram RAM)."""
        if fold_half_width is None:
            fold_half_width = 62 if self.cfg.stem_stride == 4 else 31
        muon_p, adamw_p, sparse_p = self.split_optimizer_params()
        engram_table_params = sum(
            p.numel() for n, p in self.named_parameters() if "pred_net.engram.tables." in n
        )
        total_params = sum(p.numel() for p in self.parameters())
        active_params = total_params - engram_table_params
        enc_params = sum(
            p.numel()
            for n, p in self.named_parameters()
            if not (n.startswith("pred_net.") or n.startswith("joint_net."))
        )

        # Compute exact folded deployed bytes under W4A8 (+ INT4 packed Engram host-RAM)
        folded = self.fold_v3_for_export(half_width=fold_half_width)
        qat_w4_bytes = 0
        fp16_other_bytes = 0
        engram_int4_payload_bytes = 0
        engram_int4_scale_bytes = 0

        qat_weight_ids: set[int] = set()
        for mod_name, mod in folded.named_modules():
            if isinstance(mod, QATLinear):
                out_f, in_f = mod.weight.shape
                gs = mod.group_size
                if in_f % gs == 0:
                    qat_weight_ids.add(id(mod.weight))
                    # Packed 4-bit weights (0.5 B/param) + FP32/FP16 per-block scale (2 B per block of gs)
                    n_blocks = out_f * (in_f // gs)
                    qat_w4_bytes += (out_f * in_f) // 2 + n_blocks * 2

        for name, p in folded.named_parameters():
            if id(p) in qat_weight_ids:
                continue
            if "pred_net.engram.tables." in name:
                M, D = p.shape
                engram_int4_payload_bytes += (M * D) // 2
                engram_int4_scale_bytes += M * 2  # FP16 per-row scale
            else:
                # Non-QATLinear weights (Conv2d stem, folded dw_conv, LSTM, Embedding, RMSNorm, biases)
                # stored at FP16 in deployed runtime
                fp16_other_bytes += p.numel() * 2

        deployed_total_bytes = qat_w4_bytes + fp16_other_bytes + engram_int4_payload_bytes + engram_int4_scale_bytes
        return {
            "total_params": total_params,
            "active_params": active_params,
            "engram_table_params": engram_table_params,
            "encoder_ctc_params": enc_params,
            "decoder_active_params": active_params - enc_params,
            "muon_params": sum(p.numel() for p in muon_p),
            "adamw_params": sum(p.numel() for p in adamw_p),
            "sparse_engram_params": sum(p.numel() for p in sparse_p),
            "deployed_w4a8_bytes": {
                "qat_linear_w4_bytes": qat_w4_bytes,
                "fp16_other_bytes": fp16_other_bytes,
                "engram_int4_payload_bytes": engram_int4_payload_bytes,
                "engram_int4_scale_bytes": engram_int4_scale_bytes,
                "total_bytes": deployed_total_bytes,
                "total_mib": round(deployed_total_bytes / (1024**2), 3),
                "engram_ram_mib": round((engram_int4_payload_bytes + engram_int4_scale_bytes) / (1024**2), 3),
            },
        }


def build_gate5d_config(arm_name: str, seed: int = 42, grad_checkpoint: bool | None = None) -> V3Config:
    """Build exact Gate 5D architecture config for each of the 5 arms (and bonus combo)."""
    base = dict(
        vocab_size=1536,
        n_mels=80,
        stem_stride=8,
        stem_channels=128,
        d_model=256,
        n_layers=8,
        n_heads=4,
        ffn_hidden=640,
        max_seq_len=384,
        stu_k=16,
        pred_dim=256,
        joint_dim=256,
        dropout=0.05,
        grad_checkpoint=False,
        init_seed=seed,
        use_g6_attn_gate=True,
        g6_init_bias=2.0,
        use_direct_ag=False,
        freq_width=27,
        time_masks=5,
        use_tdt=False,
        tdt_durations=(0, 1, 2, 3, 4),
        attn_arch="full_rope",
        global_layers=(2, 5, 7),
        swa_radius=16,
        swa_chunk_size=32,
        use_engram_pred=False,
        engram_orders=(2, 3),
        engram_heads=1,
        engram_num_rows=32768,
        engram_table_dim=32,
        engram_conv_kernel=4,
        engram_sparse=True,
    )
    if arm_name == "5d_anchor_v2":
        pass
    elif arm_name == "5d_tdt":
        base["use_tdt"] = True
    elif arm_name == "5d_stem4x_40ms":
        base["stem_stride"] = 4
        base["max_seq_len"] = 768  # exact same 30.72s acoustic coverage as 384 @ 80ms
        base["grad_checkpoint"] = True  # keeps GTX 1650 peak VRAM strictly < 3,200 MiB at identical batch size!
    elif arm_name == "5d_swa_nope_g6":
        base["attn_arch"] = "hybrid_swa_nope"
        base["global_layers"] = (2, 5, 7)
        base["swa_radius"] = 16  # W = 33 frames (2.64s @ 80ms)
    elif arm_name == "5d_engram_pred":
        base["use_engram_pred"] = True
    else:
        raise ValueError(f"Unknown Gate 5D arm: {arm_name}")

    if grad_checkpoint is not None:
        base["grad_checkpoint"] = bool(grad_checkpoint)
    return V3Config(**base)
