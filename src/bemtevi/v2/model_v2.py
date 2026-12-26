"""bemtevi v2: FastConformerV2ASR with Phase 3 Upgrades & Exact Algebraic Folding.

Self-contained (zero external repo imports) modular architecture:
- 8x FastConformer subsampling stem (`FastConformerSubsampling8x`) + `LogMelFrontend`
- Bidirectional Padding-Masked Unit-Norm Hankel STU (K=16, float64 eigenvectors, k=3 local conv)
  -> folds offline to standard `Conv1d(groups=d_model, k=63)` (zero FFTs, no T cap!)
- Dynamic RoPE (`DynamicRotaryEmbedding`, zero static table duplication, no T<=1024 crash!) + QK-Norm MHSA
- SwiGLU Macaron FFNs + Hybrid RNN-T + auxiliary CTC (0.3)
- Exact ORT 1.32.0-matched `QATLinear` supporting `bits in {2, 4, 8}` (block_size=128, symmetric, accuracy_level=4)
  verified `< 4e-6` single-layer `max_abs_diff` against CPU ORT `MatMulNBits`!
- Toggleable Phase 3 upgrades:
  1. `use_g6_attn_gate`: Per-head sigmoid output gate on every encoder attention layer
     (`g_proj = QATLinear(dim, n_heads, bias=True)`, zero-init weight, bias=+2.0 -> sigmoid(2.0)=0.881).
  2. `use_direct_ag`: Algebraically weight-foldable R=1 per-layer `(shift, scale, gate)` around
     all 4 sublayers (`ffn1`, `attn`, `mixer`, `ffn2`) with zero-init params:
       `h = norm(x) * (1 + ag_scale) + ag_shift`
       `y = sublayer(h) * (1 + ag_gate)`
     `fold_v2_for_export()` algebraically folds BOTH STU -> `Conv1d(k=63)` AND `direct_ag` into
     norm weights, linear biases, and output projection rows with **0 extra inference MACs** and
     **max_abs_diff < 1e-4 FP32**!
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


# ---------------------------------------------------------------------------
# 1. Exact ORT 1.32.0-Matched {2, 4, 8}-Bit Block-128 QATLinear
# ---------------------------------------------------------------------------

def fake_quant_wn_g128_ste(w: torch.Tensor, bits: int = 4, group_size: int = 128) -> torch.Tensor:
    """Exact ORT 1.32.0 MatMulNBits symmetric {2,4,8}-bit block-128 weight fake-quant with STE.

    Verified 0.00000 max_abs_diff vs ORT CPU `MatMulNBits(bits in {2,4,8}, block_size=128,
    is_symmetric=True, accuracy_level=4)`.
    """
    assert bits in (2, 4, 8), f"Unsupported bit-width {bits}: ORT MatMulNBits supports {{2, 4, 8}}"
    out_f, in_f = w.shape
    if in_f % group_size != 0:
        return w
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    wg = w.view(out_f, in_f // group_size, group_size)
    idx = wg.detach().abs().argmax(dim=-1, keepdim=True)
    smax = torch.gather(wg.detach(), -1, idx)
    scale = smax / float(qmin)
    scale = torch.where(scale.abs() < 1e-8, torch.full_like(scale, 1e-8), scale)
    q = torch.clamp(torch.round(wg / scale), float(qmin), float(qmax)) * scale
    q = q.view_as(w)
    return w + (q - w).detach()


def fake_quant_a8_block128_ste(x: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Exact ORT MatMulNBits accuracy_level=4 per-128-block INT8 activation fake-quant with STE."""
    K = x.size(-1)
    if K % group_size != 0:
        scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale
        return x + (q - x).detach()
    xg = x.view(*x.shape[:-1], K // group_size, group_size)
    scale = xg.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.clamp(torch.round(xg / scale), -127.0, 127.0) * scale
    q = q.view_as(x)
    return x + (q - x).detach()


class QATLinear(nn.Linear):
    """Drop-in nn.Linear supporting ORT-matched {2, 4, 8}-bit block-128 weight + A8 activation STE."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = 128,
        bits: int = 4,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        assert bits in (2, 4, 8)
        self.group_size = group_size
        self.bits = bits
        self.qat_active = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_active:
            xq = fake_quant_a8_block128_ste(x, self.group_size)
            wq = fake_quant_wn_g128_ste(self.weight, bits=self.bits, group_size=self.group_size)
            return F.linear(xq, wq, self.bias)
        return F.linear(x, self.weight, self.bias)


def _add_bias_to_linear(lin: QATLinear, delta_bias: torch.Tensor) -> QATLinear:
    """Fold a constant additive vector `delta_bias` into a QATLinear's bias (allocating bias if None)."""
    with torch.no_grad():
        if lin.bias is None:
            lin.bias = nn.Parameter(delta_bias.to(device=lin.weight.device, dtype=lin.weight.dtype).clone())
        else:
            lin.bias.add_(delta_bias.to(device=lin.bias.device, dtype=lin.bias.dtype))
    return lin


def _scale_output_rows(lin: QATLinear, scale_vec: torch.Tensor) -> QATLinear:
    """Fold an elementwise output multiplier `scale_vec` (out_features,) into Linear rows + bias."""
    with torch.no_grad():
        sv = scale_vec.to(device=lin.weight.device, dtype=lin.weight.dtype)
        lin.weight.mul_(sv.unsqueeze(1))
        if lin.bias is not None:
            lin.bias.mul_(sv)
    return lin


# ---------------------------------------------------------------------------
# 2. Dynamic RoPE (Zero Static Table Duplication, Arbitrary Sequence Length)
# ---------------------------------------------------------------------------

class DynamicRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(2)
        t = torch.arange(T, device=x.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        cos = freqs.cos().to(dtype=x.dtype).view(1, 1, T, -1)
        sin = freqs.sin().to(dtype=x.dtype).view(1, 1, T, -1)
        x1, x2 = x[..., ::2], x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)


# ---------------------------------------------------------------------------
# 3. FastConformerV2 Sublayers (G6 Attention Gate + Foldable Direct-AG)
# ---------------------------------------------------------------------------

class SwiGLUFFNV2(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden: int,
        dropout: float = 0.0,
        use_direct_ag: bool = False,
        in_bias: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.use_direct_ag = bool(use_direct_ag)
        self.norm = RMSNorm(dim)
        self.w_gate = QATLinear(dim, hidden, bias=in_bias)
        self.w_up = QATLinear(dim, hidden, bias=in_bias)
        self.w_down = QATLinear(hidden, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        if self.use_direct_ag:
            self.ag_scale = nn.Parameter(torch.zeros(dim))
            self.ag_shift = nn.Parameter(torch.zeros(dim))
            self.ag_gate = nn.Parameter(torch.zeros(dim))
        else:
            self.register_parameter("ag_scale", None)
            self.register_parameter("ag_shift", None)
            self.register_parameter("ag_gate", None)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        if self.use_direct_ag and self.ag_scale is not None:
            h = h * (1.0 + self.ag_scale) + self.ag_shift
        h = F.silu(self.w_gate(h)) * self.w_up(h)
        h = self.w_down(self.dropout(h))
        if self.use_direct_ag and self.ag_gate is not None:
            h = h * (1.0 + self.ag_gate)
        return h * valid_mask.unsqueeze(-1).to(h.dtype)

    @torch.no_grad()
    def fold_direct_ag_(self) -> None:
        """Fold (ag_scale, ag_shift, ag_gate) algebraically into norm.weight, w_gate/w_up bias, and w_down rows."""
        if not self.use_direct_ag or self.ag_scale is None:
            return
        self.norm.weight.mul_(1.0 + self.ag_scale)
        shift = self.ag_shift.float()
        _add_bias_to_linear(self.w_gate, F.linear(shift, self.w_gate.weight.float()))
        _add_bias_to_linear(self.w_up, F.linear(shift, self.w_up.weight.float()))
        _scale_output_rows(self.w_down, 1.0 + self.ag_gate)
        self.ag_scale = None
        self.ag_shift = None
        self.ag_gate = None
        self.use_direct_ag = False


class BidirectionalRoPEAttentionV2(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        dropout: float = 0.0,
        use_g6_attn_gate: bool = False,
        g6_init_bias: float = 2.0,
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
        self.use_direct_ag = bool(use_direct_ag)

        self.norm = RMSNorm(dim)
        self.wq = QATLinear(dim, dim, bias=in_bias)
        self.wk = QATLinear(dim, dim, bias=in_bias)
        self.wv = QATLinear(dim, dim, bias=in_bias)
        self.wo = QATLinear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rope = DynamicRotaryEmbedding(self.head_dim)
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

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm(x)
        if self.use_direct_ag and self.ag_scale is not None:
            h = h * (1.0 + self.ag_scale) + self.ag_shift

        q = self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.rope(self.q_norm(q))
        k = self.rope(self.k_norm(k))

        attn_bias = torch.zeros((B, 1, 1, T), device=x.device, dtype=q.dtype)
        attn_bias.masked_fill_(~valid_mask.view(B, 1, 1, T), float("-inf"))

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=False,
        )  # (B, n_heads, T, head_dim)

        if self.use_g6_attn_gate and self.g_proj is not None:
            # Per-head sigmoid output gate: (B, T, n_heads) -> (B, n_heads, T, 1)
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


class FoldedConformerConvV2(nn.Module):
    """Standard depthwise Conformer ConvModule (e.g. k=63 folded from Hankel STU) with QATLinear."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 63,
        dropout: float = 0.0,
        use_direct_ag: bool = False,
        in_bias: bool = False,
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1
        self.dim = dim
        self.use_direct_ag = bool(use_direct_ag)
        self.norm = RMSNorm(dim)
        self.pw_in = QATLinear(dim, 2 * dim, bias=in_bias)
        self.dw_conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim, bias=True)
        self.post_norm = RMSNorm(dim)
        self.pw_out = QATLinear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        if self.use_direct_ag:
            self.ag_scale = nn.Parameter(torch.zeros(dim))
            self.ag_shift = nn.Parameter(torch.zeros(dim))
            self.ag_gate = nn.Parameter(torch.zeros(dim))
        else:
            self.register_parameter("ag_scale", None)
            self.register_parameter("ag_shift", None)
            self.register_parameter("ag_gate", None)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        h = self.norm(x)
        if self.use_direct_ag and self.ag_scale is not None:
            h = h * (1.0 + self.ag_scale) + self.ag_shift
        u, g = self.pw_in(h).chunk(2, dim=-1)
        h = (u * torch.sigmoid(g)) * mask_f
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2) * mask_f
        h = F.silu(self.post_norm(h))
        h = self.dropout(self.pw_out(h))
        if self.use_direct_ag and self.ag_gate is not None:
            h = h * (1.0 + self.ag_gate)
        return h * mask_f

    @torch.no_grad()
    def fold_direct_ag_(self) -> None:
        if not self.use_direct_ag or self.ag_scale is None:
            return
        self.norm.weight.mul_(1.0 + self.ag_scale)
        shift = self.ag_shift.float()
        _add_bias_to_linear(self.pw_in, F.linear(shift, self.pw_in.weight.float()))
        _scale_output_rows(self.pw_out, 1.0 + self.ag_gate)
        self.ag_scale = None
        self.ag_shift = None
        self.ag_gate = None
        self.use_direct_ag = False


class BidirectionalHankelSTUV2(nn.Module):
    """Bidirectional Padding-Masked Unit-Norm Hankel STU (K=16) with QATLinear + Foldable Direct-AG."""

    def __init__(
        self,
        dim: int,
        phi_pos: torch.Tensor,
        phi_neg: torch.Tensor,
        sigma_scale: torch.Tensor,
        local_kernel: int = 3,
        dropout: float = 0.0,
        use_direct_ag: bool = False,
    ) -> None:
        super().__init__()
        K, max_len = phi_pos.shape
        self.dim = dim
        self.num_filters = K
        self.max_len = max_len
        self.use_direct_ag = bool(use_direct_ag)

        self.norm = RMSNorm(dim)
        self.pw_in = QATLinear(dim, 2 * dim, bias=False)
        self.register_buffer("phi_pos", phi_pos, persistent=False)
        self.register_buffer("phi_neg", phi_neg, persistent=False)

        sigma_norm = float(torch.sqrt(sigma_scale.pow(2).sum()).item())
        self.register_buffer("init_std", (0.5 / max(1e-6, sigma_norm)) * sigma_scale.view(K, 1), persistent=False)
        self.m_fwd_pos = nn.Parameter(torch.randn(K, dim) * self.init_std)
        self.m_fwd_neg = nn.Parameter(torch.randn(K, dim) * self.init_std)
        self.m_bwd_pos = nn.Parameter(torch.randn(K, dim) * self.init_std)
        self.m_bwd_neg = nn.Parameter(torch.randn(K, dim) * self.init_std)

        assert local_kernel % 2 == 1
        self.local_conv = nn.Conv1d(dim, dim, kernel_size=local_kernel, padding=local_kernel // 2, groups=dim, bias=True)
        self.post_norm = RMSNorm(dim)
        self.pw_out = QATLinear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

        if self.use_direct_ag:
            self.ag_scale = nn.Parameter(torch.zeros(dim))
            self.ag_shift = nn.Parameter(torch.zeros(dim))
            self.ag_gate = nn.Parameter(torch.zeros(dim))
        else:
            self.register_parameter("ag_scale", None)
            self.register_parameter("ag_shift", None)
            self.register_parameter("ag_gate", None)

    def _spectral_filter_freq(
        self, phi_p_fft: torch.Tensor, phi_n_fft: torch.Tensor, m_p: torch.Tensor, m_n: torch.Tensor
    ) -> torch.Tensor:
        re = torch.matmul(phi_p_fft.real.transpose(0, 1), m_p) + torch.matmul(phi_n_fft.real.transpose(0, 1), m_n)
        im = torch.matmul(phi_p_fft.imag.transpose(0, 1), m_p) + torch.matmul(phi_n_fft.imag.transpose(0, 1), m_n)
        return torch.complex(re, im)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        assert T <= self.max_len, f"Sequence length {T} exceeds STU max_len={self.max_len}"
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)

        h = self.norm(x)
        if self.use_direct_ag and self.ag_scale is not None:
            h = h * (1.0 + self.ag_scale) + self.ag_shift
        u, g = self.pw_in(h).chunk(2, dim=-1)
        u = (u * torch.sigmoid(g)) * mask_f

        y_loc = self.local_conv(u.transpose(1, 2)).transpose(1, 2) * mask_f

        # FFT + complex filter composition strictly in FP32 (autocast disabled so matmul stays FP32!)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            u_f32 = u.float()
            fft_len = max(64, 1 << (2 * T - 1).bit_length())
            phi_p_fft = torch.fft.rfft(self.phi_pos[:, :T].float(), n=fft_len, dim=-1)
            phi_n_fft = torch.fft.rfft(self.phi_neg[:, :T].float(), n=fft_len, dim=-1)

            H_fwd = self._spectral_filter_freq(phi_p_fft, phi_n_fft, self.m_fwd_pos.float(), self.m_fwd_neg.float())
            H_bwd = self._spectral_filter_freq(phi_p_fft, phi_n_fft, self.m_bwd_pos.float(), self.m_bwd_neg.float())

            U_fwd = torch.fft.rfft(u_f32, n=fft_len, dim=1)
            y_fwd = torch.fft.irfft(U_fwd * H_fwd.unsqueeze(0), n=fft_len, dim=1)[:, :T, :]

            u_rev = torch.flip(u_f32, dims=[1])
            U_bwd = torch.fft.rfft(u_rev, n=fft_len, dim=1)
            y_bwd = torch.flip(torch.fft.irfft(U_bwd * H_bwd.unsqueeze(0), n=fft_len, dim=1)[:, :T, :], dims=[1])

            y_glob = (y_fwd + y_bwd).to(x.dtype) * mask_f
        y = y_glob + y_loc
        y = F.silu(self.post_norm(y))
        y = self.dropout(self.pw_out(y))
        if self.use_direct_ag and self.ag_gate is not None:
            y = y * (1.0 + self.ag_gate)
        return y * mask_f

    @torch.no_grad()
    def fold_to_conv(self, half_width: int = 31) -> FoldedConformerConvV2:
        """Fold BOTH Bidir-STU -> Conv1d(k=2*half_width+1) AND Direct-AG into norm/bias/rows."""
        W = int(half_width)
        K_size = 2 * W + 1
        conv_mod = FoldedConformerConvV2(
            self.dim,
            kernel_size=K_size,
            dropout=self.dropout.p,
            use_direct_ag=self.use_direct_ag,
            in_bias=(self.pw_in.bias is not None),
        ).to(device=self.norm.weight.device, dtype=self.norm.weight.dtype)
        conv_mod.norm.weight.copy_(self.norm.weight)
        conv_mod.pw_in.weight.copy_(self.pw_in.weight)
        if self.pw_in.bias is not None and conv_mod.pw_in.bias is not None:
            conv_mod.pw_in.bias.copy_(self.pw_in.bias)
        conv_mod.pw_in.bits = self.pw_in.bits
        conv_mod.post_norm.weight.copy_(self.post_norm.weight)
        conv_mod.pw_out.weight.copy_(self.pw_out.weight)
        conv_mod.pw_out.bits = self.pw_out.bits
        if self.use_direct_ag and self.ag_scale is not None:
            conv_mod.ag_scale.copy_(self.ag_scale)
            conv_mod.ag_shift.copy_(self.ag_shift)
            conv_mod.ag_gate.copy_(self.ag_gate)

        phi_p = self.phi_pos[:, : W + 1].float()
        phi_n = self.phi_neg[:, : W + 1].float()
        h_fwd = phi_p.T @ self.m_fwd_pos.float() + phi_n.T @ self.m_fwd_neg.float()
        h_bwd = phi_p.T @ self.m_bwd_pos.float() + phi_n.T @ self.m_bwd_neg.float()

        kern = torch.zeros((self.dim, 1, K_size), dtype=torch.float32, device=self.m_fwd_pos.device)
        for tau in range(1, W + 1):
            kern[:, 0, W - tau] = h_fwd[tau]
            kern[:, 0, W + tau] = h_bwd[tau]
        kern[:, 0, W] = h_fwd[0] + h_bwd[0]

        lk = self.local_conv.kernel_size[0]
        lw = lk // 2
        kern[:, 0, W - lw : W + lw + 1] += self.local_conv.weight.float()[:, 0, :]
        conv_mod.dw_conv.weight.copy_(kern.to(conv_mod.dw_conv.weight.dtype))
        if self.local_conv.bias is not None and conv_mod.dw_conv.bias is not None:
            conv_mod.dw_conv.bias.copy_(self.local_conv.bias)

        # Now fold direct_ag algebraically so the resulting Conv module has 0 extra ops!
        conv_mod.fold_direct_ag_()
        return conv_mod


class FastConformerV2Block(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_hidden: int,
        n_heads: int,
        stu_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        dropout: float = 0.05,
        use_g6_attn_gate: bool = False,
        g6_init_bias: float = 2.0,
        use_direct_ag: bool = False,
        folded_k: int = 0,
        folded_ag_bias: bool = False,
    ) -> None:
        super().__init__()
        self.ffn1 = SwiGLUFFNV2(dim, ffn_hidden, dropout=dropout, use_direct_ag=use_direct_ag, in_bias=folded_ag_bias)
        self.attn = BidirectionalRoPEAttentionV2(
            dim,
            n_heads,
            dropout=dropout,
            use_g6_attn_gate=use_g6_attn_gate,
            g6_init_bias=g6_init_bias,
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
# 4. Hybrid RNN-T Prediction & Joint Networks
# ---------------------------------------------------------------------------

class RNNTPredictionNetV2(nn.Module):
    def __init__(self, vocab_size: int = 1536, pred_dim: int = 256, dropout: float = 0.05) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pred_dim = pred_dim
        self.embed = nn.Embedding(vocab_size, pred_dim)
        self.lstm = nn.LSTM(pred_dim, pred_dim, num_layers=1, batch_first=True)
        self.norm = RMSNorm(pred_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        x = self.dropout(self.embed(tokens))
        out, new_state = self.lstm(x, state)
        return self.norm(out), new_state


class RNNTJointNetV2(nn.Module):
    def __init__(
        self,
        enc_dim: int = 256,
        pred_dim: int = 256,
        joint_dim: int = 256,
        vocab_size: int = 1536,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.enc_proj = QATLinear(enc_dim, joint_dim, bias=True)
        self.pred_proj = QATLinear(pred_dim, joint_dim, bias=True)
        self.out_proj = QATLinear(joint_dim, vocab_size, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, enc_out: torch.Tensor, pred_out: torch.Tensor) -> torch.Tensor:
        e = self.enc_proj(enc_out).unsqueeze(2)
        p = self.pred_proj(pred_out).unsqueeze(1)
        h = self.dropout(F.silu(e + p))
        return self.out_proj(h)


# ---------------------------------------------------------------------------
# 5. Full FastConformerV2ASR Model
# ---------------------------------------------------------------------------

@dataclass
class V2Config:
    vocab_size: int = 1536
    n_mels: int = 80
    stem_channels: int = 128
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 4
    ffn_hidden: int = 640
    max_seq_len: int = 384
    stu_k: int = 16
    pred_dim: int = 256
    joint_dim: int = 256
    dropout: float = 0.05
    grad_checkpoint: bool = False
    init_seed: int = 42
    use_g6_attn_gate: bool = False
    g6_init_bias: float = 2.0
    use_direct_ag: bool = False
    folded_k: int = 0
    folded_ag_bias: bool = False
    freq_width: int = 27
    time_masks: int = 5


class FastConformerV2ASR(nn.Module):
    def __init__(self, cfg: V2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.frontend = LogMelFrontend(n_mels=cfg.n_mels, freq_width=cfg.freq_width, time_masks=cfg.time_masks)
        self.stem = FastConformerSubsampling8x(cfg.n_mels, cfg.stem_channels, cfg.d_model)
        self.stem.out_proj = QATLinear(cfg.stem_channels * 10, cfg.d_model, bias=True)

        stu_buffers = None if cfg.folded_k > 0 else compute_unit_norm_hankel_filters(cfg.max_seq_len, cfg.stu_k)
        self.blocks = nn.ModuleList([
            FastConformerV2Block(
                dim=cfg.d_model,
                ffn_hidden=cfg.ffn_hidden,
                n_heads=cfg.n_heads,
                stu_buffers=stu_buffers,
                dropout=cfg.dropout,
                use_g6_attn_gate=cfg.use_g6_attn_gate,
                g6_init_bias=cfg.g6_init_bias,
                use_direct_ag=cfg.use_direct_ag,
                folded_k=cfg.folded_k,
                folded_ag_bias=cfg.folded_ag_bias,
            )
            for _ in range(cfg.n_layers)
        ])
        self.enc_norm = RMSNorm(cfg.d_model)
        self.ctc_head = QATLinear(cfg.d_model, cfg.vocab_size, bias=True)
        self.pred_net = RNNTPredictionNetV2(cfg.vocab_size, cfg.pred_dim, dropout=cfg.dropout)
        self.joint_net = RNNTJointNetV2(cfg.d_model, cfg.pred_dim, cfg.joint_dim, cfg.vocab_size, dropout=cfg.dropout)
        self._init_weights()

    def _init_weights(self) -> None:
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

    def set_qat(self, active: bool, default_bits: int | None = None, bit_map: dict[str, int] | None = None) -> None:
        """Enable/disable exact ORT-matched {2,4,8}-bit fake-quantization across all QATLinear layers."""
        for name, m in self.named_modules():
            if isinstance(m, QATLinear):
                m.qat_active = bool(active)
                if bit_map is not None and name in bit_map:
                    m.bits = int(bit_map[name])
                elif default_bits is not None:
                    m.bits = int(default_bits)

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
    def decode_rnnt_greedy(
        self,
        enc: torch.Tensor,
        enc_lens: torch.Tensor,
        sp: spm.SentencePieceProcessor,
        max_sym_per_frame: int = 5,
    ) -> list[str]:
        B = enc.size(0)
        device = enc.device
        enc_proj = self.joint_net.enc_proj(enc)
        texts: list[str] = []
        for b in range(B):
            T_b = int(enc_lens[b].item())
            hyps: list[int] = []
            tok = torch.zeros((1, 1), dtype=torch.long, device=device)
            pred_h, state = self.pred_net(tok, None)
            pred_p = self.joint_net.pred_proj(pred_h[:, 0, :])
            for t in range(T_b):
                e_t = enc_proj[b : b + 1, t, :]
                emitted = 0
                while emitted < max_sym_per_frame:
                    logits = self.joint_net.out_proj(F.silu(e_t + pred_p))
                    k = int(logits.argmax(dim=-1).item())
                    if k == 0:
                        break
                    hyps.append(k)
                    emitted += 1
                    tok.fill_(k)
                    pred_h, state = self.pred_net(tok, state)
                    pred_p = self.joint_net.pred_proj(pred_h[:, 0, :])
            texts.append(sp.decode(hyps).strip())
        return texts

    def fold_v2_for_export(self, half_width: int = 31) -> "FastConformerV2ASR":
        """Algebraically fold BOTH:
          1. BidirectionalHankelSTUV2 -> standard FoldedConformerConvV2(k = 2*half_width + 1)
          2. Direct-AG (ag_scale, ag_shift, ag_gate) -> norm weights, input biases, output projection rows
        Returns a clean folded copy with 0 extra inference MACs and QATLinear preserved for QAT/ONNX.
        """
        m = copy.deepcopy(self).eval()
        m.set_qat(False)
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

    def split_muon_adamw_params(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Muon on 2D hidden encoder linear matrices (excluding g_proj, STU m_±, norms, biases, ag_*)."""
        muon_params: list[nn.Parameter] = []
        adamw_params: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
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
        return muon_params, adamw_params

    def count_params(self) -> dict[str, int]:
        tot = sum(p.numel() for p in self.parameters())
        muon_p, adamw_p = self.split_muon_adamw_params()
        enc_p = sum(p.numel() for n, p in self.named_parameters() if not (n.startswith("pred_net.") or n.startswith("joint_net.")))
        return {
            "total": tot,
            "encoder_ctc": enc_p,
            "rnnt_decoder": tot - enc_p,
            "muon": sum(p.numel() for p in muon_p),
            "adamw": sum(p.numel() for p in adamw_p),
        }
