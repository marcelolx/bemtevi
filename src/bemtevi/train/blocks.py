"""Phase 1.6A / 1.6B / 2 FastConformer-CTC models with factorized token mixers.

Supports strictly factorized architectures sharing the exact same 8x subsampling stem,
macaron SwiGLU FFNs, RoPE + QK-Norm MHSA, padding masks, and CTC head:
  - C0: Conformer (MHSA every layer + masked depthwise conv k=31)
  - C1: Conformer with dwconv -> bidirectional padding-masked unit-norm Hankel STU
        (K=16, float64 eigenvectors, sigma^(1/4) init on m_Â±, k=3 local dwconv) + MHSA every layer
  - C2: C1 with MHSA only in every 3rd layer (SSASSA-style)

Also provides an optional projector head for Phase 1.6B SIGReg + SADL auxiliary loss.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ---------------------------------------------------------------------------
# Frontend: Pure-PyTorch Padding-Invariant 80-bin Log-Mel + SpecAugment
# ---------------------------------------------------------------------------

def _mel_filterbank_slaney(sr: int = 16000, n_fft: int = 400, n_mels: int = 80, f_min: float = 0.0, f_max: float = 8000.0) -> torch.Tensor:
    """Slaney-scale triangular Mel filterbank, shape (n_fft // 2 + 1, n_mels)."""
    def hz_to_mel(f: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep, f / f_sp)

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), m * f_sp)

    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    m_min = float(hz_to_mel(np.array([f_min]))[0])
    m_max = float(hz_to_mel(np.array([f_max]))[0])
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]

    slopes = f_pts[None, :] - all_freqs[:, None]  # (n_freqs, n_mels + 2)
    down = -slopes[:, :-2] / np.maximum(f_diff[:-1][None, :], 1e-12)
    up = slopes[:, 2:] / np.maximum(f_diff[1:][None, :], 1e-12)
    fb = np.maximum(0.0, np.minimum(down, up))

    # Slaney area normalization
    enorm = 2.0 / np.maximum(f_pts[2 : n_mels + 2] - f_pts[:n_mels], 1e-12)
    fb *= enorm[None, :]
    return torch.from_numpy(fb.astype(np.float32))


class LogMelFrontend(nn.Module):
    def __init__(
        self,
        sr: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        win_length: int = 400,
        n_mels: int = 80,
        freq_masks: int = 2,
        freq_width: int = 15,
        time_masks: int = 2,
        time_width_ratio: float = 0.05,
        time_width_max: int = 40,
    ) -> None:
        super().__init__()
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.freq_masks = freq_masks
        self.freq_width = freq_width
        self.time_masks = time_masks
        self.time_width_ratio = time_width_ratio
        self.time_width_max = time_width_max

        self.register_buffer("window", torch.hann_window(win_length, periodic=True), persistent=False)
        self.register_buffer("mel_fb", _mel_filterbank_slaney(sr, n_fft, n_mels), persistent=False)

    def forward(
        self,
        wav: torch.Tensor,
        wav_lens: torch.Tensor,
        apply_specaug: bool = False,
        specaug_gen: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute padding-invariant normalized 80-bin log-Mel features.

        Args:
            wav: (B, N) float32 waveform, right-padded.
            wav_lens: (B,) int32/int64 valid sample counts.
        Returns:
            feats: (B, T_mel, n_mels) float32, strictly zeroed at t >= mel_lens.
            mel_lens: (B,) int64 valid mel frame counts.
        """
        B, N = wav.shape
        device = wav.device
        wav_lens = wav_lens.to(device=device, dtype=torch.long)

        # Strictly zero padded audio samples before STFT so boundary frames are padding-invariant
        s_idx = torch.arange(N, device=device).unsqueeze(0)
        wav = wav * (s_idx < wav_lens.unsqueeze(1)).to(wav.dtype)

        stft = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        power = stft.real.square() + stft.imag.square()  # (B, n_freqs, T_mel)
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb)  # (B, T_mel, n_mels)
        log_mel = torch.log(mel.clamp_min(1e-6))

        T_mel = log_mel.size(1)
        mel_lens = (wav_lens // self.hop_length + 1).clamp_max(T_mel)
        t_idx = torch.arange(T_mel, device=device).unsqueeze(0)
        valid = (t_idx < mel_lens.unsqueeze(1)).unsqueeze(-1)  # (B, T_mel, 1)
        valid_f = valid.to(log_mel.dtype)

        # Masked per-utterance mean & std across valid (time, freq) entries
        denom = (mel_lens.to(log_mel.dtype) * float(self.n_mels)).clamp_min(1.0).view(B, 1, 1)
        mean = (log_mel * valid_f).sum(dim=(1, 2), keepdim=True) / denom
        diff = (log_mel - mean) * valid_f
        var = diff.square().sum(dim=(1, 2), keepdim=True) / denom
        normed = diff / torch.sqrt(var + 1e-5)

        if apply_specaug and self.training:
            normed = self._spec_augment(normed, mel_lens, specaug_gen)
            normed = normed * valid_f

        return normed, mel_lens

    def _spec_augment(
        self,
        x: torch.Tensor,
        mel_lens: torch.Tensor,
        gen: torch.Generator | None = None,
    ) -> torch.Tensor:
        x = x.clone()
        B, T, F_bins = x.shape
        # Draw masks on CPU if a CPU generator is passed (for bit-exact reproducibility across models)
        gen_dev = gen.device if gen is not None else x.device
        for b in range(B):
            L = int(mel_lens[b].item())
            if L <= 4:
                continue
            for _ in range(self.freq_masks):
                w = int(torch.randint(0, self.freq_width + 1, (1,), generator=gen, device=gen_dev).item())
                if w > 0 and w < F_bins:
                    f0 = int(torch.randint(0, F_bins - w + 1, (1,), generator=gen, device=gen_dev).item())
                    x[b, :L, f0 : f0 + w] = 0.0
            max_tw = min(self.time_width_max, max(1, int(L * self.time_width_ratio)))
            for _ in range(self.time_masks):
                w = int(torch.randint(0, max_tw + 1, (1,), generator=gen, device=gen_dev).item())
                if w > 0 and w < L:
                    t0 = int(torch.randint(0, L - w + 1, (1,), generator=gen, device=gen_dev).item())
                    x[b, t0 : t0 + w, :] = 0.0
        return x


# ---------------------------------------------------------------------------
# Core Building Blocks (Padding-Invariant, Multiples of 128)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _length_mask(lens: torch.Tensor, max_len: int) -> torch.Tensor:
    return torch.arange(max_len, device=lens.device).unsqueeze(0) < lens.unsqueeze(1)


class FastConformerSubsampling8x(nn.Module):
    """3-stage stride-2 depthwise-separable 2D conv stem (8x time subsampling = 80ms)."""

    def __init__(self, n_mels: int = 80, stem_channels: int = 128, d_model: int = 256) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, stem_channels, kernel_size=3, stride=2, padding=1, bias=True)
        self.dw2 = nn.Conv2d(stem_channels, stem_channels, kernel_size=3, stride=2, padding=1, groups=stem_channels, bias=True)
        self.pw2 = nn.Conv2d(stem_channels, stem_channels, kernel_size=1, bias=True)
        self.dw3 = nn.Conv2d(stem_channels, stem_channels, kernel_size=3, stride=2, padding=1, groups=stem_channels, bias=True)
        self.pw3 = nn.Conv2d(stem_channels, stem_channels, kernel_size=1, bias=True)

        f_out = (((n_mels + 1) // 2 + 1) // 2 + 1) // 2  # 80 -> 40 -> 20 -> 10
        self.out_proj = nn.Linear(stem_channels * f_out, d_model, bias=True)
        self.out_norm = RMSNorm(d_model)

    def forward(self, feats: torch.Tensor, mel_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # feats: (B, T, F) -> (B, 1, T, F)
        x = feats.unsqueeze(1)
        lens = mel_lens

        # Stage 1
        x = F.silu(self.conv1(x))
        lens = (lens + 1) // 2
        x = x * _length_mask(lens, x.size(2)).view(-1, 1, x.size(2), 1).to(x.dtype)

        # Stage 2
        x = F.silu(self.pw2(self.dw2(x)))
        lens = (lens + 1) // 2
        x = x * _length_mask(lens, x.size(2)).view(-1, 1, x.size(2), 1).to(x.dtype)

        # Stage 3
        x = F.silu(self.pw3(self.dw3(x)))
        lens = (lens + 1) // 2
        mask = _length_mask(lens, x.size(2))
        x = x * mask.view(-1, 1, x.size(2), 1).to(x.dtype)

        B, C, T, F_out = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * F_out)
        x = self.out_norm(self.out_proj(x))
        x = x * mask.unsqueeze(-1).to(x.dtype)
        return x, lens


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 512, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, Dh)
        T = x.size(2)
        cos = self.cos_cached[:T].to(dtype=x.dtype).view(1, 1, T, -1)
        sin = self.sin_cached[:T].to(dtype=x.dtype).view(1, 1, T, -1)
        x1, x2 = x[..., ::2], x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.w_gate(h)) * self.w_up(h)
        h = self.w_down(self.dropout(h))
        return h * valid_mask.unsqueeze(-1).to(h.dtype)


class BidirectionalRoPEAttention(nn.Module):
    """Bidirectional MHSA with RoPE, QK-Norm, and strict key-padding masking."""

    def __init__(self, dim: int, n_heads: int, max_seq_len: int = 512, dropout: float = 0.0) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm = RMSNorm(dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)
        self.attn_dropout = dropout
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm(x)
        q = self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.rope(self.q_norm(q))
        k = self.rope(self.k_norm(k))

        # valid_mask: (B, T) bool -> (B, 1, 1, T) additive mask (0 for valid, -inf for pad)
        # Note: every utterance has >= 1 valid frame, so softmax over valid keys never NaNs even at padded queries.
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
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        y = self.out_dropout(self.wo(y))
        return y * valid_mask.unsqueeze(-1).to(y.dtype)


# ---------------------------------------------------------------------------
# Token Mixers: C0 (Conformer Depthwise Conv k=31) vs C1 (Bidirectional Hankel STU)
# ---------------------------------------------------------------------------

class ConformerConvModule(nn.Module):
    """Standard Conformer ConvModule (RMSNorm instead of BatchNorm; strict padding mask)."""

    def __init__(self, dim: int, kernel_size: int = 31, dropout: float = 0.0) -> None:
        super().__init__()
        assert kernel_size % 2 == 1
        self.norm = RMSNorm(dim)
        self.pw_in = nn.Linear(dim, 2 * dim, bias=False)
        self.dw_conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim, bias=True)
        self.post_norm = RMSNorm(dim)
        self.pw_out = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        h = self.norm(x)
        u, g = self.pw_in(h).chunk(2, dim=-1)
        h = (u * torch.sigmoid(g)) * mask_f
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2) * mask_f
        h = F.silu(self.post_norm(h))
        h = self.dropout(self.pw_out(h))
        return h * mask_f


def compute_unit_norm_hankel_filters(seq_len: int, num_filters: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-K unit-norm Hankel eigenvectors in float64 + alternating-sign partner.

    Z_{i,j} = 2 / ((i + j)^3 - (i + j)) for i, j in {1..L}.
    Returns:
        phi_pos: (K, L) float32 unit-L2-norm filters (sign-canonicalized: phi[:, 0] >= 0).
        phi_neg: (K, L) float32 unit-L2-norm alternating-sign filters (-1)^t * phi_pos.
        sigma_scale: (K,) float32 relative (lambda_k / lambda_0)^(1/4) for m_Â± initialization.
    """
    idx = np.arange(1, seq_len + 1, dtype=np.float64)
    s = idx[:, None] + idx[None, :]
    Z = 2.0 / (s**3 - s)
    evals, evecs = np.linalg.eigh(Z)
    top_eigs = evals[-num_filters:][::-1].copy()
    top_vecs = evecs[:, -num_filters:][:, ::-1].T.copy()  # (K, L), each row unit L2 norm

    # Verify float64 numerical conditioning
    assert np.all(top_eigs > 1e-13), f"Hankel eigenvalues near float64 floor: min={top_eigs.min():.3e}"

    signs = np.where(top_vecs[:, 0] >= 0.0, 1.0, -1.0)[:, None]
    phi_pos = top_vecs * signs
    # Normalize explicitly to unit L2 norm
    phi_pos = phi_pos / np.maximum(np.linalg.norm(phi_pos, axis=1, keepdims=True), 1e-12)
    alt = np.where((np.arange(seq_len) % 2) == 0, 1.0, -1.0)[None, :]
    phi_neg = phi_pos * alt
    sigma_scale = (top_eigs / top_eigs[0]) ** 0.25
    return (
        torch.from_numpy(phi_pos.astype(np.float32)),
        torch.from_numpy(phi_neg.astype(np.float32)),
        torch.from_numpy(sigma_scale.astype(np.float32)),
    )


class BidirectionalHankelSTUModule(nn.Module):
    """Bidirectional, padding-masked, unit-norm Hankel STU replacing Conformer's dwconv(k=31).

    Structurally identical wrapper to ConformerConvModule (RMSNorm -> pw_in -> GLU ->
    [Bidirectional STU(K=16) + local dwconv(k=3)] -> RMSNorm -> SiLU -> pw_out) so the
    C0 vs C1 comparison isolates ONLY the global LTI Hankel mixer vs local k=31 dwconv.

    Memory & speed optimization:
      Combines K=16 filter FFTs linearly with m_Â± BEFORE the per-batch multiply+irfft:
        H_fwd(f, d) = sum_k [ m_fwd_pos(k, d) * Phi_pos(k, f) + m_fwd_neg(k, d) * Phi_neg(k, f) ]
      Mathematically identical to K separate convolutions, with 16x lower activation VRAM!
    """

    def __init__(
        self,
        dim: int,
        phi_pos: torch.Tensor,
        phi_neg: torch.Tensor,
        sigma_scale: torch.Tensor,
        local_kernel: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        K, max_len = phi_pos.shape
        self.dim = dim
        self.num_filters = K
        self.max_len = max_len

        self.norm = RMSNorm(dim)
        self.pw_in = nn.Linear(dim, 2 * dim, bias=False)

        # Shared read-only unit-norm Hankel filter bank buffers
        self.register_buffer("phi_pos", phi_pos, persistent=False)
        self.register_buffer("phi_neg", phi_neg, persistent=False)

        # Independent forward and backward spectral weights (routed to AdamW, NEVER Muon!)
        # Variance-matched init: E[||h_fwd||_2^2 + ||h_bwd||_2^2] = 1.0 so the global STU path
        # starts with O(1) RMS comparable to local_conv (instead of ~5%), while preserving sigma^(1/4) profile.
        sigma_norm = float(torch.sqrt(sigma_scale.pow(2).sum()).item())
        self.register_buffer("init_std", (0.5 / max(1e-6, sigma_norm)) * sigma_scale.view(K, 1), persistent=False)
        self.m_fwd_pos = nn.Parameter(torch.randn(K, dim) * self.init_std)
        self.m_fwd_neg = nn.Parameter(torch.randn(K, dim) * self.init_std)
        self.m_bwd_pos = nn.Parameter(torch.randn(K, dim) * self.init_std)
        self.m_bwd_neg = nn.Parameter(torch.randn(K, dim) * self.init_std)

        # Short bidirectional local depthwise conv (k=3) for sharp phoneme boundaries
        assert local_kernel % 2 == 1
        self.local_conv = nn.Conv1d(dim, dim, kernel_size=local_kernel, padding=local_kernel // 2, groups=dim, bias=True)

        self.post_norm = RMSNorm(dim)
        self.pw_out = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        # Last eval diagnostic: rms(y_fwd + y_bwd) and rms(y_loc) on valid frames
        self.last_global_rms: float = 0.0
        self.last_local_rms: float = 0.0

    def _spectral_filter_freq(self, phi_p_fft: torch.Tensor, phi_n_fft: torch.Tensor, m_p: torch.Tensor, m_n: torch.Tensor) -> torch.Tensor:
        # phi_*_fft: (K, F) complex64; m_*: (K, D) float32 -> H: (F, D) complex64
        re = torch.matmul(phi_p_fft.real.transpose(0, 1), m_p) + torch.matmul(phi_n_fft.real.transpose(0, 1), m_n)
        im = torch.matmul(phi_p_fft.imag.transpose(0, 1), m_p) + torch.matmul(phi_n_fft.imag.transpose(0, 1), m_n)
        return torch.complex(re, im)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        assert T <= self.max_len, f"Sequence length {T} exceeds STU max_len={self.max_len}"
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)

        h = self.norm(x)
        u, g = self.pw_in(h).chunk(2, dim=-1)
        u = (u * torch.sigmoid(g)) * mask_f  # Strictly zero at padded frames BEFORE both FFTs & local conv!

        # 1. Local sharp conv (k=3)
        y_loc = self.local_conv(u.transpose(1, 2)).transpose(1, 2) * mask_f

        # 2. Global bidirectional Hankel FFT convolution (zero circular wraparound: fft_len >= 2*T)
        fft_len = max(64, 1 << (2 * T - 1).bit_length())
        phi_p_fft = torch.fft.rfft(self.phi_pos[:, :T], n=fft_len, dim=-1)  # (K, F)
        phi_n_fft = torch.fft.rfft(self.phi_neg[:, :T], n=fft_len, dim=-1)  # (K, F)

        H_fwd = self._spectral_filter_freq(phi_p_fft, phi_n_fft, self.m_fwd_pos, self.m_fwd_neg)  # (F, D)
        H_bwd = self._spectral_filter_freq(phi_p_fft, phi_n_fft, self.m_bwd_pos, self.m_bwd_neg)  # (F, D)

        # Forward causal branch
        U_fwd = torch.fft.rfft(u, n=fft_len, dim=1)  # (B, F, D)
        y_fwd = torch.fft.irfft(U_fwd * H_fwd.unsqueeze(0), n=fft_len, dim=1)[:, :T, :]

        # Backward anti-causal branch: flip(zero-masked u) -> causal conv with shift-invariant phi -> flip back
        u_rev = torch.flip(u, dims=[1])
        U_bwd = torch.fft.rfft(u_rev, n=fft_len, dim=1)
        y_bwd = torch.flip(torch.fft.irfft(U_bwd * H_bwd.unsqueeze(0), n=fft_len, dim=1)[:, :T, :], dims=[1])

        y_glob = (y_fwd + y_bwd) * mask_f
        if not self.training:
            n_val = valid_mask.sum().clamp_min(1).float() * float(D)
            self.last_global_rms = float(torch.sqrt(y_glob.detach().float().pow(2).sum() / n_val).item())
            self.last_local_rms = float(torch.sqrt(y_loc.detach().float().pow(2).sum() / n_val).item())
        y = y_glob + y_loc
        y = F.silu(self.post_norm(y))
        y = self.dropout(self.pw_out(y))
        return y * mask_f

    @torch.no_grad()
    def fold_to_conformer_conv(self, half_width: int = 31) -> ConformerConvModule:
        """Algebraically fold the bidirectional Hankel STU + local k=3 conv into a single
        standard depthwise ConformerConvModule(kernel_size = 2*half_width + 1).

        Eliminates all FFTs, phi buffers, and max_seq_len limits for edge deployment!
        """
        W = int(half_width)
        K_size = 2 * W + 1
        conv_mod = ConformerConvModule(self.dim, kernel_size=K_size, dropout=self.dropout.p)
        conv_mod.norm.weight.copy_(self.norm.weight)
        conv_mod.pw_in.weight.copy_(self.pw_in.weight)
        conv_mod.post_norm.weight.copy_(self.post_norm.weight)
        conv_mod.pw_out.weight.copy_(self.pw_out.weight)

        # Effective impulse responses: h[tau, d] for tau in 0..W
        phi_p = self.phi_pos[:, : W + 1].float()  # (K, W+1)
        phi_n = self.phi_neg[:, : W + 1].float()  # (K, W+1)
        h_fwd = phi_p.T @ self.m_fwd_pos.float() + phi_n.T @ self.m_fwd_neg.float()  # (W+1, D)
        h_bwd = phi_p.T @ self.m_bwd_pos.float() + phi_n.T @ self.m_bwd_neg.float()  # (W+1, D)

        # PyTorch Conv1d computes sum_{j=0}^{2W} weight[d, 0, j] * u[t + j - W]
        #   - j = W - tau (past u[t - tau]) gets h_fwd[tau]
        #   - j = W       (present u[t])    gets h_fwd[0] + h_bwd[0]
        #   - j = W + tau (future u[t+tau]) gets h_bwd[tau]
        kern = torch.zeros((self.dim, 1, K_size), dtype=torch.float32, device=self.m_fwd_pos.device)
        for tau in range(1, W + 1):
            kern[:, 0, W - tau] = h_fwd[tau]
            kern[:, 0, W + tau] = h_bwd[tau]
        kern[:, 0, W] = h_fwd[0] + h_bwd[0]

        # Merge local_conv (k=3, taps at W-1, W, W+1) + bias
        lk = self.local_conv.kernel_size[0]
        lw = lk // 2
        kern[:, 0, W - lw : W + lw + 1] += self.local_conv.weight.float()[:, 0, :]
        conv_mod.dw_conv.weight.copy_(kern.to(conv_mod.dw_conv.weight.dtype))
        if self.local_conv.bias is not None and conv_mod.dw_conv.bias is not None:
            conv_mod.dw_conv.bias.copy_(self.local_conv.bias)
        return conv_mod


# ---------------------------------------------------------------------------
# FastConformer Block & Full Encoder-CTC Model
# ---------------------------------------------------------------------------

class FastConformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_hidden: int,
        n_heads: int,
        mixer_type: str,
        use_attn: bool = True,
        max_seq_len: int = 384,
        conv_kernel: int = 31,
        stu_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ffn1 = SwiGLUFFN(dim, ffn_hidden, dropout=dropout)
        self.attn = BidirectionalRoPEAttention(dim, n_heads, max_seq_len=max_seq_len, dropout=dropout) if use_attn else None
        if mixer_type == "conv":
            self.mixer = ConformerConvModule(dim, kernel_size=conv_kernel, dropout=dropout)
        elif mixer_type == "stu":
            assert stu_buffers is not None
            phi_pos, phi_neg, sigma_scale = stu_buffers
            self.mixer = BidirectionalHankelSTUModule(dim, phi_pos, phi_neg, sigma_scale, local_kernel=3, dropout=dropout)
        else:
            raise ValueError(f"Unknown mixer_type: {mixer_type}")
        self.ffn2 = SwiGLUFFN(dim, ffn_hidden, dropout=dropout)
        self.final_norm = RMSNorm(dim)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        x = x + 0.5 * self.ffn1(x, valid_mask)
        if self.attn is not None:
            x = x + self.attn(x, valid_mask)
        x = x + self.mixer(x, valid_mask)
        x = x + 0.5 * self.ffn2(x, valid_mask)
        return self.final_norm(x) * mask_f


@dataclass
class FastConformerConfig:
    arch: str = "C0"           # "C0" (conv+attn), "C1" (stu+attn), "C2" (stu + attn every 3rd)
    vocab_size: int = 1024     # blank_id = 0
    n_mels: int = 80
    stem_channels: int = 128
    d_model: int = 256
    n_layers: int = 10
    n_heads: int = 4
    ffn_hidden: int = 640
    max_seq_len: int = 384     # 384 * 80ms = 30.72s
    conv_kernel: int = 31
    stu_k: int = 16
    dropout: float = 0.05
    grad_checkpoint: bool = False
    use_projector: bool = False  # Phase 1.6B SIGReg + SADL projector
    proj_dim: int = 256
    init_seed: int = 42          # Deterministic per-parameter name-seeded init for paired C0/C1 variance reduction


class FastConformerCTC(nn.Module):
    def __init__(self, cfg: FastConformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.frontend = LogMelFrontend(n_mels=cfg.n_mels)
        self.stem = FastConformerSubsampling8x(cfg.n_mels, cfg.stem_channels, cfg.d_model)

        stu_buffers = None
        if cfg.arch in ("C1", "C2"):
            stu_buffers = compute_unit_norm_hankel_filters(cfg.max_seq_len, cfg.stu_k)

        blocks = []
        for idx in range(cfg.n_layers):
            if cfg.arch == "C0":
                mixer_type, use_attn = "conv", True
            elif cfg.arch == "C1":
                mixer_type, use_attn = "stu", True
            elif cfg.arch == "C2":
                mixer_type = "stu"
                # SSASSA-style: attention on every 3rd layer (2, 5, 8)
                use_attn = ((idx + 1) % 3 == 0)
            else:
                raise ValueError(f"Unknown arch: {cfg.arch}")
            blocks.append(
                FastConformerBlock(
                    dim=cfg.d_model,
                    ffn_hidden=cfg.ffn_hidden,
                    n_heads=cfg.n_heads,
                    mixer_type=mixer_type,
                    use_attn=use_attn,
                    max_seq_len=cfg.max_seq_len,
                    conv_kernel=cfg.conv_kernel,
                    stu_buffers=stu_buffers,
                    dropout=cfg.dropout,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.enc_norm = RMSNorm(cfg.d_model)
        self.ctc_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=True)

        # Optional Phase 1.6B projector (NO BatchNorm! Uses RMSNorm/LayerNorm-free linear MLP)
        self.projector: nn.Module | None = None
        if cfg.use_projector:
            self.projector = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.proj_dim, bias=False),
                nn.SiLU(),
                nn.Linear(cfg.proj_dim, cfg.proj_dim, bias=False),
            )

        self._init_weights()

    def _init_weights(self) -> None:
        import hashlib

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
                    # fan_in so depthwise convs (groups=C) preserve O(1) variance
                    fan_in = (m.in_channels // m.groups) * math.prod(m.kernel_size)
                    # local_conv in STU shares budget with global STU path -> unit variance (1/sqrt(fan_in))
                    gain = 1.0 if name.endswith(".local_conv") else math.sqrt(2.0)
                    std = gain / math.sqrt(max(1, fan_in))
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, std, generator=_gen(f"{name}.weight"))
                    m.weight.copy_(w.to(m.weight.dtype))
                    if m.bias is not None:
                        m.bias.zero_()
                elif isinstance(m, BidirectionalHankelSTUModule):
                    for pname in ("m_fwd_pos", "m_fwd_neg", "m_bwd_pos", "m_bwd_neg"):
                        p = getattr(m, pname)
                        z = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 1.0, generator=_gen(f"{name}.{pname}"))
                        p.copy_((z * m.init_std.cpu()).to(p.dtype))

    def encode_from_feats(
        self,
        feats: torch.Tensor,
        mel_lens: torch.Tensor,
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

    def forward_paired(
        self,
        wav_clean: torch.Tensor,
        wav_noisy: torch.Tensor,
        wav_lens: torch.Tensor,
        specaug_gen: torch.Generator | None = None,
        return_enc: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Run clean (unmasked) and noisy (SpecAugmented) views in ONE fused 2B forward pass.
        Because all layers use RMSNorm (zero batch cross-talk), outputs match separate passes bit-for-bit
        while cutting GPU kernel launch overhead in half.
        """
        fc, ml_c = self.frontend(wav_clean, wav_lens, apply_specaug=False)
        fn, ml_n = self.frontend(wav_noisy, wav_lens, apply_specaug=True, specaug_gen=specaug_gen)
        assert ml_c.equal(ml_n), "Clean vs noisy mel frame length mismatch!"
        feats_2b = torch.cat([fc, fn], dim=0)
        ml_2b = torch.cat([ml_c, ml_n], dim=0)

        enc_2b, enc_lens_2b, mask_2b = self.encode_from_feats(feats_2b, ml_2b)
        logits_2b = self.ctc_head(enc_2b)

        B = wav_clean.size(0)
        out_c = {"logits": logits_2b[:B], "enc_lens": enc_lens_2b[:B], "valid_mask": mask_2b[:B]}
        out_n = {"logits": logits_2b[B:], "enc_lens": enc_lens_2b[B:], "valid_mask": mask_2b[B:]}
        if return_enc:
            out_c["enc"] = enc_2b[:B]
            out_n["enc"] = enc_2b[B:]
            if self.projector is not None:
                proj_2b = self.projector(enc_2b) * mask_2b.unsqueeze(-1).to(enc_2b.dtype)
                out_c["proj"] = proj_2b[:B]
                out_n["proj"] = proj_2b[B:]
        return out_c, out_n

    def forward(
        self,
        wav: torch.Tensor,
        wav_lens: torch.Tensor,
        apply_specaug: bool = False,
        specaug_gen: torch.Generator | None = None,
        return_enc: bool = False,
    ) -> dict[str, torch.Tensor]:
        enc, enc_lens, valid_mask = self.encode(wav, wav_lens, apply_specaug=apply_specaug, specaug_gen=specaug_gen)
        logits = self.ctc_head(enc)  # (B, T, V)
        out = {
            "logits": logits,
            "enc_lens": enc_lens,
            "valid_mask": valid_mask,
        }
        if return_enc:
            out["enc"] = enc
            if self.projector is not None:
                out["proj"] = self.projector(enc) * valid_mask.unsqueeze(-1).to(enc.dtype)
        return out

    def split_muon_adamw_params(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Route hidden 2D Linear weights inside encoder blocks to Muon; route stem,
        CTC head, norms, biases, 1D/2D convs, and STU m_Â± filter weights to AdamW.
        """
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
            )
            if is_hidden_block_linear:
                muon_params.append(p)
            else:
                adamw_params.append(p)
        return muon_params, adamw_params

    def count_params(self) -> dict[str, int]:
        tot = sum(p.numel() for p in self.parameters())
        muon_p, adamw_p = self.split_muon_adamw_params()
        return {
            "total": tot,
            "muon": sum(p.numel() for p in muon_p),
            "adamw": sum(p.numel() for p in adamw_p),
        }

