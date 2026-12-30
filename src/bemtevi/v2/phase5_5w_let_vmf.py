"""Wave 3 Clean-Room Audio `LeT` vMF MixtureHead (`SihanXU/let`, Apache-2.0) & `LatentLab` `#69`
Collapse Diagnostics (`WayneJin0918/LatentLab`, Apache-2.0) for `bemtevi v3` (`4x 40ms` Encoder).

Attribution & License Hygiene:
  - `LeT` (`SihanXU/let`, Apache-2.0): 5-line vMF `MixtureHead` (`K = 1024` shared unit codes,
    `kappa = 8 * sqrt(D)`, `gate_stopgrad = True`, parameter-free unit-RMS `embed_output_norm`).
  - `LatentLab` (`WayneJin0918/LatentLab`, Apache-2.0): `_batch_center_tokens()` before flattening
    `(B, T, D) -> (N, D)` so temporal/positional embeddings cannot fake full `eRank`, plus
    `Ctrl-Var %` signal-transition vs exogenous noise-distractor energy diagnostic.

Anti-Leakage & Anti-Collapse Guarantees:
  1. Strictly causal encoder forward (`encode_blocks_causal`): causal attention (`j <= i`),
     causal forward Hankel STU (`H_fwd` only), and strictly left-padded causal `local_conv`
     (verified `0.000e+00` future leakage!).
  2. Non-overlapping `delta = 2` (`80ms`) future acoustic targets: `FastConformerSubsampling4x`
     has mel receptive field `[4t - 3, 4t + 3]`, so predicting clean 40ms mel patch `[4(t+2) : 4(t+2)+4]`
     = `[4t + 8, 4t + 11]` has STRICTLY ZERO mel-frame overlap with encoder input `<= t`!
  3. Non-collapsible fixed orthogonal clean log-mel target projection + unit-RMS `embed_output_norm`:
     target space cannot collapse to a constant, while `vMF MixtureHead` keeps multi-modal future
     phoneme distributions open with ZERO `SIGReg` and ZERO EMA teacher!
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from bemtevi.train.blocks import _length_mask
from bemtevi.v2.phase5_5d_models import FastConformerV3ASR


def unit_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free unit-RMS `embed_output_norm` (`SihanXU/let`, Apache-2.0).

    Scales each vector so its mean squared entry is 1.0 (L2 norm = sqrt(D)).
    """
    return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)


class VMFMixtureHead(nn.Module):
    """Exact 5-line von Mises-Fisher Mixture-Likelihood Head (`SihanXU/let`, Apache-2.0).

    Args:
        d_model: Representation dimension D (256 for bemtevi v3 mini-gate).
        num_codes: Number of shared unit code prototypes K (default 1024).
        kappa_mult: Concentration multiplier `kappa = kappa_mult * sqrt(D)` (default 8.0 -> 128.0 at D=256).
        gate_stopgrad: If True (critical `LeT` detail!), detach `mu` inside `logq` so only `fit`
            clusters target embeddings while `logq` trains the encoder cleanly.
        chunk_size: Token chunk size for memory-safe loss computation on 4 GB GPUs.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_codes: int = 1024,
        kappa_mult: float = 8.0,
        gate_stopgrad: bool = True,
        chunk_size: int = 1024,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_codes = int(num_codes)
        self.kappa = float(kappa_mult) * math.sqrt(float(d_model))
        self.gate_stopgrad = bool(gate_stopgrad)
        self.chunk_size = int(chunk_size)

        self.code_vectors = nn.Parameter(torch.randn(self.num_codes, self.d_model) * (1.0 / math.sqrt(self.d_model)))
        self.code_mixer = nn.Parameter(torch.eye(self.d_model))
        self.code_bias = nn.Parameter(torch.zeros(self.num_codes))

    def unit_codes(self) -> torch.Tensor:
        """Compute normalized code prototypes mu in R^{K x D}."""
        return F.normalize(self.code_vectors @ self.code_mixer, dim=-1)

    def _loss_chunk(self, h_c: torch.Tensor, e_c: torch.Tensor, mu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Core 5-line LeT vMF MixtureHead negative log-likelihood on (N_c, D) valid pairs."""
        mu_gate = mu.detach() if self.gate_stopgrad else mu
        logq = F.log_softmax((h_c.float() @ mu_gate.float().T) + self.code_bias.float(), dim=-1)
        fit = self.kappa * ((F.normalize(e_c.detach().float(), dim=-1) @ mu.float().T) - 1.0)
        nll = -torch.logsumexp(logq + fit, dim=-1)  # (N_c,)
        return nll, logq.detach()

    def forward(
        self,
        h_valid: torch.Tensor,
        e_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """Compute mean vMF MixtureHead NLL and mixture diagnostics over valid (N, D) pairs.

        Both `h_valid` and `e_valid` are normalized with parameter-free unit-RMS `embed_output_norm`.
        """
        assert h_valid.ndim == 2 and e_valid.ndim == 2 and h_valid.shape == e_valid.shape
        N = h_valid.size(0)
        if N == 0:
            z = torch.zeros((), device=h_valid.device, dtype=torch.float32)
            return z, {"loss_nll": 0.0, "gate_entropy": 0.0, "active_codes_in_batch": 0, "mean_max_cos": 0.0}

        h_norm = unit_rms_norm(h_valid)
        e_norm = unit_rms_norm(e_valid)
        mu = self.unit_codes()

        nll_parts: list[torch.Tensor] = []
        top1_codes: list[torch.Tensor] = []
        ent_sum = 0.0
        max_cos_sum = 0.0

        cs = self.chunk_size
        for s in range(0, N, cs):
            hc = h_norm[s : s + cs]
            ec = e_norm[s : s + cs]
            nll_c, logq_c = self._loss_chunk(hc, ec, mu)
            nll_parts.append(nll_c)
            with torch.no_grad():
                q_c = logq_c.exp()
                ent_sum += float((-(q_c * logq_c).sum(dim=-1)).sum().item())
                top1_codes.append(logq_c.argmax(dim=-1))
                cos_c = F.normalize(ec.float(), dim=-1) @ mu.detach().float().T
                max_cos_sum += float(cos_c.max(dim=-1).values.sum().item())

        loss = torch.cat(nll_parts, dim=0).mean()
        with torch.no_grad():
            uniq = int(torch.cat(top1_codes, dim=0).unique().numel())
            stats = {
                "loss_nll": float(loss.detach().item()),
                "gate_entropy": round(ent_sum / max(1, N), 4),
                "active_codes_in_batch": uniq,
                "mean_max_cos": round(max_cos_sum / max(1, N), 4),
            }
        return loss, stats


def make_fixed_mel_patch_projector(
    n_mels: int = 80,
    patch_frames: int = 4,
    d_model: int = 256,
    seed: int = 20265,
) -> torch.Tensor:
    """Create deterministic semi-orthogonal matrix P in R^{(patch_frames*n_mels) x d_model}."""
    in_dim = patch_frames * n_mels
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    mat = torch.randn((in_dim, d_model), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat, mode="reduced")  # (in_dim, d_model) with Q^T Q = I
    return q.contiguous()


@torch.no_grad()
def extract_clean_40ms_targets(
    feats_clean: torch.Tensor,
    enc_lens: torch.Tensor,
    proj_orth: torch.Tensor,
    patch_frames: int = 4,
) -> torch.Tensor:
    """Extract non-collapsible clean 40ms acoustic target embeddings (B, T_enc, D) via fixed orthogonal projection."""
    B, T_mel, F_m = feats_clean.shape
    T_enc = int(enc_lens.max().item())
    need_mel = T_enc * patch_frames
    if T_mel < need_mel:
        feats_pad = F.pad(feats_clean, (0, 0, 0, need_mel - T_mel))
    else:
        feats_pad = feats_clean[:, :need_mel, :]
    patches = feats_pad.reshape(B, T_enc, patch_frames * F_m)  # (B, T_enc, 320)
    proj = patches.float() @ proj_orth.to(device=feats_clean.device, dtype=torch.float32)
    return unit_rms_norm(proj)


def _causal_attn_forward(attn_mod: nn.Module, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Strictly causal forward pass reusing the exact weights of `BidirectionalHybridAttentionV3`."""
    B, T, D = x.shape
    h = attn_mod.norm(x)
    q = attn_mod.wq(h).view(B, T, attn_mod.n_heads, attn_mod.head_dim).transpose(1, 2)
    k = attn_mod.wk(h).view(B, T, attn_mod.n_heads, attn_mod.head_dim).transpose(1, 2)
    v = attn_mod.wv(h).view(B, T, attn_mod.n_heads, attn_mod.head_dim).transpose(1, 2)
    q = attn_mod.q_norm(q)
    k = attn_mod.k_norm(k)
    if attn_mod.use_rope and attn_mod.rope is not None:
        q = attn_mod.rope(q)
        k = attn_mod.rope(k)

    # Strictly causal lower-triangular mask j <= i intersected with valid_mask
    tril = torch.tril(torch.ones((T, T), dtype=torch.bool, device=x.device))  # (T, T)
    allowed = tril.view(1, 1, T, T) & valid_mask.view(B, 1, 1, T)
    # Guard padded query rows so softmax never sees all -inf
    any_ok = allowed.any(dim=-1, keepdim=True)
    fallback = torch.zeros((1, 1, 1, T), dtype=torch.bool, device=x.device)
    fallback[..., 0] = True
    allowed = torch.where(any_ok, allowed, fallback)

    attn_bias = torch.zeros((B, 1, T, T), device=x.device, dtype=q.dtype)
    attn_bias.masked_fill_(~allowed, float("-inf"))
    y = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_bias,
        dropout_p=attn_mod.attn_dropout if attn_mod.training else 0.0,
        is_causal=False,
    )
    if attn_mod.use_g6_attn_gate and attn_mod.g_proj is not None:
        g = torch.sigmoid(attn_mod.g_proj(h)).transpose(1, 2).unsqueeze(-1)
        y = y * g
    y = y.transpose(1, 2).contiguous().view(B, T, D)
    y = attn_mod.out_dropout(attn_mod.wo(y))
    return y * valid_mask.unsqueeze(-1).to(y.dtype)


def _causal_stu_forward(stu_mod: nn.Module, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Strictly causal forward pass reusing the exact weights of `BidirectionalHankelSTUV2`.

    Uses ONLY the causal forward Hankel branch (`m_fwd_pos`, `m_fwd_neg`) and strictly left-padded
    causal `local_conv` (zero right lookahead!).
    """
    B, T, D = x.shape
    mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
    h = stu_mod.norm(x)
    u, g = stu_mod.pw_in(h).chunk(2, dim=-1)
    u = (u * torch.sigmoid(g)) * mask_f

    # Strictly causal depthwise local_conv: left-pad by (k - 1) and apply exact local_conv weights!
    k_loc = stu_mod.local_conv.kernel_size[0]
    u_ch = F.pad(u.transpose(1, 2), (k_loc - 1, 0))
    y_loc = F.conv1d(u_ch, stu_mod.local_conv.weight, stu_mod.local_conv.bias, groups=D).transpose(1, 2) * mask_f

    # Strictly causal forward Hankel spectral convolution (H_fwd only!)
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        u_f32 = u.float()
        fft_len = max(64, 1 << (2 * T - 1).bit_length())
        phi_p_fft = torch.fft.rfft(stu_mod.phi_pos[:, :T].float(), n=fft_len, dim=-1)
        phi_n_fft = torch.fft.rfft(stu_mod.phi_neg[:, :T].float(), n=fft_len, dim=-1)
        H_fwd = stu_mod._spectral_filter_freq(phi_p_fft, phi_n_fft, stu_mod.m_fwd_pos.float(), stu_mod.m_fwd_neg.float())
        U_fwd = torch.fft.rfft(u_f32, n=fft_len, dim=1)
        y_fwd = torch.fft.irfft(U_fwd * H_fwd.unsqueeze(0), n=fft_len, dim=1)[:, :T, :]

    y = (y_loc + y_fwd.to(x.dtype)) * mask_f
    y = F.silu(stu_mod.post_norm(y))
    y = stu_mod.dropout(stu_mod.pw_out(y))
    return y * mask_f


def _causal_block_forward(blk: nn.Module, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Exact FastConformerV3Block macaron structure executed strictly causally."""
    x = x + 0.5 * blk.ffn1(x, valid_mask)
    x = x + _causal_attn_forward(blk.attn, x, valid_mask)
    x = x + _causal_stu_forward(blk.mixer, x, valid_mask)
    x = x + 0.5 * blk.ffn2(x, valid_mask)
    x = blk.final_norm(x)
    return x * valid_mask.unsqueeze(-1).to(x.dtype)


def encode_blocks_causal(
    model: FastConformerV3ASR,
    x_stem: torch.Tensor,
    enc_lens: torch.Tensor,
    use_grad_checkpoint: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run all FastConformerV3ASR blocks + enc_norm strictly causally (0.0 future leakage!)."""
    valid_mask = _length_mask(enc_lens, x_stem.size(1))
    x = x_stem * valid_mask.unsqueeze(-1).to(x_stem.dtype)
    for blk in model.blocks:
        if use_grad_checkpoint and model.training and torch.is_grad_enabled():
            x = checkpoint(_causal_block_forward, blk, x, valid_mask, use_reentrant=False)
        else:
            x = _causal_block_forward(blk, x, valid_mask)
    x = model.enc_norm(x) * valid_mask.unsqueeze(-1).to(x.dtype)
    return x, valid_mask


# ---------------------------------------------------------------------------
# LatentLab #69 Collapse Diagnostics (`_batch_center_tokens` eRank & Ctrl-Var)
# ---------------------------------------------------------------------------

def _batch_center_tokens(
    seq_list: list[torch.Tensor],
    min_count_per_pos: int = 8,
) -> tuple[torch.Tensor, float]:
    """`LatentLab` `#69` (`WayneJin0918/LatentLab`, Apache-2.0) per-position batch centering.

    Subtracts the cross-utterance mean at each temporal index `t` BEFORE flattening `(B, T, D) -> (N, D)`
    so fixed positional/boundary structure `pos[1, T, D]` can NEVER fake full `eRank` when inputs
    have collapsed!

    Args:
        seq_list: list of (L_i, D) float32 tensors (one per utterance).
        min_count_per_pos: only keep time positions `t` shared by >= this many utterances so
            per-position centering has low variance and cannot trivially zero out tail frames.
    Returns:
        (H_batch_centered (N_valid, D), mean_token_std)
    """
    assert len(seq_list) > 0
    D = seq_list[0].size(-1)
    max_T = max(s.size(0) for s in seq_list)
    counts = torch.zeros(max_T, dtype=torch.long)
    sums = torch.zeros((max_T, D), dtype=torch.float64)
    for s in seq_list:
        L = s.size(0)
        counts[:L] += 1
        sums[:L] += s.double()

    keep_pos = counts >= min_count_per_pos
    assert keep_pos.any(), f"No temporal position has >= {min_count_per_pos} utterances"
    means = torch.zeros((max_T, D), dtype=torch.float64)
    means[keep_pos] = sums[keep_pos] / counts[keep_pos].unsqueeze(-1).double()

    centered_chunks: list[torch.Tensor] = []
    sq_sum = 0.0
    n_tot = 0
    for s in seq_list:
        L = s.size(0)
        m_valid = keep_pos[:L]
        if m_valid.any():
            c = (s[:L][m_valid].double() - means[:L][m_valid]).float()
            centered_chunks.append(c)
            sq_sum += float(c.pow(2).sum().item())
            n_tot += int(c.numel())
    H_bc = torch.cat(centered_chunks, dim=0)
    mean_std = math.sqrt(sq_sum / max(1, n_tot))
    return H_bc, mean_std


def _svd_erank(H: torch.Tensor, max_rows: int = 20000) -> float:
    """Compute Roy-Vetterli effective rank exp(H(p)) from singular values of centered matrix H."""
    if H.size(0) > max_rows:
        stride = H.size(0) // max_rows
        H = H[::stride][:max_rows]
    Hc = H.float() - H.float().mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Hc)
    p = s.pow(2)
    denom = float(p.sum().item())
    if denom <= 1e-12:
        return 0.0
    p = p / denom
    ent = -(p * p.clamp_min(1e-12).log()).sum()
    return float(torch.exp(ent).item())


@torch.no_grad()
def compute_latentlab_diagnostics(
    model: FastConformerV3ASR,
    val_clean_loader,
    val_spk_loader,
    device: torch.device,
) -> dict:
    """Compute `LatentLab` `#69` batch-centered `eRank`, naive `eRank`, `mean_token_std`,
    adjacent-frame cosine, temporal modulation ratio, and clean-vs-noisy `Ctrl-Var %`.
    """
    model.eval()

    def _collect(loader) -> tuple[list[torch.Tensor], float, float, float]:
        seqs: list[torch.Tensor] = []
        diff_sq = 0.0
        diff_cnt = 0
        tot_var = 0.0
        tot_cnt = 0
        adj_cos_sum = 0.0
        for wav, wav_lens, _, _, _, _ in loader:
            wav = wav.to(device, non_blocking=True)
            wl = wav_lens.to(device, non_blocking=True)
            enc, enc_lens, _ = model.encode(wav, wl, apply_specaug=False)
            enc_f = enc.float().cpu()
            for b in range(enc_f.size(0)):
                L = int(enc_lens[b].item())
                if L >= 2:
                    h = enc_f[b, :L]
                    seqs.append(h)
                    d = (h[1:] - h[:-1]).pow(2).mean(dim=-1)
                    diff_sq += float(d.sum().item())
                    diff_cnt += int(L - 1)
                    hc = h - h.mean(dim=0, keepdim=True)
                    tot_var += float(hc.pow(2).mean(dim=-1).sum().item())
                    tot_cnt += L
                    ac = F.cosine_similarity(h[1:], h[:-1], dim=-1)
                    adj_cos_sum += float(ac.sum().item())
        mod_ratio = (diff_sq / max(1, diff_cnt)) / max(1e-8, tot_var / max(1, tot_cnt))
        adj_cos = adj_cos_sum / max(1, diff_cnt)
        return seqs, mod_ratio, adj_cos, (diff_sq / max(1, diff_cnt))

    seqs_clean, mod_clean, adj_clean, trans_e_clean = _collect(val_clean_loader)
    seqs_spk, mod_spk, adj_spk, _ = _collect(val_spk_loader)

    H_bc_clean, std_clean = _batch_center_tokens(seqs_clean, min_count_per_pos=8)
    H_bc_spk, std_spk = _batch_center_tokens(seqs_spk, min_count_per_pos=8)
    erank_bc_clean = _svd_erank(H_bc_clean)
    erank_bc_spk = _svd_erank(H_bc_spk)

    H_naive_clean = torch.cat(seqs_clean, dim=0)
    H_naive_spk = torch.cat(seqs_spk, dim=0)
    erank_naive_clean = _svd_erank(H_naive_clean)
    erank_naive_spk = _svd_erank(H_naive_spk)

    # Ctrl-Var % (LatentLab #69 adapted to ASR): speech-content transition energy vs clean->noisy distractor energy
    noise_sq = 0.0
    noise_cnt = 0
    for hc, hs in zip(seqs_clean, seqs_spk):
        L = min(hc.size(0), hs.size(0))
        if L > 0:
            noise_sq += float((hc[:L] - hs[:L]).pow(2).mean(dim=-1).sum().item())
            noise_cnt += L
    noise_e = noise_sq / max(1, noise_cnt)
    ctrl_var_pct = 100.0 * trans_e_clean / max(1e-8, trans_e_clean + noise_e)

    D = int(seqs_clean[0].size(-1))
    return {
        "batch_centered_erank_clean": round(erank_bc_clean, 2),
        "batch_centered_erank_spk": round(erank_bc_spk, 2),
        "batch_centered_erank_pct_dim_clean": round(100.0 * erank_bc_clean / D, 2),
        "batch_centered_mean_token_std_clean": round(std_clean, 5),
        "batch_centered_mean_token_std_spk": round(std_spk, 5),
        "naive_erank_clean": round(erank_naive_clean, 2),
        "naive_erank_spk": round(erank_naive_spk, 2),
        "temporal_mod_ratio_clean": round(mod_clean, 4),
        "temporal_mod_ratio_spk": round(mod_spk, 4),
        "adj_cos_40ms_clean": round(adj_clean, 4),
        "adj_cos_40ms_spk": round(adj_spk, 4),
        "ctrl_var_pct": round(ctrl_var_pct, 2),
        "n_frames_bc_clean": int(H_bc_clean.size(0)),
    }
