"""Phase 6 — Gate 6C Track 6C.1 Arm 1: Clean-Room Stateless `Conv1d(k=2)` Predictor +
`HAINAN` (`arXiv:2505.23670`) Masked-Predictor TDT built directly on `6b_sc_ctc`.

Architecture:
  - Exact `6b_sc_ctc` encoder (`4x 40ms` stem + 8 blocks + Full-RoPE + g6 + Hankel STU +
    SC-CTC at layers `{2, 5}` + TDT `D={0..4}`).
  - Replaces 1-layer LSTM predictor (`pred_dim=256`) with a **Stateless Causal `Conv1d(k=2)` Predictor**:
      `Embedding(V=1536, d_pred=384)` -> left-pad 1 blank token (`0`) ->
      depthwise `Conv1d(384, 384, k=2, groups=384, bias=False)` ->
      pointwise `QATLinear(384, 384, bias=False, group_size=128)` ->
      `RMSNorm(384)` -> `SiLU` -> `joint.pred_proj(384, 256)`.
  - During training (`HAINAN` predictor masking, `p_mask=0.20`):
      Per-utterance keep mask `keep_mask ~ Bernoulli(1 - p_mask)` (deterministic across Pass 1 and
      Pass 2 of `chunked_batched_tdt_backward_hainan`, NO inverted scaling so AR sees unscaled
      `pred_out` and NAR sees exact `pred_out = 0`!).
  - Supports BOTH:
      1. Primary AR Stateless TDT greedy decode (ring buffer of last 2 emitted non-blank tokens,
         exact streaming-vs-parallel parity `< 1e-6`, zero LSTM state overhead).
      2. Diagnostic `HAINAN` NAR TDT greedy decode (`pred_out = 0` -> `pred_p = joint.pred_proj.bias`,
         ZERO predictor compute!).
"""

from __future__ import annotations

import hashlib
import math
import time
import statistics
import platform

import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F

from bemtevi.train.blocks import RMSNorm
from bemtevi.v2.model_v2 import QATLinear, RNNTJointNetV2
from bemtevi.v2.phase5_5d_models import V3Config
from bemtevi.v2.phase5_5w_tdt_fast import (
    NEG_INF,
    _build_subbatch_ranges,
    _tdt_backward_dp_fast,
    _tdt_forward_dp_fast,
)
from bemtevi.v2.phase6_6b_sc_ctc import FastConformerV3SCCTCASR, build_v3_sc_ctc_config
from bemtevi.v2.run_gate41a import Gate41ADataset, read_wav_fast
from bemtevi.v2.tokenizer import SAMPLE_RATE


def build_v3_stateless_hainan_config(seed: int) -> V3Config:
    """Exact `6b_sc_ctc` encoder blueprint with `pred_dim=384` for Stateless Conv1d(k=2) + HAINAN."""
    cfg = build_v3_sc_ctc_config(seed=seed)
    cfg.pred_dim = 384
    return cfg


class StatelessConv1dPredictor(nn.Module):
    """Clean-room Stateless Causal `Conv1d(k=2)` Predictor (context = last 2 emitted tokens).

    Exact parallel vs step-by-step parity (`max_abs_diff < 1e-6`) and exact `0.0` future-token leak:
      - Input sequence `tokens = [0, y_1, ..., y_U]` (`tokens[:, 0] == 0` is blank/SOS).
      - Left-pad 1 blank token `0` -> `[0, 0, y_1, ..., y_U]`.
      - Window at output step `u`: `[y_{u-1}, y_u]` (with `y_{-1} = y_0 = 0`).
      - Depthwise `Conv1d(d, d, k=2, groups=d, bias=False)` -> pointwise `QATLinear(d, d, bias=False)`
        -> `RMSNorm(d)` -> `SiLU`.
    """

    def __init__(
        self,
        vocab_size: int = 1536,
        pred_dim: int = 384,
        context_size: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        assert context_size == 2, "StatelessConv1dPredictor expects context_size=2"
        assert pred_dim % 128 == 0, f"pred_dim={pred_dim} must be divisible by 128 for ORT W4A8 QATLinear"
        self.vocab_size = int(vocab_size)
        self.pred_dim = int(pred_dim)
        self.context_size = int(context_size)
        self.engram = None  # interface parity with EngramRNNTPredictionNetV3

        self.embed = nn.Embedding(self.vocab_size, self.pred_dim)
        self.dropout = nn.Dropout(dropout)
        self.dw_conv = nn.Conv1d(
            self.pred_dim,
            self.pred_dim,
            kernel_size=self.context_size,
            padding=0,
            groups=self.pred_dim,
            bias=False,
        )
        self.pw_proj = QATLinear(self.pred_dim, self.pred_dim, bias=False, group_size=128)
        self.norm = RMSNorm(self.pred_dim)

    def forward(
        self,
        tokens: torch.Tensor,
        state=None,
        keep_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        """Parallel sequence forward on `tokens` of shape `(B, U+1)` (leading blank at index 0)."""
        tok_pad = F.pad(tokens, (self.context_size - 1, 0), value=0)  # (B, U+2)
        e = self.dropout(self.embed(tok_pad))  # (B, U+2, D)
        c = self.dw_conv(e.transpose(1, 2)).transpose(1, 2)  # (B, U+1, D)
        h = F.silu(self.norm(self.pw_proj(c)))
        if keep_mask is not None:
            h = h * keep_mask.to(dtype=h.dtype)
        return h, None

    def forward_step(
        self,
        prev_tok: int,
        curr_tok: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Exact single-step stateless inference for ring buffer `[prev_tok, curr_tok]` -> `(1, D)`.

        Uses exact algebraic inner product `e_prev * w[:, 0] + e_curr * w[:, 1]` matching `F.conv1d`
        to `< 1e-6` while eliminating B=1 `Conv1d` dispatch overhead on CPU!
        """
        e_prev = self.embed.weight[prev_tok]  # (D,)
        e_curr = self.embed.weight[curr_tok]  # (D,)
        w = self.dw_conv.weight[:, 0, :]  # (D, 2)
        c = (e_prev * w[:, 0] + e_curr * w[:, 1]).unsqueeze(0)  # (1, D)
        return F.silu(self.norm(self.pw_proj(c)))  # (1, D)


class FastConformerV3StatelessHainanASR(FastConformerV3SCCTCASR):
    """`6b_sc_ctc` encoder + Stateless `Conv1d(k=2)` Predictor (`d_pred=384`) + `HAINAN` TDT."""

    def __init__(
        self,
        cfg: V3Config,
        sc_layers: tuple[int, ...] = (2, 5),
        hainan_mask_prob: float = 0.20,
    ) -> None:
        super().__init__(cfg, sc_layers=sc_layers)
        self.hainan_mask_prob = float(hainan_mask_prob)
        self.pred_net = StatelessConv1dPredictor(
            vocab_size=cfg.vocab_size,
            pred_dim=cfg.pred_dim,
            context_size=2,
            dropout=cfg.dropout,
        )
        joint_out_dim = cfg.vocab_size + (len(cfg.tdt_durations) if cfg.use_tdt else 0)
        self.joint_net = RNNTJointNetV2(
            cfg.d_model, cfg.pred_dim, cfg.joint_dim, joint_out_dim, dropout=cfg.dropout
        )
        self._init_stateless_decoder_weights()

    def _init_stateless_decoder_weights(self) -> None:
        """Deterministic SHA-256 initialization for predictor & joint weights (leaving encoder bit-exact vs 6b_sc_ctc)."""
        def _gen(param_name: str) -> torch.Generator:
            h = int.from_bytes(
                hashlib.sha256(f"{self.cfg.init_seed}:{param_name}".encode("utf-8")).digest()[:8],
                "little",
            )
            g = torch.Generator(device="cpu")
            g.manual_seed(h & 0x7FFFFFFFFFFFFFFF)
            return g

        with torch.no_grad():
            for prefix, root_mod in [("pred_net", self.pred_net), ("joint_net", self.joint_net)]:
                for sub_name, m in root_mod.named_modules():
                    full_name = f"{prefix}.{sub_name}" if sub_name else prefix
                    if isinstance(m, nn.Linear):
                        std = (
                            1.0 / math.sqrt(max(1, m.in_features))
                            if full_name == "pred_net.pw_proj"
                            else 0.02
                        )
                        w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(
                            0.0, std, generator=_gen(f"{full_name}.weight")
                        )
                        m.weight.copy_(w.to(m.weight.dtype))
                        if m.bias is not None:
                            m.bias.zero_()
                    elif isinstance(m, nn.Conv1d):
                        fan_in = (m.in_channels // m.groups) * math.prod(m.kernel_size)
                        std = 1.0 / math.sqrt(max(1, fan_in))
                        w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(
                            0.0, std, generator=_gen(f"{full_name}.weight")
                        )
                        m.weight.copy_(w.to(m.weight.dtype))
                    elif isinstance(m, nn.Embedding):
                        w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(
                            0.0, 0.02, generator=_gen(f"{full_name}.weight")
                        )
                        m.weight.copy_(w.to(m.weight.dtype))

    @torch.no_grad()
    def decode_greedy(
        self,
        enc: torch.Tensor,
        enc_lens: torch.Tensor,
        sp: spm.SentencePieceProcessor,
        max_sym_per_frame: int = 5,
        nar_mode: bool = False,
    ) -> tuple[list[str], dict]:
        """Exact streaming greedy TDT decoder supporting BOTH AR Stateless and HAINAN NAR modes.

        - `nar_mode=False` (Primary AR Stateless): updates `[prev_tok, curr_tok]` ring buffer on
          every emitted non-blank token and runs stateless `Conv1d(k=2)` predictor.
        - `nar_mode=True` (Diagnostic HAINAN NAR): sets `pred_out = 0`, so `pred_p = joint.pred_proj.bias`
          (ZERO predictor calls and ZERO `pred_proj` matmuls!).
        """
        B = enc.size(0)
        device = enc.device
        V = self.cfg.vocab_size
        use_tdt = self.cfg.use_tdt
        enc_proj = self.joint_net.enc_proj(enc)

        # Precompute constant initial / NAR pred_p once per batch!
        if nar_mode:
            if self.joint_net.pred_proj.bias is not None:
                pred_p_const = self.joint_net.pred_proj.bias.view(1, -1)
            else:
                pred_p_const = torch.zeros((1, self.cfg.joint_dim), dtype=enc_proj.dtype, device=device)
        else:
            pred_h0 = self.pred_net.forward_step(0, 0, device=device)
            pred_p_init = self.joint_net.pred_proj(pred_h0)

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
            prev_tok = 0
            curr_tok = 0
            pred_p = pred_p_const if nar_mode else pred_p_init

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
                        if not nar_mode:
                            prev_tok, curr_tok = curr_tok, k
                            pred_h = self.pred_net.forward_step(prev_tok, curr_tok, device=device)
                            pred_p = self.joint_net.pred_proj(pred_h)
                        if emitted_at_t >= max_sym_per_frame:
                            t += 1
                            emitted_at_t = 0
                else:
                    k = int(logits[:, :V].argmax(dim=-1).item())
                    if k == 0:
                        d = 1 + int(logits[:, V + 1 :].argmax(dim=-1).item())
                        dur_hist[d] += 1
                        t += d
                        emitted_at_t = 0
                    else:
                        hyps.append(k)
                        emitted_tokens += 1
                        d = int(logits[:, V:].argmax(dim=-1).item())
                        dur_hist[d] += 1
                        if not nar_mode:
                            prev_tok, curr_tok = curr_tok, k
                            pred_h = self.pred_net.forward_step(prev_tok, curr_tok, device=device)
                            pred_p = self.joint_net.pred_proj(pred_h)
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
            "nar_mode": bool(nar_mode),
        }
        return texts, stats


def chunked_batched_tdt_backward_hainan(
    enc_det: torch.Tensor,
    pred_net: StatelessConv1dPredictor,
    joint_net: nn.Module,
    targets: torch.Tensor,
    enc_lens: torch.Tensor,
    tgt_lens: torch.Tensor,
    keep_mask: torch.Tensor | None = None,
    durations: tuple[int, ...] = (0, 1, 2, 3, 4),
    blank: int = 0,
    max_joint_elems: int = 28000,
) -> tuple[float, bool]:
    """Exact chunked batched TDT forward+backward with deterministic HAINAN `keep_mask` consistency.

    Applies the EXACT same `keep_mask` `(B, 1, 1)` (sliced to `[i:j]`) in BOTH Pass 1 (no-grad DP)
    and Pass 2 (autograd backward) so HAINAN predictor masking (`p_mask=0.20`) is 100% mathematically
    consistent between forward posteriors and backward gradients!
    """
    assert durations[0] == 0 and list(durations) == list(range(len(durations)))
    device = enc_det.device
    dtype = torch.float32
    B = enc_det.size(0)
    n_dur = len(durations)
    d_max = durations[-1]

    enc_lens_cpu = enc_lens.cpu().tolist()
    tgt_lens_cpu = tgt_lens.cpu().tolist()
    T_max = max(enc_lens_cpu)
    U_max = max(tgt_lens_cpu)
    L_max = U_max + 1

    T_lens = enc_lens.to(device=device, dtype=torch.long)
    U_lens = tgt_lens.to(device=device, dtype=torch.long)
    tgt_l = targets.to(device=device, dtype=torch.long)
    ranges = _build_subbatch_ranges(enc_lens_cpu, tgt_lens_cpu, max_joint_elems)

    sos = torch.zeros((B, 1), dtype=torch.long, device=device)
    pred_in_full = torch.cat([sos, tgt_l[:, :U_max]], dim=1) if U_max > 0 else sos

    u_grid = torch.arange(L_max, device=device).unsqueeze(0)
    valid_u = u_grid <= U_lens.unsqueeze(1)
    valid_emit_u = u_grid[:, :U_max] < U_lens.unsqueeze(1)

    emit0 = torch.full((B, T_max, U_max), NEG_INF, dtype=dtype, device=device)
    blank_trans = torch.full((B, T_max, L_max, n_dur - 1), NEG_INF, dtype=dtype, device=device)
    emit_trans = torch.full((B, T_max, U_max, n_dur - 1), NEG_INF, dtype=dtype, device=device)

    with torch.no_grad():
        pred_out_ng, _ = pred_net(pred_in_full, keep_mask=keep_mask)
        for i, j, sub_t, sub_u in ranges:
            p_sub = pred_out_ng[i:j, : sub_u + 1].contiguous()
            t_step = max(1, max_joint_elems // max(1, (j - i) * (sub_u + 1)))
            for t0 in range(0, sub_t, t_step):
                t1 = min(sub_t, t0 + t_step)
                e_ch = enc_det[i:j, t0:t1].contiguous()
                j_sub = joint_net(e_ch, p_sub).float()
                V = j_sub.size(-1) - n_dur
                z_tok = j_sub[..., :V]
                z_dur = j_sub[..., V:]
                log_p_tok = F.log_softmax(z_tok, dim=-1)
                log_p_dur_nb = F.log_softmax(z_dur, dim=-1)
                log_p_dur_b = F.log_softmax(z_dur[..., 1:], dim=-1)

                lp_blank_tok = log_p_tok[..., blank]
                blank_trans[i:j, t0:t1, : sub_u + 1] = lp_blank_tok.unsqueeze(-1) + log_p_dur_b
                if sub_u > 0:
                    t_sub_safe = tgt_l[i:j, :sub_u].clamp(0, V - 1)
                    idx_g = t_sub_safe.view(j - i, 1, sub_u, 1).expand(j - i, t1 - t0, sub_u, 1)
                    lp_emit_tok = torch.gather(log_p_tok[:, :, :sub_u, :], dim=-1, index=idx_g).squeeze(-1)
                    v_eu = valid_emit_u[i:j, :sub_u].unsqueeze(1)
                    emit0[i:j, t0:t1, :sub_u] = (lp_emit_tok + log_p_dur_nb[:, :, :sub_u, 0]).masked_fill(~v_eu, NEG_INF)
                    emit_trans[i:j, t0:t1, :sub_u] = (
                        lp_emit_tok.unsqueeze(-1) + log_p_dur_nb[:, :, :sub_u, 1:]
                    ).masked_fill(~v_eu.unsqueeze(-1), NEG_INF)
                del j_sub, z_tok, z_dur, log_p_tok, log_p_dur_nb, log_p_dur_b
        del pred_out_ng

    dp_dev = torch.device("cpu")
    emit0_t = emit0.transpose(0, 1).to(device=dp_dev, dtype=torch.float64).contiguous()
    blank_t = blank_trans.permute(1, 3, 0, 2).to(device=dp_dev, dtype=torch.float64).contiguous()
    emit_t = emit_trans.permute(1, 3, 0, 2).to(device=dp_dev, dtype=torch.float64).contiguous()
    valid_u_cpu = valid_u.to(dp_dev)
    T_lens_cpu = T_lens.to(dp_dev)

    is_final_u = u_grid == U_lens.unsqueeze(1)
    is_penult_u = (u_grid[:, :U_max] + 1) == U_lens.unsqueeze(1)

    alpha = _tdt_forward_dp_fast(emit0_t, blank_t, emit_t, valid_u_cpu, d_max).to(device=device, dtype=dtype)
    beta = _tdt_backward_dp_fast(
        emit0_t,
        blank_t,
        emit_t,
        T_lens_cpu,
        valid_u_cpu,
        is_final_u.to(dp_dev),
        is_penult_u.to(dp_dev),
        d_max,
    ).to(device=device, dtype=dtype)

    b_idx = torch.arange(B, device=device)
    alpha_term = torch.full((B,), NEG_INF, dtype=dtype, device=device)
    for d in range(1, d_max + 1):
        t_src = T_lens - d
        valid_t_d = t_src >= 0
        t_safe = t_src.clamp_min(0)
        cand_b = alpha[b_idx, t_safe, U_lens] + blank_trans[b_idx, t_safe, U_lens, d - 1]
        cand_b = torch.where(valid_t_d, cand_b, torch.full_like(cand_b, NEG_INF))
        alpha_term = torch.logaddexp(alpha_term, cand_b)
        if U_max > 0:
            valid_nb = valid_t_d & (U_lens >= 1)
            u_prev = (U_lens - 1).clamp_min(0)
            cand_nb = alpha[b_idx, t_safe, u_prev] + emit_trans[b_idx, t_safe, u_prev, d - 1]
            cand_nb = torch.where(valid_nb, cand_nb, torch.full_like(cand_nb, NEG_INF))
            alpha_term = torch.logaddexp(alpha_term, cand_nb)

    nll = -alpha_term
    loss_sum = float(nll.sum().item())
    if not (torch.isfinite(nll).all().item()):
        return loss_sum, False

    t_grid = torch.arange(T_max, device=device).view(1, T_max, 1)
    valid_t = t_grid < T_lens.view(B, 1, 1)
    valid_node = valid_t & valid_u.unsqueeze(1)
    norm_logz = alpha_term.view(B, 1, 1)

    gamma_b = torch.zeros((B, T_max, L_max, n_dur - 1), dtype=dtype, device=device)
    gamma_nb = torch.zeros((B, T_max, L_max, n_dur), dtype=dtype, device=device)

    if U_max > 0:
        log_g0 = alpha[:, :, :U_max] + emit0 + beta[:, :, 1:] - norm_logz
        valid_g0 = valid_t & valid_emit_u.unsqueeze(1)
        gamma_nb[:, :, :U_max, 0] = torch.where(
            valid_g0 & (log_g0 > NEG_INF * 0.5),
            torch.exp(log_g0.clamp_max(0.0)),
            torch.zeros_like(log_g0),
        )

    for d in range(1, d_max + 1):
        t_dst_grid = t_grid + d
        hits_term = t_dst_grid == T_lens.view(B, 1, 1)
        in_bounds = t_dst_grid < T_lens.view(B, 1, 1)

        beta_shift = torch.full((B, T_max, L_max), NEG_INF, dtype=dtype, device=device)
        if d < T_max:
            beta_shift[:, : T_max - d, :] = beta[:, d:, :]

        beta_dst_b = torch.where(
            hits_term & is_final_u.unsqueeze(1),
            torch.zeros_like(beta_shift),
            torch.where(in_bounds, beta_shift, torch.full_like(beta_shift, NEG_INF)),
        )
        log_gb = alpha + blank_trans[..., d - 1] + beta_dst_b - norm_logz
        gamma_b[..., d - 1] = torch.where(
            valid_node & (log_gb > NEG_INF * 0.5),
            torch.exp(log_gb.clamp_max(0.0)),
            torch.zeros_like(log_gb),
        )

        if U_max > 0:
            beta_dst_nb = torch.where(
                hits_term & is_penult_u.unsqueeze(1),
                torch.zeros((B, T_max, U_max), dtype=dtype, device=device),
                torch.where(
                    in_bounds,
                    beta_shift[:, :, 1:],
                    torch.full((B, T_max, U_max), NEG_INF, dtype=dtype, device=device),
                ),
            )
            log_gnb = alpha[:, :, :U_max] + emit_trans[..., d - 1] + beta_dst_nb - norm_logz
            valid_gnb = valid_t & valid_emit_u.unsqueeze(1)
            gamma_nb[:, :, :U_max, d] = torch.where(
                valid_gnb & (log_gnb > NEG_INF * 0.5),
                torch.exp(log_gnb.clamp_max(0.0)),
                torch.zeros_like(log_gnb),
            )

    del alpha, beta, emit0, blank_trans, emit_trans

    for i, j, sub_t, sub_u in ranges:
        t_sub = tgt_l[i:j, :sub_u].contiguous()
        p_in = torch.cat([sos[i:j], t_sub], dim=1) if sub_u > 0 else sos[i:j]
        km_sub = keep_mask[i:j] if keep_mask is not None else None
        p_sub, _ = pred_net(p_in, keep_mask=km_sub)
        p_det = p_sub.detach().requires_grad_(True)
        t_step = max(1, max_joint_elems // max(1, (j - i) * (sub_u + 1)))

        for t0 in range(0, sub_t, t_step):
            t1 = min(sub_t, t0 + t_step)
            e_ch = enc_det[i:j, t0:t1].contiguous()
            j_sub = joint_net(e_ch, p_det)
            V = j_sub.size(-1) - n_dur

            with torch.no_grad():
                z_tok = j_sub[..., :V].float()
                z_dur = j_sub[..., V:].float()
                p_dur_nb = F.softmax(z_dur, dim=-1)
                p_dur_b = F.softmax(z_dur[..., 1:], dim=-1)

                gb_s = gamma_b[i:j, t0:t1, : sub_u + 1]
                gnb_s = gamma_nb[i:j, t0:t1, : sub_u + 1]
                vn_s = valid_node[i:j, t0:t1, : sub_u + 1]
                Gb = gb_s.sum(dim=-1)
                Gnb = gnb_s.sum(dim=-1)
                Gtot = Gb + Gnb

                grad_logits = torch.empty_like(j_sub, dtype=dtype)
                g_tok = grad_logits[..., :V]
                g_tok.copy_(F.softmax(z_tok, dim=-1))
                g_tok.mul_(Gtot.unsqueeze(-1))
                g_tok[..., blank].sub_(Gb)
                if sub_u > 0:
                    t_safe = t_sub.clamp(0, V - 1)
                    idx_sc = t_safe.view(j - i, 1, sub_u, 1).expand(j - i, t1 - t0, sub_u, 1)
                    g_tok[:, :, :sub_u, :].scatter_add_(dim=-1, index=idx_sc, src=-Gnb[:, :, :sub_u].unsqueeze(-1))

                g_dur = grad_logits[..., V:]
                g_dur.copy_(Gnb.unsqueeze(-1) * p_dur_nb - gnb_s)
                g_dur[..., 1:].add_(Gb.unsqueeze(-1) * p_dur_b - gb_s)
                grad_logits.mul_(vn_s.unsqueeze(-1).to(dtype))

            j_sub.backward(grad_logits)
            del j_sub, grad_logits

        if p_det.grad is not None:
            p_sub.backward(p_det.grad)
        del p_sub, p_det

    return loss_sum, True


@torch.no_grad()
def evaluate_v3_hainan_mode(
    model: FastConformerV3StatelessHainanASR,
    loader,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    nar_mode: bool = False,
) -> tuple[dict, list[dict]]:
    """Evaluate `6c_stateless_hainan` in either AR Stateless (`nar_mode=False`) or HAINAN NAR (`nar_mode=True`)."""
    from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, ctc_greedy_decode

    model.eval()
    refs_raw: list[str] = []
    hyps_dec: list[str] = []
    hyps_ctc: list[str] = []
    ctc_losses: list[float] = []
    utt_tgt_lens: list[int] = []

    tot_frames = 0
    frames_evaluated = 0
    joint_evals = 0
    emitted_tokens = 0
    dur_hist_acc: list[int] | None = None

    for wav, wav_lens, _, ctc_tgt, tgt_lens, raw_texts in loader:
        wav = wav.to(device, non_blocking=True)
        wav_lens_d = wav_lens.to(device, non_blocking=True)
        ctc_tgt_d = ctc_tgt.to(device, non_blocking=True)
        tgt_lens_l = tgt_lens.long().to(device, non_blocking=True)

        enc, enc_lens, _ = model.encode(wav, wav_lens_d, apply_specaug=False)
        ctc_logits = model.ctc_head(enc)
        lp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
        lvec = F.ctc_loss(lp, ctc_tgt_d, enc_lens, tgt_lens_l, blank=0, reduction="none", zero_infinity=True)
        per_tok = (lvec / tgt_lens_l.float().clamp_min(1.0)).cpu().tolist()

        dec_ctc = ctc_greedy_decode(ctc_logits, enc_lens, sp, blank_id=0)
        dec_txt, dstats = model.decode_greedy(enc, enc_lens, sp, max_sym_per_frame=5, nar_mode=nar_mode)

        tot_frames += dstats["total_frames"]
        frames_evaluated += dstats["frames_evaluated"]
        joint_evals += dstats["joint_evals"]
        emitted_tokens += dstats["emitted_tokens"]
        if dur_hist_acc is None:
            dur_hist_acc = list(dstats["dur_hist"])
        else:
            for idx_d, cnt in enumerate(dstats["dur_hist"]):
                dur_hist_acc[idx_d] += cnt

        refs_raw.extend(raw_texts)
        hyps_dec.extend(dec_txt)
        hyps_ctc.extend(dec_ctc)
        ctc_losses.extend(per_tok)
        utt_tgt_lens.extend(tgt_lens.tolist())

    sum_dec, utts_dec = compute_v2_utterance_stats(refs_raw, hyps_dec, ctc_losses, utt_tgt_lens)
    sum_ctc, _ = compute_v2_utterance_stats(refs_raw, hyps_ctc, ctc_losses, utt_tgt_lens)
    sum_dec["ctc_norm_wer_pct"] = sum_ctc["norm_wer_pct"]
    sum_dec["ctc_norm_cer_pct"] = sum_ctc["norm_cer_pct"]
    sum_dec["decode_stats"] = {
        "total_frames": tot_frames,
        "frames_evaluated": frames_evaluated,
        "frames_eval_ratio": round(frames_evaluated / max(1, tot_frames), 4),
        "joint_evals": joint_evals,
        "joint_evals_per_frame": round(joint_evals / max(1, tot_frames), 4),
        "emitted_tokens": emitted_tokens,
        "dur_hist": dur_hist_acc or [],
        "nar_mode": bool(nar_mode),
    }
    return sum_dec, utts_dec


@torch.no_grad()
def benchmark_cpu_decode_latency_hainan(
    folded_cpu: FastConformerV3StatelessHainanASR,
    val_ds: Gate41ADataset,
    sp: spm.SentencePieceProcessor,
    n_clips: int = 50,
    warmup_clips: int = 3,
    num_threads: int = 4,
    nar_mode: bool = False,
) -> dict:
    """Measure real B=1 CPU encode + greedy decode latency (4 threads) in AR Stateless or NAR mode."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(int(num_threads))
    folded_cpu.eval()
    n_use = min(int(n_clips), len(val_ds))
    n_warm = min(int(warmup_clips), n_use)

    wavs = []
    audio_secs = []
    for i in range(n_use):
        w = read_wav_fast(str(val_ds.items[i][0]))
        wavs.append(torch.from_numpy(w).unsqueeze(0))
        audio_secs.append(len(w) / float(SAMPLE_RATE))

    for i in range(n_warm):
        wl = torch.tensor([wavs[i].size(1)], dtype=torch.long)
        enc, el, _ = folded_cpu.encode(wavs[i], wl, apply_specaug=False)
        _ = folded_cpu.decode_greedy(enc, el, sp, max_sym_per_frame=5, nar_mode=nar_mode)

    enc_ms_list = []
    dec_ms_list = []
    tot_frames = 0
    frames_eval = 0
    joint_evals = 0

    for i in range(n_use):
        wl = torch.tensor([wavs[i].size(1)], dtype=torch.long)
        t0 = time.perf_counter()
        enc, el, _ = folded_cpu.encode(wavs[i], wl, apply_specaug=False)
        t1 = time.perf_counter()
        _, st = folded_cpu.decode_greedy(enc, el, sp, max_sym_per_frame=5, nar_mode=nar_mode)
        t2 = time.perf_counter()
        enc_ms_list.append((t1 - t0) * 1000.0)
        dec_ms_list.append((t2 - t1) * 1000.0)
        tot_frames += st["total_frames"]
        frames_eval += st["frames_evaluated"]
        joint_evals += st["joint_evals"]

    torch.set_num_threads(prev_threads)

    tot_audio_sec = float(sum(audio_secs))
    enc_ms_sum = float(sum(enc_ms_list))
    dec_ms_sum = float(sum(dec_ms_list))
    tot_ms_sum = enc_ms_sum + dec_ms_sum
    tot_wall_sec = tot_ms_sum / 1000.0
    dec_wall_sec = dec_ms_sum / 1000.0

    return {
        "nar_mode": bool(nar_mode),
        "n_clips": n_use,
        "warmup_clips": n_warm,
        "num_threads": int(num_threads),
        "cpu_model": platform.processor(),
        "total_audio_sec": round(tot_audio_sec, 2),
        "mean_clip_sec": round(tot_audio_sec / max(1, n_use), 3),
        "encode_ms_per_clip": round(enc_ms_sum / max(1, n_use), 2),
        "decode_ms_per_clip": round(dec_ms_sum / max(1, n_use), 2),
        "total_ms_per_clip": round(tot_ms_sum / max(1, n_use), 2),
        "median_total_ms_per_clip": round(float(statistics.median([a + b for a, b in zip(enc_ms_list, dec_ms_list)])), 2),
        "xrt": round(tot_audio_sec / max(1e-6, tot_wall_sec), 2),
        "rtf": round(tot_wall_sec / max(1e-6, tot_audio_sec), 5),
        "decoder_xrt": round(tot_audio_sec / max(1e-6, dec_wall_sec), 2),
        "decoder_rtf": round(dec_wall_sec / max(1e-6, tot_audio_sec), 5),
        "frames_eval_ratio": round(frames_eval / max(1, tot_frames), 4),
        "joint_evals_per_frame": round(joint_evals / max(1, tot_frames), 4),
    }
