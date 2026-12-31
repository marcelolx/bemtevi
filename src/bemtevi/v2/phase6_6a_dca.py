"""Phase 6 — Gate 6A Arm 1: Clean-Room Deep Cross-Layer Attention (DCA) & Confidence-Gated Looping
(`arXiv:2612.39586`) on `bemtevi v3` (`4x 40ms` stem + Full-RoPE + g6 + Hankel STU + TDT D={0..4}).

Design invariants:
  1. Subclasses `FastConformerV3ASR` and adds DCA modules strictly AFTER `super().__init__(cfg)` so
     every shared parameter (`stem`, `blocks`, `enc_norm`, `ctc_head`, `pred_net`, `joint_net`) has
     bit-identical SHA-256 initialization vs `5w_v3_scratch`.
  2. Early acoustic bank (`M=3`): RMSNorm'd `[h_stem, h_0, h_1]` masked to `0.0` on padded frames.
  3. Upper encoder blocks (`l >= L // 2`, i.e., blocks 4, 5, 6, 7): frame-aligned multi-head
     cross-layer attention across `M=3` early states (`O(T * M * D)` complexity, `< 1.5%` FLOPs,
     `< 1.0%` extra params = `+142,120` params = `+0.99996%` of `14.21M`), FULL-RANK `256`-dim
     per-head output projection (`4 x QATLinear(64, 64)`), and input-dependent per-channel gate
     `g_dca = sigmoid(gate_up(gate_down(h_norm(h_l))))` initialized with `bias = -2.0` (`sigmoid(-2) ~ 0.119`)
     and residual-scaled `head_projs` so step-0 perturbation is small and bounded while gradients flow.
  4. Strict `0.0` pad leak on padded frames, full `QATLinear` W4A8 coverage, and ONNX-compatible
     STU folding (`half_width=62` -> `Conv1d(k=125)`).
  5. Zero-training-cost Diagnostic 6A.1c: Confidence-Gated Encoder Looping — runs 1 extra pass of the
     final 2 encoder blocks `[L-2, L-1]` (+ their DCA bridges) ONLY on utterances whose mean frame
     CTC entropy exceeds `tau_H` (locked strictly at the 75th percentile of `val_clean`).
"""

from __future__ import annotations

import copy
import hashlib
import math
import platform
import statistics
import time

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from bemtevi.train.blocks import RMSNorm, _length_mask
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, ctc_greedy_decode
from bemtevi.v2.model_v2 import QATLinear
from bemtevi.v2.phase5_5d_models import FastConformerV3ASR, V3Config, build_gate5d_config
from bemtevi.v2.run_gate41a import Gate41ADataset, read_wav_fast
from bemtevi.v2.tokenizer import SAMPLE_RATE


def build_v3_dca_config(seed: int) -> V3Config:
    """Exact bemtevi v3 blueprint (`4x 40ms` + TDT D={0..4}) used as base for Arm 1 `6a_dca`."""
    cfg = build_gate5d_config("5d_anchor_v2", seed=seed)
    cfg.stem_stride = 4
    cfg.max_seq_len = 768
    cfg.use_tdt = True
    cfg.tdt_durations = (0, 1, 2, 3, 4)
    cfg.grad_checkpoint = True
    return cfg


class DCABridge(nn.Module):
    """Lightweight frame-aligned multi-head Deep Cross-Layer Attention bridge (`O(T * M * D)`).

    For each frame `t` and head `h`, attends over the `M=3` early acoustic layer representations
    `[h_stem, h_0, h_1]` (full `head_dim=64` preserved per head), projects via full-rank per-head
    `QATLinear(64, 64)`, and gates back into `h_l` via an input-dependent per-channel sigmoid gate
    initialized with `bias = -2.0`.
    """

    def __init__(
        self,
        dim: int = 256,
        n_heads: int = 4,
        d_qk_head: int = 8,
        gate_rank: int = 16,
        gate_init_bias: float = -2.0,
    ) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.dim // self.n_heads
        self.d_qk_head = int(d_qk_head)
        self.d_qk = self.n_heads * self.d_qk_head
        self.gate_rank = int(gate_rank)
        self.gate_init_bias = float(gate_init_bias)
        self.inv_sqrt_qk = 1.0 / math.sqrt(float(self.d_qk_head))

        self.h_norm = RMSNorm(self.dim)
        self.q_proj = QATLinear(self.dim, self.d_qk, bias=False, group_size=128)
        self.q_norm = RMSNorm(self.d_qk_head)

        # Full-rank block-diagonal per-head projection (4 x 64x64 = 16,384 params, full 256-dim rank!)
        self.head_projs = nn.ModuleList(
            [QATLinear(self.head_dim, self.head_dim, bias=False, group_size=self.head_dim) for _ in range(self.n_heads)]
        )

        # Input-dependent per-channel gate g_dca = sigmoid(gate_up(gate_down(h_norm(h_l))))
        self.gate_down = QATLinear(self.dim, self.gate_rank, bias=False, group_size=128)
        self.gate_up = QATLinear(self.gate_rank, self.dim, bias=True, group_size=self.gate_rank)

    def forward(
        self,
        h_l: torch.Tensor,
        h_early_bank: torch.Tensor,
        k_early: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            h_l: (B, T, D) current upper-block output
            h_early_bank: (B, T, M, H, Dh) RMSNorm'd early layer states
            k_early: (B, T, M, H, d_qk_head) RMSNorm'd early keys
            valid_mask: (B, T) bool mask (True = valid, False = pad)
        Returns:
            (B, T, D) updated hidden state with exact `0.0` on padded frames.
        """
        B, T, _ = h_l.shape
        mask_f = valid_mask.unsqueeze(-1).to(h_l.dtype)
        hn = self.h_norm(h_l)

        # Frame-aligned cross-layer attention across M=3 early states per head: O(T * M * d_qk_head)
        q = self.q_proj(hn).view(B, T, 1, self.n_heads, self.d_qk_head)
        q = self.q_norm(q)
        scores = (q * k_early).sum(dim=-1) * self.inv_sqrt_qk  # (B, T, M, H)
        attn = F.softmax(scores.float(), dim=2).to(h_l.dtype)  # softmax over M early layers
        mixed = (attn.unsqueeze(-1) * h_early_bank).sum(dim=2)  # (B, T, H, Dh)

        # Full-rank per-head projection back into residual space
        proj_heads = [self.head_projs[h_i](mixed[:, :, h_i, :]) for h_i in range(self.n_heads)]
        proj_out = torch.cat(proj_heads, dim=-1)  # (B, T, D)

        # Input-dependent per-channel gate initialized near sigmoid(-2.0) ~ 0.119
        g_dca = torch.sigmoid(self.gate_up(self.gate_down(hn)))
        out = h_l + g_dca * proj_out
        return out * mask_f


class FastConformerV3DCAASR(FastConformerV3ASR):
    """`FastConformerV3ASR` (`4x 40ms` + TDT) augmented with clean-room Deep Cross-Layer Attention (DCA)."""

    def __init__(
        self,
        cfg: V3Config,
        dca_d_qk_head: int = 8,
        dca_gate_rank: int = 16,
        dca_gate_init_bias: float = -2.0,
    ) -> None:
        super().__init__(cfg)
        self.dca_d_qk_head = int(dca_d_qk_head)
        self.dca_gate_rank = int(dca_gate_rank)
        self.dca_gate_init_bias = float(dca_gate_init_bias)
        self.dca_num_early = 3  # [h_stem, h_0, h_1]
        self.dca_start_layer = cfg.n_layers // 2  # l >= 4 for 8-layer encoder (4 upper blocks)

        d_qk = cfg.n_heads * self.dca_d_qk_head
        self.dca_early_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(self.dca_num_early)])
        self.dca_early_k_proj = QATLinear(cfg.d_model, d_qk, bias=False, group_size=128)
        self.dca_early_k_norm = RMSNorm(self.dca_d_qk_head)
        self.dca_bridges = nn.ModuleList(
            [
                DCABridge(
                    dim=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_qk_head=self.dca_d_qk_head,
                    gate_rank=self.dca_gate_rank,
                    gate_init_bias=self.dca_gate_init_bias,
                )
                for _ in range(cfg.n_layers - self.dca_start_layer)
            ]
        )
        self._init_dca_weights()

    def _init_dca_weights(self) -> None:
        """Deterministic SHA-256 initialization for DCA modules only (leaves all base weights bit-identical)."""
        def _gen(param_name: str) -> torch.Generator:
            h = int.from_bytes(hashlib.sha256(f"{self.cfg.init_seed}:{param_name}".encode("utf-8")).digest()[:8], "little")
            g = torch.Generator(device="cpu")
            g.manual_seed(h & 0x7FFFFFFFFFFFFFFF)
            return g

        res_scale = 1.0 / math.sqrt(2.0 * self.cfg.n_layers)
        with torch.no_grad():
            for name, m in self.named_modules():
                if not name.startswith("dca_"):
                    continue
                if isinstance(m, nn.Linear):
                    wname = f"{name}.weight"
                    if ".head_projs." in name:
                        std = 0.02 * res_scale
                    else:
                        std = 0.02
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, std, generator=_gen(wname))
                    m.weight.copy_(w.to(m.weight.dtype))
                    if m.bias is not None:
                        if name.endswith(".gate_up"):
                            m.bias.fill_(self.dca_gate_init_bias)
                        else:
                            m.bias.zero_()

    def _build_early_bank(
        self, early_states: list[torch.Tensor], valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = early_states[0].shape
        H = self.cfg.n_heads
        Dh = D // H
        mask_f = valid_mask.unsqueeze(-1).to(early_states[0].dtype)
        normed = [self.dca_early_norms[i](s) * mask_f for i, s in enumerate(early_states)]
        bank_flat = torch.stack(normed, dim=2)  # (B, T, M, D)
        k_early = self.dca_early_k_proj(bank_flat).view(B, T, self.dca_num_early, H, self.dca_d_qk_head)
        k_early = self.dca_early_k_norm(k_early)
        bank_heads = bank_flat.view(B, T, self.dca_num_early, H, Dh)
        return bank_heads, k_early

    def encode_from_feats_with_aux(
        self, feats: torch.Tensor, mel_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run DCA encoder and also return `(x_pre_norm, h_early_bank, k_early)` for optional looping."""
        x, enc_lens = self.stem(feats, mel_lens)
        valid_mask = _length_mask(enc_lens, x.size(1))
        early_states: list[torch.Tensor] = [x]
        h_early_bank: torch.Tensor | None = None
        k_early: torch.Tensor | None = None

        for l_idx, blk in enumerate(self.blocks):
            if self.cfg.grad_checkpoint and self.training:
                x = checkpoint(blk, x, valid_mask, use_reentrant=False)
            else:
                x = blk(x, valid_mask)

            if l_idx in (0, 1):
                early_states.append(x)
                if l_idx == 1:
                    h_early_bank, k_early = self._build_early_bank(early_states, valid_mask)

            if l_idx >= self.dca_start_layer:
                assert h_early_bank is not None and k_early is not None
                bridge = self.dca_bridges[l_idx - self.dca_start_layer]
                if self.cfg.grad_checkpoint and self.training:
                    x = checkpoint(bridge, x, h_early_bank, k_early, valid_mask, use_reentrant=False)
                else:
                    x = bridge(x, h_early_bank, k_early, valid_mask)

        assert h_early_bank is not None and k_early is not None
        x_pre_norm = x
        enc = self.enc_norm(x_pre_norm) * valid_mask.unsqueeze(-1).to(x_pre_norm.dtype)
        return enc, enc_lens, valid_mask, x_pre_norm, h_early_bank, k_early

    def encode_from_feats(
        self, feats: torch.Tensor, mel_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc, enc_lens, valid_mask, _, _, _ = self.encode_from_feats_with_aux(feats, mel_lens)
        return enc, enc_lens, valid_mask

    @torch.no_grad()
    def apply_extra_loop_pass(
        self,
        x_pre_norm: torch.Tensor,
        h_early_bank: torch.Tensor,
        k_early: torch.Tensor,
        valid_mask: torch.Tensor,
        loop_layers: tuple[int, ...] = (6, 7),
    ) -> torch.Tensor:
        """Run 1 extra pass of final 2 encoder blocks `[L-2, L-1]` (+ their DCA bridges) + `enc_norm`."""
        x = x_pre_norm
        for l_idx in loop_layers:
            x = self.blocks[l_idx](x, valid_mask)
            if l_idx >= self.dca_start_layer:
                x = self.dca_bridges[l_idx - self.dca_start_layer](x, h_early_bank, k_early, valid_mask)
        return self.enc_norm(x) * valid_mask.unsqueeze(-1).to(x.dtype)

    def split_optimizer_params(
        self,
    ) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        """Keep `muon_params` 100% identical to base `5w_v3_scratch`; route lightweight DCA params to AdamW."""
        muon_params, adamw_params, sparse_engram_params = super().split_optimizer_params()
        # `super().split_optimizer_params()` already puts non-`blocks.` params in `adamw_params`
        return muon_params, adamw_params, sparse_engram_params


@torch.no_grad()
def compute_batch_ctc_entropies(
    model: FastConformerV3DCAASR,
    enc: torch.Tensor,
    enc_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(ctc_logits, per_utt_mean_frame_entropy)` over valid frames only."""
    ctc_logits = model.ctc_head(enc)
    log_p = F.log_softmax(ctc_logits.float(), dim=-1)
    p = log_p.exp()
    h_frame = -(p * log_p).sum(dim=-1)  # (B, T)
    B = enc.size(0)
    ent = torch.empty((B,), dtype=torch.float32, device=enc.device)
    for b in range(B):
        tb = max(1, int(enc_lens[b].item()))
        ent[b] = h_frame[b, :tb].mean()
    return ctc_logits, ent


@torch.no_grad()
def calibrate_loop_entropy_threshold(
    model: FastConformerV3DCAASR,
    val_clean_loader: DataLoader,
    device: torch.device,
    top_frac: float = 0.25,
) -> tuple[float, dict]:
    """Lock CTC entropy threshold `tau_H` strictly on `val_clean` so top `top_frac` trigger looping."""
    model.eval()
    ents: list[float] = []
    for wav, wav_lens, _, _, _, _ in val_clean_loader:
        wav = wav.to(device, non_blocking=True)
        wl = wav_lens.to(device, non_blocking=True)
        enc, el, _ = model.encode(wav, wl, apply_specaug=False)
        _, batch_ent = compute_batch_ctc_entropies(model, enc, el)
        ents.extend(batch_ent.cpu().tolist())
    arr = np.asarray(ents, dtype=np.float64)
    tau = float(np.quantile(arr, 1.0 - float(top_frac)))
    info = {
        "n_val_clean_clips": len(ents),
        "target_top_frac": float(top_frac),
        "tau_H": round(tau, 6),
        "val_clean_ent_mean": round(float(arr.mean()), 6),
        "val_clean_ent_median": round(float(np.median(arr)), 6),
        "val_clean_ent_p75": round(float(np.quantile(arr, 0.75)), 6),
        "val_clean_ent_p90": round(float(np.quantile(arr, 0.90)), 6),
        "val_clean_actual_routed_frac": round(float((arr >= tau).mean()), 4),
    }
    return tau, info


@torch.no_grad()
def evaluate_v3_dca_loop(
    model: FastConformerV3DCAASR,
    loader: DataLoader,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    tau_H: float,
    loop_layers: tuple[int, ...] = (6, 7),
) -> tuple[dict, list[dict]]:
    """Evaluate Confidence-Gated Encoder Looping: 1 extra pass of `[L-2, L-1]` ONLY when `H_utt >= tau_H`."""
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
    n_total = 0
    n_looped = 0
    ent_all: list[float] = []

    for wav, wav_lens, _, ctc_tgt, tgt_lens, raw_texts in loader:
        wav = wav.to(device, non_blocking=True)
        wav_lens_d = wav_lens.to(device, non_blocking=True)
        ctc_tgt_d = ctc_tgt.to(device, non_blocking=True)
        tgt_lens_l = tgt_lens.long().to(device, non_blocking=True)

        feats, mel_lens = model.frontend(wav, wav_lens_d, apply_specaug=False)
        enc, enc_lens, valid_mask, x_pre, bank, k_early = model.encode_from_feats_with_aux(feats, mel_lens)
        _, ent = compute_batch_ctc_entropies(model, enc, enc_lens)

        routed = ent >= float(tau_H)
        n_total += int(enc.size(0))
        n_looped += int(routed.sum().item())
        ent_all.extend(ent.cpu().tolist())

        if routed.any():
            idx = routed.nonzero(as_tuple=False).squeeze(-1)
            enc_loop_sub = model.apply_extra_loop_pass(
                x_pre[idx], bank[idx], k_early[idx], valid_mask[idx], loop_layers=loop_layers
            )
            enc = enc.clone()
            enc[idx] = enc_loop_sub

        ctc_logits = model.ctc_head(enc)
        lp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
        lvec = F.ctc_loss(lp, ctc_tgt_d, enc_lens, tgt_lens_l, blank=0, reduction="none", zero_infinity=True)
        per_tok = (lvec / tgt_lens_l.float().clamp_min(1.0)).cpu().tolist()

        dec_ctc = ctc_greedy_decode(ctc_logits, enc_lens, sp, blank_id=0)
        dec_txt, dstats = model.decode_greedy(enc, enc_lens, sp, max_sym_per_frame=5)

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
    sum_dec["loop_stats"] = {
        "tau_H": round(float(tau_H), 6),
        "loop_layers": list(loop_layers),
        "n_clips": n_total,
        "n_looped": n_looped,
        "routed_pct": round(100.0 * n_looped / max(1, n_total), 2),
        "mean_entropy": round(float(np.mean(ent_all)), 6) if ent_all else 0.0,
    }
    sum_dec["decode_stats"] = {
        "total_frames": tot_frames,
        "frames_evaluated": frames_evaluated,
        "frames_eval_ratio": round(frames_evaluated / max(1, tot_frames), 4),
        "joint_evals": joint_evals,
        "joint_evals_per_frame": round(joint_evals / max(1, tot_frames), 4),
        "emitted_tokens": emitted_tokens,
        "dur_hist": dur_hist_acc or [],
    }
    return sum_dec, utts_dec


@torch.no_grad()
def benchmark_cpu_decode_latency_loop(
    folded_cpu: FastConformerV3DCAASR,
    val_ds: Gate41ADataset,
    sp: spm.SentencePieceProcessor,
    tau_H: float,
    n_clips: int = 50,
    warmup_clips: int = 3,
    num_threads: int = 4,
    loop_layers: tuple[int, ...] = (6, 7),
) -> dict:
    """Measure real B=1 CPU encode + confidence-gated loop + greedy decode latency."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(int(num_threads))
    folded_cpu.eval()
    n_use = min(int(n_clips), len(val_ds))
    n_warm = min(int(warmup_clips), n_use)

    wavs = []
    audio_secs = []
    for i in range(n_use):
        w = read_wav_fast(val_ds.items[i][0])
        wavs.append(torch.from_numpy(w).unsqueeze(0))
        audio_secs.append(len(w) / float(SAMPLE_RATE))

    for i in range(n_warm):
        wl = torch.tensor([wavs[i].size(1)], dtype=torch.long)
        feats, ml = folded_cpu.frontend(wavs[i], wl, apply_specaug=False)
        enc, el, vm, x_pre, bank, ke = folded_cpu.encode_from_feats_with_aux(feats, ml)
        _, ent = compute_batch_ctc_entropies(folded_cpu, enc, el)
        if float(ent[0].item()) >= tau_H:
            enc = folded_cpu.apply_extra_loop_pass(x_pre, bank, ke, vm, loop_layers=loop_layers)
        _ = folded_cpu.decode_greedy(enc, el, sp, max_sym_per_frame=5)

    enc_ms_list = []
    dec_ms_list = []
    n_looped = 0
    tot_frames = 0
    frames_eval = 0
    joint_evals = 0

    for i in range(n_use):
        wl = torch.tensor([wavs[i].size(1)], dtype=torch.long)
        t0 = time.perf_counter()
        feats, ml = folded_cpu.frontend(wavs[i], wl, apply_specaug=False)
        enc, el, vm, x_pre, bank, ke = folded_cpu.encode_from_feats_with_aux(feats, ml)
        _, ent = compute_batch_ctc_entropies(folded_cpu, enc, el)
        if float(ent[0].item()) >= tau_H:
            n_looped += 1
            enc = folded_cpu.apply_extra_loop_pass(x_pre, bank, ke, vm, loop_layers=loop_layers)
        t1 = time.perf_counter()
        _, st = folded_cpu.decode_greedy(enc, el, sp, max_sym_per_frame=5)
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

    return {
        "n_clips": n_use,
        "warmup_clips": n_warm,
        "num_threads": int(num_threads),
        "cpu_model": platform.processor(),
        "tau_H": round(float(tau_H), 6),
        "n_looped": n_looped,
        "routed_pct": round(100.0 * n_looped / max(1, n_use), 2),
        "total_audio_sec": round(tot_audio_sec, 2),
        "mean_clip_sec": round(tot_audio_sec / max(1, n_use), 3),
        "encode_plus_gate_loop_ms_per_clip": round(enc_ms_sum / max(1, n_use), 2),
        "decode_ms_per_clip": round(dec_ms_sum / max(1, n_use), 2),
        "total_ms_per_clip": round(tot_ms_sum / max(1, n_use), 2),
        "median_total_ms_per_clip": round(float(statistics.median([a + b for a, b in zip(enc_ms_list, dec_ms_list)])), 2),
        "xrt": round(tot_audio_sec / max(1e-6, tot_wall_sec), 2),
        "rtf": round(tot_wall_sec / max(1e-6, tot_audio_sec), 5),
        "frames_eval_ratio": round(frames_eval / max(1, tot_frames), 4),
        "joint_evals_per_frame": round(joint_evals / max(1, tot_frames), 4),
    }
