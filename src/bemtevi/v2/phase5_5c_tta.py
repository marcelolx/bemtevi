"""Phase 5 — Gate 5C.2: AdaJEPA / Unsupervised Online Test-Time Speaker & Room Adaptation (TTA)
on Production 97.9M bemtevi v2 FP32 Checkpoint (`stage3_rl.pt`).

Strict Anti-Leakage Protocol:
  1. Verifies SHA-256 of `phase5/gate5c_prereg.json` before any GPU run.
  2. Tunes TTA method (`tta_ctc_ent_div` vs `tta_adajepa_consist`), steps (`1` vs `3`), and LR (`5e-4` vs `2e-3`)
     strictly on `val_clean` (385) + `val_spk` (385), plus a persistent-room 10-clip streaming control
     (`val_spk_session10`, 385 clips).
  3. Automatically locks ONE single `val` winner under the pre-registered selection rule.
  4. Evaluates ONLY the single locked `val` winner vs `tta_none` on blind `cv_test_clean` (300),
     `cv_test_spk` (300), and `fleurs_test_spk` (909) with 10,000-resample paired cluster bootstraps,
     blank-collapse rate audit, peak VRAM, and exact ms/clip latency overhead.

GTX 1650 Safety:
  - Pure FP32, `torch.cuda.set_per_process_memory_fraction(0.78, device=0)` (< 3.2 GB hard cap).
  - Adapts ONLY encoder RMSNorm weights + G6 attention gate biases (52,352 params = 0.053% of 97.9M)
    with gradient checkpointing enabled during TTA backward passes (< 2.6 GB VRAM).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F

from bemtevi.runtime import SAMPLE_RATE, split_audio_at_pauses
from bemtevi.v2.augment_v2 import _colored_noise_eval
from bemtevi.v2.eval_blind_v2 import load_split_waveforms
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, paired_cluster_bootstrap_v2
from bemtevi.v2.model_v2 import FastConformerV2ASR, V2Config
from bemtevi.v2.run_gate41a import read_wav_fast
from bemtevi.v2.tokenizer import repo_root


def verify_prereg_sha256(prereg_path: Path, sha_path: Path) -> tuple[dict, str]:
    assert prereg_path.exists(), f"Missing prereg: {prereg_path}"
    assert sha_path.exists(), f"Missing sha lock: {sha_path}"
    raw = prereg_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    expected = sha_path.read_text(encoding="utf-8").strip().split()[0].lower()
    assert actual == expected, f"Prereg SHA-256 mismatch: actual={actual} expected={expected}"
    return json.loads(raw.decode("utf-8")), actual


def log_cosh_safe(x: torch.Tensor) -> torch.Tensor:
    """ReJEPA overflow-safe log-cosh: |x| + softplus(-2|x|) - log(2)."""
    ax = x.abs()
    return ax + F.softplus(-2.0 * ax) - math.log(2.0)


def load_session10_waveforms(
    jsonl_path: Path,
    data_dir: Path,
    session_size: int = 10,
    session_seed: int = 54321,
) -> tuple[list[np.ndarray], list[str], float]:
    """Build persistent speaker/room 10-clip sessions using the exact speaker_eval acoustic family.

    Within each 10-clip session, the loudspeaker EQ (hp, lp, tilt), room RIR (rt60, wet, taps),
    noise color, SNR, and output gain stay FIXED across all 10 utterances, while each clip gets
    an independent noise waveform realization of that same room.
    """
    wavs: list[np.ndarray] = []
    refs: list[str] = []
    tot_sec = 0.0

    session_cache: dict[int, dict] = {}

    def _get_session_profile(sid: int) -> dict:
        if sid in session_cache:
            return session_cache[sid]
        rng = np.random.default_rng(session_seed + sid * 9973)
        hp = float(rng.uniform(100.0, 450.0))
        lp = float(rng.uniform(3200.0, 6800.0))
        tilt_db = float(rng.uniform(-3.0, 3.0))
        rt60 = float(rng.uniform(0.10, 0.45))
        rir_len = int(SAMPLE_RATE * min(0.32, rt60))
        t = np.arange(rir_len, dtype=np.float32) / float(SAMPLE_RATE)
        decay = np.exp(-6.907755 * t / max(0.05, rt60)).astype(np.float32)
        tail = rng.standard_normal(rir_len).astype(np.float32) * decay
        tail = np.convolve(tail, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
        tail_norm = float(np.sqrt(np.sum(tail * tail) + 1e-12))
        wet = float(rng.uniform(0.15, 0.45))
        rir = tail * (wet / tail_norm)
        rir[0] += 1.0
        for _ in range(int(rng.integers(2, 5))):
            d = int(rng.uniform(0.005, 0.035) * SAMPLE_RATE)
            if d < rir_len:
                rir[d] += float(rng.uniform(-0.35, 0.35))
        color = ("pink", "brown", "white")[int(rng.integers(0, 3))]
        snr_db = float(rng.uniform(16.0, 22.0))
        gain = float(10.0 ** (rng.uniform(-6.0, -1.0) / 20.0))
        prof = {
            "hp": hp,
            "lp": lp,
            "tilt_db": tilt_db,
            "rir": rir,
            "color": color,
            "snr_db": snr_db,
            "gain": gain,
        }
        session_cache[sid] = prof
        return prof

    with jsonl_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            w = read_wav_fast(str(data_dir / r["audio"]))
            prof = _get_session_profile(idx // session_size)
            clip_rng = np.random.default_rng(session_seed * 3 + idx * 7919)

            # 1. Fixed session loudspeaker EQ
            n = len(w)
            n_fft = 1 << (n - 1).bit_length()
            spec = np.fft.rfft(w, n=n_fft)
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / SAMPLE_RATE).astype(np.float32)
            hp_resp = 1.0 / np.sqrt(1.0 + (prof["hp"] / np.maximum(freqs, 1.0)) ** 4)
            lp_resp = 1.0 / np.sqrt(1.0 + (freqs / prof["lp"]) ** 4)
            norm_f = np.log2(np.maximum(freqs, 100.0) / 1000.0)
            tilt = 10.0 ** (prof["tilt_db"] * np.clip(norm_f, -2.5, 2.5) / 40.0)
            out = np.fft.irfft(spec * (hp_resp * lp_resp * tilt).astype(np.float32), n=n_fft)[:n]
            out = out * (float(np.sqrt(np.mean(w * w) + 1e-10)) / float(np.sqrt(np.mean(out * out) + 1e-10)))

            # 2. Fixed session room RIR
            rir = prof["rir"]
            n_fft_r = 1 << (len(out) + len(rir) - 1).bit_length()
            rev = np.fft.irfft(np.fft.rfft(out, n=n_fft_r) * np.fft.rfft(rir, n=n_fft_r), n=n_fft_r)[: len(out)]
            out = rev * (float(np.sqrt(np.mean(out * out) + 1e-10)) / float(np.sqrt(np.mean(rev * rev) + 1e-10)))

            # 3. Fixed session noise color & SNR with per-clip noise draw
            noise = _colored_noise_eval(len(out), prof["color"], clip_rng)
            rms_sig = float(np.sqrt(np.mean(out * out) + 1e-10))
            rms_noi = float(np.sqrt(np.mean(noise * noise) + 1e-10))
            scale = (rms_sig / rms_noi) / (10.0 ** (prof["snr_db"] / 20.0))
            out = np.clip((out + noise * scale) * prof["gain"], -1.0, 1.0).astype(np.float32)

            wavs.append(np.ascontiguousarray(out, dtype=np.float32))
            refs.append(r["text"])
            tot_sec += len(out) / float(SAMPLE_RATE)
    return wavs, refs, tot_sec


def select_adapt_params(model: FastConformerV2ASR) -> list[tuple[str, nn.Parameter]]:
    """Freeze entire 97.9M model except encoder RMSNorm weights + G6 attention gate biases (52,352 params)."""
    for p in model.parameters():
        p.requires_grad_(False)
    selected: list[tuple[str, nn.Parameter]] = []
    for name, p in model.named_parameters():
        is_enc = name.startswith(("stem.out_norm", "blocks.", "enc_norm"))
        is_norm_or_g6 = (
            ".norm" in name
            or "enc_norm" in name
            or "final_norm" in name
            or "q_norm" in name
            or "k_norm" in name
            or "post_norm" in name
            or "out_norm" in name
            or name.endswith(".g_proj.bias")
        )
        if is_enc and is_norm_or_g6:
            p.requires_grad_(True)
            selected.append((name, p))
    return selected


def encode_with_checkpoint(
    model: FastConformerV2ASR,
    feats: torch.Tensor,
    mel_lens: torch.Tensor,
    use_ckpt: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward encoder with gradient checkpointing even while model.eval() keeps dropout off."""
    from bemtevi.train.blocks import _length_mask
    from torch.utils.checkpoint import checkpoint

    x, enc_lens = model.stem(feats, mel_lens)
    valid_mask = _length_mask(enc_lens, x.size(1))
    for blk in model.blocks:
        if use_ckpt and torch.is_grad_enabled():
            x = checkpoint(blk, x, valid_mask, use_reentrant=False)
        else:
            x = blk(x, valid_mask)
    x = model.enc_norm(x) * valid_mask.unsqueeze(-1).to(x.dtype)
    return x, enc_lens, valid_mask


def make_adajepa_masked_mel(
    feats: torch.Tensor,
    mel_lens: torch.Tensor,
    mask_ratio: float,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a masked + mildly jittered mel view and return its 8x-frame mask indicator."""
    B, T_mel, F_bins = feats.shape
    L = int(mel_lens[0].item())
    feats_aug = feats.clone()
    time_mask_mel = torch.zeros((B, T_mel), dtype=torch.bool, device=feats.device)

    if L > 16:
        # Mild additive Gaussian acoustic jitter on valid frames
        noise = torch.randn((B, L, F_bins), generator=gen, device="cpu", dtype=torch.float32).to(feats.device)
        feats_aug[:, :L, :] = feats_aug[:, :L, :] + 0.05 * noise

        # Contiguous time span masking (~mask_ratio of valid frames)
        target_mask_frames = max(4, int(round(L * mask_ratio)))
        span_w = max(4, min(24, target_mask_frames // 3))
        n_spans = max(2, int(math.ceil(target_mask_frames / max(1, span_w))))
        for _ in range(n_spans):
            if L - span_w <= 0:
                break
            t0 = int(torch.randint(0, L - span_w + 1, (1,), generator=gen, device="cpu").item())
            feats_aug[:, t0 : t0 + span_w, :] = 0.0
            time_mask_mel[:, t0 : t0 + span_w] = True

        # 1 narrow frequency mask (width 6..10 mel bins)
        fw = int(torch.randint(6, 11, (1,), generator=gen, device="cpu").item())
        f0 = int(torch.randint(0, F_bins - fw + 1, (1,), generator=gen, device="cpu").item())
        feats_aug[:, :L, f0 : f0 + fw] = 0.0

    # Downsample time_mask_mel by 8x to match encoder frames
    t_enc = (((L + 1) // 2 + 1) // 2 + 1) // 2
    t_mask_8x = torch.zeros((B, max(1, t_enc)), dtype=torch.bool, device=feats.device)
    for t in range(t_enc):
        s0 = min(L - 1, t * 8)
        s1 = min(L, (t + 1) * 8)
        if s1 > s0 and time_mask_mel[0, s0:s1].any():
            t_mask_8x[0, t] = True
    return feats_aug, t_mask_8x


class ProductionTTARunner:
    def __init__(
        self,
        ckpt_path: Path,
        tok_path: Path,
        device: torch.device,
        tta_cfg: dict,
    ) -> None:
        self.device = device
        self.tta_cfg = tta_cfg
        self.sp = spm.SentencePieceProcessor(model_file=str(tok_path))

        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        self.cfg = V2Config(**ck["cfg"])
        self.model = FastConformerV2ASR(self.cfg).to(device).eval()
        self.model.load_state_dict(ck["state_dict"], strict=True)

        self.named_adapt = select_adapt_params(self.model)
        self.adapt_params = [p for _, p in self.named_adapt]
        self.base_tensors = [p.detach().clone() for p in self.adapt_params]
        self.n_adapt_params = sum(p.numel() for p in self.adapt_params)

    @torch.no_grad()
    def reset_params(self) -> None:
        for p, b in zip(self.adapt_params, self.base_tensors):
            p.copy_(b)

    def _l2_anchor(self) -> torch.Tensor:
        acc = torch.zeros((), device=self.device, dtype=torch.float32)
        for p, b in zip(self.adapt_params, self.base_tensors):
            acc = acc + (p - b).pow(2).sum()
        return acc

    def _adapt_chunk_ctc_ent_div(
        self,
        feats: torch.Tensor,
        mel_lens: torch.Tensor,
        steps: int,
        lr: float,
        opt: torch.optim.Optimizer | None,
    ) -> None:
        lam_div = float(self.tta_cfg["ctc_ent_div_lambda_div"])
        lam_blank = float(self.tta_cfg["ctc_ent_div_lambda_blank"])
        lam_anc = float(self.tta_cfg["l2_anchor_weight"])
        max_gn = float(self.tta_cfg["max_grad_norm"])

        with torch.no_grad():
            enc0, enc_lens, _ = encode_with_checkpoint(self.model, feats, mel_lens, use_ckpt=False)
            T_b = int(enc_lens[0].item())
            if T_b < 2:
                return
            p0_init = F.softmax(self.model.ctc_head(enc0)[0, :T_b], dim=-1)
            p0_blank_ref = p0_init[:, 0].mean().detach()

        local_opt = opt if opt is not None else torch.optim.Adam(self.adapt_params, lr=lr)
        for _ in range(steps):
            local_opt.zero_grad(set_to_none=True)
            enc, enc_lens, _ = encode_with_checkpoint(self.model, feats, mel_lens, use_ckpt=True)
            T_b = int(enc_lens[0].item())
            logits = self.model.ctc_head(enc)[0, :T_b]
            log_p = F.log_softmax(logits.float(), dim=-1)
            p = log_p.exp()

            # Non-blank weighted frame entropy minimization
            H_t = -(p * log_p).sum(dim=-1)
            nb_w = (1.0 - p[:, 0]).detach()
            nb_mask = nb_w > 0.10
            if nb_mask.any():
                l_ent = (H_t[nb_mask] * nb_w[nb_mask]).sum() / nb_w[nb_mask].sum().clamp_min(1e-6)
            else:
                l_ent = H_t.mean()

            # Marginal token diversity guard (anti-collapse)
            p_bar = p.mean(dim=0)
            h_bar = -(p_bar * p_bar.clamp_min(1e-8).log()).sum()

            # Blank-mass conservation + L2 trust region
            l_blank = (p[:, 0].mean() - p0_blank_ref).pow(2)
            loss = l_ent - lam_div * h_bar + lam_blank * l_blank + lam_anc * self._l2_anchor()

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.adapt_params, max_gn)
                local_opt.step()

    def _adapt_chunk_adajepa(
        self,
        feats: torch.Tensor,
        mel_lens: torch.Tensor,
        steps: int,
        lr: float,
        clip_idx: int,
        opt: torch.optim.Optimizer | None,
    ) -> None:
        mask_ratio = float(self.tta_cfg["adajepa_mask_ratio"])
        alpha_ctc = float(self.tta_cfg["adajepa_alpha_ctc"])
        lam_anc = float(self.tta_cfg["l2_anchor_weight"])
        max_gn = float(self.tta_cfg["max_grad_norm"])

        with torch.no_grad():
            enc_clean, enc_lens, _ = encode_with_checkpoint(self.model, feats, mel_lens, use_ckpt=False)
            T_b = int(enc_lens[0].item())
            if T_b < 4:
                return
            D = enc_clean.size(-1)
            target_h = F.layer_norm(enc_clean[:, :T_b].float(), (D,)).detach()
            p_clean = F.softmax(self.model.ctc_head(enc_clean)[:, :T_b].float(), dim=-1).detach()
            p0_blank_ref = p_clean[..., 0].mean().detach()

        local_opt = opt if opt is not None else torch.optim.Adam(self.adapt_params, lr=lr)
        for st in range(steps):
            local_opt.zero_grad(set_to_none=True)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(202605 + clip_idx * 97 + st * 13)
            feats_aug, t_mask_8x = make_adajepa_masked_mel(feats, mel_lens, mask_ratio=mask_ratio, gen=gen)

            enc_stu, _, _ = encode_with_checkpoint(self.model, feats_aug, mel_lens, use_ckpt=True)
            pred_h = F.layer_norm(enc_stu[:, :T_b].float(), (D,))

            # AdaJEPA overflow-safe log-cosh latent self-consistency (2x weight on masked frames)
            lc = log_cosh_safe(pred_h - target_h).mean(dim=-1)  # (1, T_b)
            w_t = torch.where(t_mask_8x[:, :T_b], torch.full_like(lc, 2.0), torch.ones_like(lc))
            l_jepa = (lc * w_t).sum() / w_t.sum().clamp_min(1.0)

            # Non-blank CTC self-consistency + blank-mass conservation
            logits_stu = self.model.ctc_head(enc_stu)[:, :T_b].float()
            log_p_stu = F.log_softmax(logits_stu, dim=-1)
            p_stu = log_p_stu.exp()
            kl_t = (p_clean * (p_clean.clamp_min(1e-8).log() - log_p_stu)).sum(dim=-1)
            nb_w = (1.0 - p_clean[..., 0]).clamp_min(0.05)
            l_ctc = (kl_t * nb_w).sum() / nb_w.sum().clamp_min(1e-6)
            l_blank = (p_stu[..., 0].mean() - p0_blank_ref).pow(2)

            loss = l_jepa + alpha_ctc * l_ctc + 1.0 * l_blank + lam_anc * self._l2_anchor()
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.adapt_params, max_gn)
                local_opt.step()

    def evaluate_split(
        self,
        wavs: list[np.ndarray],
        refs: list[str],
        arm: str,
        steps: int = 0,
        lr: float = 0.0,
        mode: str = "episodic",
        session_size: int = 10,
        baseline_hyps: list[str] | None = None,
    ) -> tuple[dict, list[dict], list[str]]:
        assert arm in ("tta_none", "tta_ctc_ent_div", "tta_adajepa_consist")
        assert mode in ("episodic", "streaming_session10")

        self.reset_params()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        hyps: list[str] = []
        tot_audio_sec = sum(len(w) for w in wavs) / float(SAMPLE_RATE)
        stream_opt: torch.optim.Optimizer | None = None

        t0 = time.perf_counter()
        for idx, wav in enumerate(wavs):
            if arm != "tta_none":
                if mode == "episodic":
                    self.reset_params()
                    stream_opt = None
                else:
                    if idx % session_size == 0:
                        self.reset_params()
                        stream_opt = torch.optim.Adam(self.adapt_params, lr=lr)

            chunks = split_audio_at_pauses(wav, SAMPLE_RATE, min_chunk_sec=8.0, max_chunk_sec=20.0)
            parts: list[str] = []
            for c_i, (_, _, seg) in enumerate(chunks):
                if len(seg) < 400:
                    seg = np.pad(seg, (0, 400 - len(seg)))
                wav_t = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0).to(self.device)
                wav_len_t = torch.tensor([len(seg)], dtype=torch.long, device=self.device)
                with torch.no_grad():
                    feats, mel_lens = self.model.frontend(wav_t, wav_len_t, apply_specaug=False)

                if arm == "tta_ctc_ent_div" and steps > 0:
                    self._adapt_chunk_ctc_ent_div(feats, mel_lens, steps=steps, lr=lr, opt=stream_opt)
                elif arm == "tta_adajepa_consist" and steps > 0:
                    self._adapt_chunk_adajepa(
                        feats, mel_lens, steps=steps, lr=lr, clip_idx=idx * 17 + c_i, opt=stream_opt
                    )

                with torch.no_grad():
                    enc, enc_lens, _ = encode_with_checkpoint(self.model, feats, mel_lens, use_ckpt=False)
                    txt = self.model.decode_rnnt_greedy(enc, enc_lens, self.sp, max_sym_per_frame=5)[0]
                if txt:
                    parts.append(txt)
            hyps.append(" ".join(parts).strip())

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall_sec = time.perf_counter() - t0
        peak_vram = round(torch.cuda.max_memory_reserved(self.device) / (1024**2), 1) if self.device.type == "cuda" else 0.0

        summary, utts = compute_v2_utterance_stats(refs, hyps)
        summary["wall_sec"] = round(wall_sec, 2)
        summary["ms_per_clip"] = round(1000.0 * wall_sec / max(1, len(wavs)), 2)
        summary["xrt_gpu"] = round(tot_audio_sec / max(1e-6, wall_sec), 2)
        summary["peak_vram_reserved_mib"] = peak_vram

        # Blank-collapse audit
        n_empty = sum(1 for h in hyps if len(h.strip()) == 0)
        if baseline_hyps is not None:
            n_base_nonempty = sum(1 for b in baseline_hyps if len(b.strip()) > 0)
            n_collapsed = sum(
                1 for b, h in zip(baseline_hyps, hyps) if len(b.strip()) > 0 and len(h.strip()) == 0
            )
            collapse_rate = 100.0 * n_collapsed / max(1, n_base_nonempty)
        else:
            n_collapsed = 0
            collapse_rate = 0.0
        summary["empty_hyps"] = n_empty
        summary["blank_collapse_clips"] = n_collapsed
        summary["blank_collapse_rate_pct"] = round(collapse_rate, 3)

        self.reset_params()
        return summary, utts, hyps


def main() -> None:
    root = repo_root()
    ap = argparse.ArgumentParser(description="Gate 5C.2: AdaJEPA / Unsupervised Online TTA on 97.9M bemtevi v2")
    ap.add_argument("--prereg", type=Path, default=root / "phase5" / "gate5c_prereg.json")
    ap.add_argument("--prereg-sha", type=Path, default=root / "phase5" / "gate5c_prereg.sha256")
    ap.add_argument("--out-dir", type=Path, default=root / "phase5" / "results_5c")
    ap.add_argument("--skip-blind", action="store_true")
    args = ap.parse_args()

    prereg, sha = verify_prereg_sha256(args.prereg, args.prereg_sha)
    print(f"[5C.2 PREREG VERIFIED] SHA-256 = {sha}", flush=True)
    cfg_5c2 = prereg["subgate_5c2_adajepa_tta"]
    grid = cfg_5c2["val_sweep_grid"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(prereg["hardware"]["cuda_memory_fraction"]), device=0)
        print(f"[CUDA] {torch.cuda.get_device_name(0)} | mem_frac={prereg['hardware']['cuda_memory_fraction']}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = root / "data"

    runner = ProductionTTARunner(
        ckpt_path=root / cfg_5c2["checkpoint"],
        tok_path=root / cfg_5c2["tokenizer"],
        device=device,
        tta_cfg=grid,
    )
    print(
        f"[5C.2 MODEL] stage3_rl.pt loaded | adapt_params={runner.n_adapt_params:,} "
        f"({100.0 * runner.n_adapt_params / sum(p.numel() for p in runner.model.parameters()):.3f}%)",
        flush=True,
    )

    # 1. Load validation splits ONLY (strict anti-leakage!)
    val_clean_wavs, val_clean_refs, _ = load_split_waveforms(data_dir / "val.jsonl", data_dir, speaker_seed=None)
    val_spk_wavs, val_spk_refs, _ = load_split_waveforms(data_dir / "val.jsonl", data_dir, speaker_seed=12345)
    val_s10_wavs, val_s10_refs, _ = load_session10_waveforms(
        data_dir / "val.jsonl", data_dir, session_size=10, session_seed=54321
    )

    # Warmup GPU once on 1 clip
    _ = runner.evaluate_split(val_clean_wavs[:1], val_clean_refs[:1], arm="tta_none")

    val_sweep_path = args.out_dir / "tta_val_sweep.json"
    val_results: dict = {
        "prereg_sha256": sha,
        "adapt_params": runner.n_adapt_params,
        "episodic_val": {},
        "session10_control": {},
        "locked_winner": None,
    }

    # 2. Baseline tta_none on val_clean & val_spk
    print("\n=== 5C.2 VALIDATION SWEEP (STRICTLY val_clean + val_spk, ZERO BLIND ACCESS) ===", flush=True)
    base_clean_sum, base_clean_utts, base_clean_hyps = runner.evaluate_split(
        val_clean_wavs, val_clean_refs, arm="tta_none"
    )
    base_spk_sum, base_spk_utts, base_spk_hyps = runner.evaluate_split(
        val_spk_wavs, val_spk_refs, arm="tta_none"
    )
    val_results["episodic_val"]["tta_none"] = {
        "arm": "tta_none",
        "steps": 0,
        "lr": 0.0,
        "val_clean": base_clean_sum,
        "val_spk": base_spk_sum,
    }
    print(
        f"  {'tta_none':32s} | clean={base_clean_sum['norm_wer_pct']:5.2f}% ({base_clean_sum['ms_per_clip']:5.1f}ms) | "
        f"spk={base_spk_sum['norm_wer_pct']:5.2f}% ({base_spk_sum['ms_per_clip']:5.1f}ms) | vram={base_spk_sum['peak_vram_reserved_mib']:.0f}MiB",
        flush=True,
    )

    # 3. Sweep all episodic TTA configs on val_clean + val_spk
    val_candidates = []
    for arm in ("tta_ctc_ent_div", "tta_adajepa_consist"):
        for steps in grid["steps"]:
            for lr in grid["lrs"]:
                cid = f"{arm}_st{steps}_lr{lr:g}"
                c_sum, c_utts, _ = runner.evaluate_split(
                    val_clean_wavs,
                    val_clean_refs,
                    arm=arm,
                    steps=int(steps),
                    lr=float(lr),
                    mode="episodic",
                    baseline_hyps=base_clean_hyps,
                )
                s_sum, s_utts, _ = runner.evaluate_split(
                    val_spk_wavs,
                    val_spk_refs,
                    arm=arm,
                    steps=int(steps),
                    lr=float(lr),
                    mode="episodic",
                    baseline_hyps=base_spk_hyps,
                )
                bt_c = paired_cluster_bootstrap_v2(base_clean_utts, c_utts, metric="wer", n_boot=10000, seed=2026)
                bt_s = paired_cluster_bootstrap_v2(base_spk_utts, s_utts, metric="wer", n_boot=10000, seed=2026)
                rec = {
                    "config_id": cid,
                    "arm": arm,
                    "steps": int(steps),
                    "lr": float(lr),
                    "mode": "episodic",
                    "val_clean": c_sum,
                    "val_spk": s_sum,
                    "delta_val_clean_wer_pp": round(c_sum["norm_wer_pct"] - base_clean_sum["norm_wer_pct"], 2),
                    "delta_val_spk_wer_pp": round(s_sum["norm_wer_pct"] - base_spk_sum["norm_wer_pct"], 2),
                    "latency_overhead_ms_spk": round(s_sum["ms_per_clip"] - base_spk_sum["ms_per_clip"], 2),
                    "bootstrap_val_clean_wer": bt_c,
                    "bootstrap_val_spk_wer": bt_s,
                }
                val_results["episodic_val"][cid] = rec
                val_candidates.append(rec)
                print(
                    f"  {cid:32s} | clean={c_sum['norm_wer_pct']:5.2f}% ({rec['delta_val_clean_wer_pp']:+5.2f}pp, p={bt_c['p_value_two_sided']:.3f}, col={c_sum['blank_collapse_rate_pct']:.1f}%) | "
                    f"spk={s_sum['norm_wer_pct']:5.2f}% ({rec['delta_val_spk_wer_pp']:+5.2f}pp, p={bt_s['p_value_two_sided']:.3f}, col={s_sum['blank_collapse_rate_pct']:.1f}%) | "
                    f"+{rec['latency_overhead_ms_spk']:.1f}ms/clip | vram={s_sum['peak_vram_reserved_mib']:.0f}MiB",
                    flush=True,
                )

    # 4. Streaming Multi-Utterance 10-Clip Session Control (persistent speaker/room acoustics)
    print("\n=== 5C.2 STREAMING 10-CLIP PERSISTENT-ROOM SESSION CONTROL (val_spk_session10) ===", flush=True)
    s10_base_sum, s10_base_utts, s10_base_hyps = runner.evaluate_split(
        val_s10_wavs, val_s10_refs, arm="tta_none"
    )
    val_results["session10_control"]["tta_none"] = s10_base_sum
    print(
        f"  {'s10_tta_none':34s} | wer={s10_base_sum['norm_wer_pct']:5.2f}% cer={s10_base_sum['norm_cer_pct']:4.2f}% tc={s10_base_sum['tc_wer_pct']:5.2f}%",
        flush=True,
    )

    # Take best episodic val_spk config per TTA arm and compare episodic vs streaming_session10 on val_spk_session10
    for arm in ("tta_ctc_ent_div", "tta_adajepa_consist"):
        arm_cands = [
            c for c in val_candidates
            if c["arm"] == arm
            and c["val_clean"]["blank_collapse_rate_pct"] == 0.0
            and c["val_spk"]["blank_collapse_rate_pct"] == 0.0
        ]
        if not arm_cands:
            arm_cands = [c for c in val_candidates if c["arm"] == arm]
        best_arm = min(arm_cands, key=lambda c: (c["val_spk"]["norm_wer_pct"], c["val_clean"]["norm_wer_pct"]))
        for mode in ("episodic", "streaming_session10"):
            key = f"s10_{arm}_{mode}_st{best_arm['steps']}_lr{best_arm['lr']:g}"
            # For streaming across 10 clips, keep step count=1 if best was 3? No, test exact locked arm hyperparams!
            sm, ut, _ = runner.evaluate_split(
                val_s10_wavs,
                val_s10_refs,
                arm=arm,
                steps=best_arm["steps"],
                lr=best_arm["lr"],
                mode=mode,
                session_size=10,
                baseline_hyps=s10_base_hyps,
            )
            bt = paired_cluster_bootstrap_v2(s10_base_utts, ut, metric="wer", n_boot=10000, seed=2026)
            val_results["session10_control"][key] = {
                "arm": arm,
                "mode": mode,
                "steps": best_arm["steps"],
                "lr": best_arm["lr"],
                "summary": sm,
                "delta_wer_pp": round(sm["norm_wer_pct"] - s10_base_sum["norm_wer_pct"], 2),
                "bootstrap_vs_none": bt,
            }
            print(
                f"  {key:34s} | wer={sm['norm_wer_pct']:5.2f}% ({sm['norm_wer_pct']-s10_base_sum['norm_wer_pct']:+5.2f}pp, p={bt['p_value_two_sided']:.4f}, col={sm['blank_collapse_rate_pct']:.1f}%) | "
                f"cer={sm['norm_cer_pct']:4.2f}% | {sm['ms_per_clip']:.1f}ms/clip",
                flush=True,
            )

    # 5. Lock single validation winner strictly under pre-registered rule
    eligible = [
        c for c in val_candidates
        if c["val_clean"]["blank_collapse_rate_pct"] == 0.0
        and c["val_spk"]["blank_collapse_rate_pct"] == 0.0
        and c["delta_val_clean_wer_pp"] <= 0.15
    ]
    if not eligible:
        eligible = [
            c for c in val_candidates
            if c["val_clean"]["blank_collapse_rate_pct"] == 0.0
            and c["val_spk"]["blank_collapse_rate_pct"] == 0.0
        ]
    if not eligible:
        eligible = val_candidates
    locked = min(eligible, key=lambda c: (c["val_spk"]["norm_wer_pct"], c["val_clean"]["norm_wer_pct"]))
    val_results["locked_winner"] = {
        "config_id": locked["config_id"],
        "arm": locked["arm"],
        "steps": locked["steps"],
        "lr": locked["lr"],
        "mode": "episodic",
        "val_clean_wer_pct": locked["val_clean"]["norm_wer_pct"],
        "val_clean_delta_pp": locked["delta_val_clean_wer_pp"],
        "val_spk_wer_pct": locked["val_spk"]["norm_wer_pct"],
        "val_spk_delta_pp": locked["delta_val_spk_wer_pp"],
        "improved_on_val_spk": bool(locked["delta_val_spk_wer_pp"] < 0.0),
    }
    val_sweep_path.write_text(json.dumps(val_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[LOCKED VAL WINNER] {locked['config_id']} (val_spk delta={locked['delta_val_spk_wer_pp']:+.2f}pp, val_clean delta={locked['delta_val_clean_wer_pp']:+.2f}pp) -> saved {val_sweep_path}", flush=True)

    if args.skip_blind:
        return

    # 6. BLIND VERIFICATION (ONLY the single locked val winner, zero test tuning!)
    print(f"\n=== 5C.2 BLIND VERIFICATION (LOCKED WINNER ONLY: {locked['config_id']}) ===", flush=True)
    blind_out: dict = {
        "prereg_sha256": sha,
        "locked_winner": val_results["locked_winner"],
        "splits": {},
        "pooled_noisy_blind": {},
    }
    blind_utts_none: dict[str, list[dict]] = {}
    blind_utts_tta: dict[str, list[dict]] = {}

    for sp_cfg in cfg_5c2["blind_verification_splits"]:
        sp_name = sp_cfg["name"]
        wavs, refs, tot_sec = load_split_waveforms(
            root / sp_cfg["jsonl"], data_dir, speaker_seed=sp_cfg["speaker_eval_seed"]
        )
        sum_n, utts_n, hyps_n = runner.evaluate_split(wavs, refs, arm="tta_none")
        sum_t, utts_t, hyps_t = runner.evaluate_split(
            wavs,
            refs,
            arm=locked["arm"],
            steps=int(locked["steps"]),
            lr=float(locked["lr"]),
            mode="episodic",
            baseline_hyps=hyps_n,
        )
        bt_wer = paired_cluster_bootstrap_v2(utts_n, utts_t, metric="wer", n_boot=10000, seed=2026)
        bt_cer = paired_cluster_bootstrap_v2(utts_n, utts_t, metric="cer", n_boot=10000, seed=2026)
        bt_tc = paired_cluster_bootstrap_v2(utts_n, utts_t, metric="tc_wer", n_boot=10000, seed=2026)

        blind_utts_none[sp_name] = utts_n
        blind_utts_tta[sp_name] = utts_t
        blind_out["splits"][sp_name] = {
            "n_clips": len(wavs),
            "audio_sec": round(tot_sec, 2),
            "tta_none": sum_n,
            "locked_tta": sum_t,
            "latency_overhead_ms_per_clip": round(sum_t["ms_per_clip"] - sum_n["ms_per_clip"], 2),
            "bootstrap_10k": {
                "norm_wer": bt_wer,
                "norm_cer": bt_cer,
                "tc_wer": bt_tc,
            },
        }
        # Save compact utterance stats for independent CPU audit reproduction!
        (args.out_dir / f"tta_blind_{sp_name}_utts.json").write_text(
            json.dumps({"tta_none": utts_n, "locked_tta": utts_t}, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"  {sp_name:16s} ({len(wavs):3d}) | none={sum_n['norm_wer_pct']:5.2f}% -> TTA={sum_t['norm_wer_pct']:5.2f}% "
            f"(dWER={bt_wer['diff_b_minus_a']:+5.2f}pp CI=[{bt_wer['ci95_lo']:+.2f},{bt_wer['ci95_hi']:+.2f}] p={bt_wer['p_value_two_sided']:.4f}) | "
            f"dCER={bt_cer['diff_b_minus_a']:+5.2f}pp | dTC={bt_tc['diff_b_minus_a']:+5.2f}pp | "
            f"collapse={sum_t['blank_collapse_rate_pct']:.2f}% | +{sum_t['ms_per_clip']-sum_n['ms_per_clip']:.1f}ms/clip | vram={sum_t['peak_vram_reserved_mib']:.0f}MiB",
            flush=True,
        )

    # Pooled noisy blind (cv_test_spk + fleurs_test_spk = 1,209 clips)
    noisy_n = blind_utts_none["cv_test_spk"] + blind_utts_none["fleurs_test_spk"]
    noisy_t = blind_utts_tta["cv_test_spk"] + blind_utts_tta["fleurs_test_spk"]
    blind_out["pooled_noisy_blind"] = {
        "splits": ["cv_test_spk", "fleurs_test_spk"],
        "n_clips": len(noisy_n),
        "norm_wer": paired_cluster_bootstrap_v2(noisy_n, noisy_t, metric="wer", n_boot=10000, seed=2026),
        "norm_cer": paired_cluster_bootstrap_v2(noisy_n, noisy_t, metric="cer", n_boot=10000, seed=2026),
        "tc_wer": paired_cluster_bootstrap_v2(noisy_n, noisy_t, metric="tc_wer", n_boot=10000, seed=2026),
    }

    blind_path = args.out_dir / "tta_blind_results.json"
    blind_path.write_text(json.dumps(blind_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[5C.2 COMPLETE] Saved blind results -> {blind_path}", flush=True)


if __name__ == "__main__":
    main()
