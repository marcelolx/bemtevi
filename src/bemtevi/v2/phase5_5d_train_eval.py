"""Phase 5 — Gate 5D Runner: 5-Arm x 2-Seed Controlled `bemtevi v3` Architecture Gates.

Strictly local GTX 1650 ($0.00 cloud), pure FP32, `per_process_memory_fraction(0.78)` (<3,200 MiB).
Verifies `phase5/gate5d_prereg.json` SHA-256 before launching any GPU run.
Never accesses blind test sets (`data/fleurs_test.jsonl`, `data/cv_test.jsonl`).

Arms (matched active param budget +-3%, identical 40h train_16a_40h.jsonl batches & SpecAug/noise):
  1. `5d_anchor_v2`  : Locked bemtevi v2 41a_g6 anchor (8x 80ms, Full-RoPE + g6 + STU, RNN-T + 0.3 CTC)
  2. `5d_tdt`        : Clean-room Token-and-Duration Transducer (D={0,1,2,3,4})
  3. `5d_stem4x_40ms`: Higher-resolution 4x (40ms) stem + max_seq_len=768 + fold_half_width=62
  4. `5d_swa_nope_g6`: 2:1 Local-SWA-RoPE (R=16, W=33, O(T*W) chunked SDPA) + Global-NoPE (2,5,7) + g6
  5. `5d_engram_pred`: HashTrace Tall-Narrow Engram (2g+3g, 2x 32,768x32 = 1.00 MiB INT4, SparseAdam)
  + Optional bonus composition `5d_v3_combo` (s42 only if >=2 arms qualify under pre-registered rule).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader

from bemtevi.train.muon import HybridMuon
from bemtevi.v2.metrics_v2 import (
    compute_v2_utterance_stats,
    ctc_greedy_decode,
    paired_cluster_bootstrap_v2,
)
from bemtevi.v2.phase5_5d_models import (
    FastConformerV3ASR,
    V3Config,
    build_gate5d_config,
)
from bemtevi.v2.phase5_5d_tdt import tdt_loss
from bemtevi.v2.run_gate41a import (
    CPUEma,
    DurationBucketBatchSampler,
    Gate41ADataset,
    collate_hybrid,
    cosine_lr_mult,
    read_wav_fast,
    seed_everything,
    verify_prereg_sha256,
)
from bemtevi.v2.tokenizer import SAMPLE_RATE, repo_root


def build_combo_config(combo_flags: list[str], seed: int = 42) -> V3Config:
    """Build bonus composition config combining specified Gate 5D mechanisms."""
    cfg = build_gate5d_config("5d_anchor_v2", seed=seed)
    for flag in combo_flags:
        if flag == "tdt":
            cfg.use_tdt = True
            cfg.tdt_durations = (0, 1, 2, 3, 4)
        elif flag == "stem4x":
            cfg.stem_stride = 4
            cfg.max_seq_len = 768
            cfg.grad_checkpoint = True
        elif flag == "swa_nope":
            cfg.attn_arch = "hybrid_swa_nope"
            cfg.global_layers = (2, 5, 7)
            cfg.swa_radius = 16
            cfg.swa_chunk_size = 32
        elif flag == "engram_pred":
            cfg.use_engram_pred = True
        else:
            raise ValueError(f"Unknown combo flag: {flag}")
    return cfg


@torch.no_grad()
def evaluate_v3(
    model: FastConformerV3ASR,
    loader: DataLoader,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    """Evaluate greedy RNN-T / TDT (primary) + CTC loss/WER (diagnostic) + decoder frame-skip stats."""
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
def benchmark_cpu_decode_latency(
    folded_cpu: FastConformerV3ASR,
    val_ds: Gate41ADataset,
    sp: spm.SentencePieceProcessor,
    n_clips: int = 50,
    warmup_clips: int = 3,
    num_threads: int = 4,
) -> dict:
    """Measure real B=1 CPU encode + greedy decode latency (xRT, RTF, ms/clip) on folded EMA model."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(int(num_threads))
    folded_cpu.eval()
    n_use = min(int(n_clips), len(val_ds))
    n_warm = min(int(warmup_clips), n_use)

    # Preload waveforms from disk so I/O is excluded from compute latency
    wavs = []
    audio_secs = []
    for i in range(n_use):
        wav_path = val_ds.items[i][0]
        w = read_wav_fast(wav_path)
        wavs.append(torch.from_numpy(w).unsqueeze(0))
        audio_secs.append(len(w) / float(SAMPLE_RATE))

    # Warmup
    for i in range(n_warm):
        wl = torch.tensor([wavs[i].size(1)], dtype=torch.long)
        enc, el, _ = folded_cpu.encode(wavs[i], wl, apply_specaug=False)
        _ = folded_cpu.decode_greedy(enc, el, sp, max_sym_per_frame=5)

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
    dec_wall_sec = dec_ms_sum / 1000.0

    return {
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


@torch.no_grad()
def benchmark_long_audio_encoder(
    folded_cpu: FastConformerV3ASR,
    device: torch.device,
    durations_sec: list[int] = [30, 60],
    warmup_iters: int = 2,
    timed_iters: int = 5,
    num_threads: int = 4,
) -> dict:
    """Benchmark folded encoder on 30s and 60s continuous audio on CPU (latency) and GPU (latency + peak alloc VRAM)."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(int(num_threads))
    folded_cpu.eval()

    out: dict = {"cpu_num_threads": int(num_threads), "cpu": {}, "gpu": {}}
    gen = torch.Generator(device="cpu")
    gen.manual_seed(2026)

    for dur in durations_sec:
        n_samp = int(dur * SAMPLE_RATE)
        wav_cpu = torch.randn((1, n_samp), generator=gen, dtype=torch.float32)
        wl_cpu = torch.tensor([n_samp], dtype=torch.long)

        # CPU benchmark
        for _ in range(warmup_iters):
            enc_c, el_c, _ = folded_cpu.encode(wav_cpu, wl_cpu, apply_specaug=False)
        enc_frames = int(el_c[0].item())
        cpu_ms = []
        for _ in range(timed_iters):
            t0 = time.perf_counter()
            _ = folded_cpu.encode(wav_cpu, wl_cpu, apply_specaug=False)
            cpu_ms.append((time.perf_counter() - t0) * 1000.0)
        med_cpu_ms = float(statistics.median(cpu_ms))
        out["cpu"][f"{dur}s"] = {
            "enc_frames": enc_frames,
            "median_ms": round(med_cpu_ms, 2),
            "xrt": round(float(dur) / max(1e-6, med_cpu_ms / 1000.0), 2),
            "rtf": round((med_cpu_ms / 1000.0) / float(dur), 5),
        }

        # GPU benchmark (exact peak allocated memory for O(T*W) vs O(T^2) proof)
        if device.type == "cuda":
            folded_gpu = folded_cpu.to(device).eval()
            wav_g = wav_cpu.to(device)
            wl_g = wl_cpu.to(device)
            for _ in range(warmup_iters):
                _ = folded_gpu.encode(wav_g, wl_g, apply_specaug=False)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base_alloc = torch.cuda.memory_allocated(device)
            gpu_ms = []
            for _ in range(timed_iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = folded_gpu.encode(wav_g, wl_g, apply_specaug=False)
                torch.cuda.synchronize()
                gpu_ms.append((time.perf_counter() - t0) * 1000.0)
            peak_alloc = torch.cuda.max_memory_allocated(device)
            med_gpu_ms = float(statistics.median(gpu_ms))
            out["gpu"][f"{dur}s"] = {
                "enc_frames": enc_frames,
                "median_ms": round(med_gpu_ms, 2),
                "xrt": round(float(dur) / max(1e-6, med_gpu_ms / 1000.0), 2),
                "activation_peak_alloc_mib": round((peak_alloc - base_alloc) / (1024**2), 2),
                "total_peak_alloc_mib": round(peak_alloc / (1024**2), 2),
            }
            folded_cpu.to("cpu")
            del wav_g, wl_g
            torch.cuda.empty_cache()

    torch.set_num_threads(prev_threads)
    return out


def train_and_eval_run(
    arm_name: str,
    seed: int,
    cfg: V3Config,
    prereg: dict,
    root: Path,
    device: torch.device,
) -> dict:
    run_id = f"{arm_name}_s{seed}"
    run_dir = root / "phase5" / "runs" / "gate5d" / run_id
    eval_file = run_dir / "eval_results.json"
    if eval_file.exists():
        print(f"[SKIP] {run_id} already finished -> {eval_file}", flush=True)
        return json.loads(eval_file.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir = root / "data"
    tr_cfg = prereg["training"]
    sp = spm.SentencePieceProcessor(model_file=str(root / prereg["tokenizer"]["path"]))
    target_mode = prereg["tokenizer"]["target_mode"]

    train_ds = Gate41ADataset(
        root / prereg["datasets"]["train_jsonl"],
        sp,
        data_dir,
        target_mode=target_mode,
        aug_prob=float(tr_cfg["aug_prob"]),
        seed=seed,
    )
    val_clean_ds = Gate41ADataset(root / prereg["datasets"]["val_clean_jsonl"], sp, data_dir, target_mode=target_mode)
    val_spk_ds = Gate41ADataset(
        root / prereg["datasets"]["val_spk_jsonl"],
        sp,
        data_dir,
        target_mode=target_mode,
        speaker_eval_seed=int(prereg["datasets"]["val_spk_seed"]),
    )
    dev_md_ds = Gate41ADataset(root / prereg["datasets"]["dev_multidomain_jsonl"], sp, data_dir, target_mode=target_mode)

    train_sampler = DurationBucketBatchSampler(
        train_ds.lengths,
        max_batch_sec=float(tr_cfg["max_batch_sec"]),
        max_batch_size=int(tr_cfg["max_batch_size"]),
        shuffle=True,
        seed=seed,
    )
    val_clean_loader = DataLoader(
        val_clean_ds,
        batch_sampler=DurationBucketBatchSampler(val_clean_ds.lengths, max_batch_sec=64.0, max_batch_size=12, shuffle=False),
        collate_fn=collate_hybrid,
    )
    val_spk_loader = DataLoader(
        val_spk_ds,
        batch_sampler=DurationBucketBatchSampler(val_spk_ds.lengths, max_batch_sec=64.0, max_batch_size=12, shuffle=False),
        collate_fn=collate_hybrid,
    )
    dev_md_loader = DataLoader(
        dev_md_ds,
        batch_sampler=DurationBucketBatchSampler(dev_md_ds.lengths, max_batch_sec=64.0, max_batch_size=12, shuffle=False),
        collate_fn=collate_hybrid,
    )

    seed_everything(seed)
    model = FastConformerV3ASR(cfg).to(device)
    seed_everything(seed)  # exact dropout stream parity across arms!

    hw = 62 if cfg.stem_stride == 4 else 31
    acct = model.count_params_and_bytes(fold_half_width=hw)
    muon_params, adamw_params, sparse_engram_params = model.split_optimizer_params()
    dense_params = muon_params + adamw_params

    opt = HybridMuon(
        muon_params=muon_params,
        adamw_params=adamw_params,
        lr_muon=float(tr_cfg["lr_muon"]),
        lr_adamw=float(tr_cfg["lr_adamw"]),
        weight_decay=float(tr_cfg["wd"]),
    )
    opt_sparse = (
        torch.optim.SparseAdam(
            sparse_engram_params,
            lr=float(tr_cfg["lr_engram_sparse"]),
            betas=tuple(tr_cfg["engram_sparse_betas"]),
            eps=1e-8,
        )
        if sparse_engram_params
        else None
    )
    ema = CPUEma(model, decay=float(tr_cfg["ema_decay"]))

    epochs = int(tr_cfg["epochs"])
    grad_accum = int(tr_cfg["grad_accum"])
    ctc_weight = float(tr_cfg["ctc_weight"])
    max_joint_elems = int(tr_cfg["max_joint_elems"])
    grad_clip_dense = float(tr_cfg["grad_clip_dense"])

    steps_est = 0
    for ep in range(epochs):
        train_sampler.set_epoch(ep)
        steps_est += math.ceil(len(train_sampler) / grad_accum)
    total_steps = steps_est
    warmup_steps = max(1, int(total_steps * float(tr_cfg["warmup_frac"])))

    print(
        f"\n=== Gate 5D Run: {run_id} | stride={cfg.stem_stride}x tdt={cfg.use_tdt} attn={cfg.attn_arch} "
        f"engram={cfg.use_engram_pred} gckpt={cfg.grad_checkpoint} ===\n"
        f"  Params: active={acct['active_params']/1e6:.3f}M (engram_tbl={acct['engram_table_params']/1e6:.3f}M, "
        f"W4A8={acct['deployed_w4a8_bytes']['total_mib']:.3f} MiB)\n"
        f"  Train : {len(train_ds):,} clips x {epochs} ep = {total_steps:,} steps (warmup={warmup_steps})",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    elapsed_prev_sec = 0.0
    prev_peak_vram_res = 0.0
    prev_peak_vram_alloc = 0.0
    start_epoch = 0
    global_step = 0
    history = []
    skipped_microbatches = 0

    resume_ckpt = run_dir / "epoch_resume.pt"
    if resume_ckpt.exists():
        ck = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if opt_sparse is not None and ck.get("opt_sparse") is not None:
            opt_sparse.load_state_dict(ck["opt_sparse"])
        ema.shadow = {k: v.clone() for k, v in ck["ema_shadow"].items()}
        start_epoch = int(ck["next_epoch"])
        global_step = int(ck["global_step"])
        elapsed_prev_sec = float(ck.get("elapsed_sec", 0.0))
        prev_peak_vram_res = float(ck.get("peak_vram_reserved_mib", 0.0))
        prev_peak_vram_alloc = float(ck.get("peak_vram_allocated_mib", 0.0))
        history = list(ck.get("history", []))
        skipped_microbatches = int(ck.get("skipped_microbatches", 0))
        if ck.get("py_rng") is not None:
            random.setstate(ck["py_rng"])
        if ck.get("np_rng") is not None:
            np.random.set_state(ck["np_rng"])
        if ck.get("torch_rng") is not None:
            torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"], device=device)
        print(
            f"  [RESUME] Loaded {resume_ckpt} -> resuming from ep {start_epoch + 1}/{epochs} "
            f"(step={global_step}, prev_elapsed={elapsed_prev_sec:.1f}s)",
            flush=True,
        )

    for ep in range(start_epoch, epochs):
        train_ds.set_epoch(ep)
        train_sampler.set_epoch(ep)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            collate_fn=collate_hybrid,
            num_workers=int(tr_cfg["num_workers"]),
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
        )
        model.train()
        opt.zero_grad(set_to_none=True)
        if opt_sparse is not None:
            opt_sparse.zero_grad(set_to_none=True)
        micro_in_step = 0
        step_tok_sum = 0
        step_trans_sum = 0.0
        step_ctc_sum = 0.0
        win_trans, win_ctc, win_steps = 0.0, 0.0, 0
        t_win = time.perf_counter()
        batches_in_ep = len(train_sampler)

        for b_idx, (wav, wav_lens, rnnt_tgt, ctc_tgt, tgt_lens, _) in enumerate(train_loader):
            wav = wav.to(device, non_blocking=True)
            wav_lens_d = wav_lens.to(device, non_blocking=True)
            rnnt_tgt_d = rnnt_tgt.to(device, non_blocking=True)
            ctc_tgt_d = ctc_tgt.to(device, non_blocking=True)
            tgt_lens_i32 = tgt_lens.to(device, non_blocking=True)

            spec_gen = torch.Generator(device="cpu")
            spec_gen.manual_seed(seed * 1_000_003 + global_step * 97 + micro_in_step)

            enc, enc_lens, _ = model.encode(wav, wav_lens_d, apply_specaug=True, specaug_gen=spec_gen)
            enc_det = enc.detach().requires_grad_(True)

            ctc_logits = model.ctc_head(enc_det)
            ctc_lp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
            ctc_loss_sum = F.ctc_loss(
                ctc_lp, ctc_tgt_d, enc_lens, tgt_lens_i32.long(), blank=0, reduction="sum", zero_infinity=True
            )
            finite_ok = bool(torch.isfinite(ctc_loss_sum).item())
            if finite_ok and ctc_weight > 0.0:
                (ctc_weight * ctc_loss_sum).backward()

            B_cur = wav.size(0)
            enc_lens_cpu = enc_lens.cpu().tolist()
            tgt_lens_cpu = tgt_lens.tolist()
            trans_sum_val = 0.0
            i = 0
            while i < B_cur and finite_ok:
                j = i + 1
                sub_t, sub_u = enc_lens_cpu[i], tgt_lens_cpu[i]
                while j < B_cur:
                    nt = max(sub_t, enc_lens_cpu[j])
                    nu = max(sub_u, tgt_lens_cpu[j])
                    if (j - i + 1) * nt * (nu + 1) > max_joint_elems:
                        break
                    sub_t, sub_u = nt, nu
                    j += 1
                e_sub = enc_det[i:j, :sub_t].contiguous()
                t_sub = rnnt_tgt_d[i:j, :sub_u].contiguous()
                el_sub = enc_lens[i:j].to(torch.int32).contiguous()
                tl_sub = tgt_lens_i32[i:j].contiguous()
                sos = torch.zeros((j - i, 1), dtype=torch.long, device=device)
                pred_out, _ = model.pred_net(torch.cat([sos, t_sub.long()], dim=1))
                joint_sub = model.joint_net(e_sub, pred_out)
                if cfg.use_tdt:
                    r_loss = tdt_loss(
                        joint_sub.float(),
                        t_sub,
                        el_sub,
                        tl_sub,
                        durations=cfg.tdt_durations,
                        blank=0,
                        reduction="sum",
                    )
                else:
                    r_loss = torchaudio.functional.rnnt_loss(
                        joint_sub.float(), t_sub, el_sub, tl_sub, blank=0, reduction="sum"
                    )
                if torch.isfinite(r_loss):
                    r_loss.backward()
                    trans_sum_val += float(r_loss.detach().item())
                else:
                    finite_ok = False
                del joint_sub, pred_out, r_loss
                i = j

            n_tok = int(tgt_lens_i32.sum().clamp_min(1).item())
            step_start_b = (b_idx // grad_accum) * grad_accum
            micro_in_this_step = min(grad_accum, batches_in_ep - step_start_b)
            is_step_end = (micro_in_step + 1 == micro_in_this_step)

            if finite_ok and enc_det.grad is not None and torch.isfinite(enc_det.grad).all():
                enc.backward(enc_det.grad)
                step_trans_sum += trans_sum_val
                step_ctc_sum += float(ctc_loss_sum.detach().item())
                step_tok_sum += n_tok
            else:
                skipped_microbatches += 1
                print(f"  [WARN] Non-finite grad at step {global_step}, skipping micro-batch", flush=True)
            del enc, enc_det, ctc_logits, ctc_lp, ctc_loss_sum
            micro_in_step += 1

            if is_step_end:
                if step_tok_sum > 0:
                    inv_tok = 1.0 / float(step_tok_sum)
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.mul_(inv_tok)
                    mult = cosine_lr_mult(global_step, total_steps, warmup_steps, min_mult=float(tr_cfg["min_lr_mult"]))
                    opt.param_groups[0]["lr"] = float(tr_cfg["lr_muon"]) * mult
                    opt.param_groups[1]["lr"] = float(tr_cfg["lr_adamw"]) * mult
                    torch.nn.utils.clip_grad_norm_(dense_params, grad_clip_dense)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if opt_sparse is not None:
                        opt_sparse.param_groups[0]["lr"] = float(tr_cfg["lr_engram_sparse"]) * mult
                        opt_sparse.step()
                        opt_sparse.zero_grad(set_to_none=True)
                    global_step += 1
                    ema.update(model, global_step)
                    win_trans += step_trans_sum * inv_tok
                    win_ctc += step_ctc_sum * inv_tok
                    win_steps += 1
                else:
                    opt.zero_grad(set_to_none=True)
                    if opt_sparse is not None:
                        opt_sparse.zero_grad(set_to_none=True)

                micro_in_step = 0
                step_tok_sum = 0
                step_trans_sum = 0.0
                step_ctc_sum = 0.0

                if global_step % 250 == 0 or global_step == 1 or global_step == total_steps:
                    dt = max(1e-6, time.perf_counter() - t_win)
                    vram = torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0
                    lbl = "tdt" if cfg.use_tdt else "rnnt"
                    print(
                        f"  [{run_id} ep {ep+1}/{epochs} st {global_step:4d}/{total_steps}] "
                        f"{lbl}={win_trans/max(1,win_steps):.3f} ctc={win_ctc/max(1,win_steps):.3f} | "
                        f"{win_steps/dt:.2f} st/s | vram={vram:.0f}MiB",
                        flush=True,
                    )
                    t_win = time.perf_counter()
                    win_trans = win_ctc = 0.0
                    win_steps = 0

        # End-of-epoch quick val_clean EMA check
        bk = ema.swap_into(model)
        vc_ep, _ = evaluate_v3(model, val_clean_loader, sp, device)
        ema.restore(model, bk)
        cur_elapsed = round(elapsed_prev_sec + (time.perf_counter() - t0), 1)
        history.append(
            {
                "epoch": ep + 1,
                "step": global_step,
                "elapsed_sec": cur_elapsed,
                "val_clean_ema": vc_ep,
            }
        )
        print(
            f"  ==> [{run_id} ep {ep+1}/{epochs} | {cur_elapsed:.0f}s] "
            f"val_clean EMA: normWER={vc_ep['norm_wer_pct']:.2f}% tcWER={vc_ep['tc_wer_pct']:.2f}% "
            f"punctF1={vc_ep['punct_f1_pct']:.1f}% caseAcc={vc_ep['case_acc_pct']:.1f}% "
            f"fEval={vc_ep['decode_stats']['frames_eval_ratio']:.3f}",
            flush=True,
        )
        # Save atomic per-epoch resume checkpoint so any pause never loses epoch progress
        if ep + 1 < epochs:
            cur_vram_res = round(max(prev_peak_vram_res, torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0), 1)
            cur_vram_alloc = round(max(prev_peak_vram_alloc, torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0), 1)
            tmp_resume = run_dir / "epoch_resume.pt.tmp"
            torch.save(
                {
                    "next_epoch": ep + 1,
                    "global_step": global_step,
                    "elapsed_sec": cur_elapsed,
                    "peak_vram_reserved_mib": cur_vram_res,
                    "peak_vram_allocated_mib": cur_vram_alloc,
                    "history": history,
                    "skipped_microbatches": skipped_microbatches,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "opt_sparse": opt_sparse.state_dict() if opt_sparse is not None else None,
                    "ema_shadow": ema.shadow,
                    "py_rng": random.getstate(),
                    "np_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device=device) if device.type == "cuda" else None,
                },
                tmp_resume,
            )
            tmp_resume.replace(resume_ckpt)
            print(f"  [CKPT] Saved per-epoch resume checkpoint -> {resume_ckpt}", flush=True)

    train_elapsed = round(elapsed_prev_sec + (time.perf_counter() - t0), 1)
    vram_peak_res = round(max(prev_peak_vram_res, torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0), 1)
    vram_peak_alloc = round(max(prev_peak_vram_alloc, torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0), 1)

    # Swap EMA weights in and save checkpoint
    bk = ema.swap_into(model)
    final_ckpt = run_dir / "final_ema.pt"
    torch.save({"cfg": asdict(cfg), "arm": arm_name, "seed": seed, "state_dict": model.state_dict()}, final_ckpt)

    # 1. FP32 evaluation across all 3 splits
    fp32_eval: dict = {}
    fp32_utts: dict = {}
    for split_name, loader in [
        ("val_clean", val_clean_loader),
        ("val_spk", val_spk_loader),
        ("dev_multidomain", dev_md_loader),
    ]:
        s, u = evaluate_v3(model, loader, sp, device)
        fp32_eval[split_name] = s
        fp32_utts[split_name] = u

    # Optional Engram-Off FP32 causal ablation
    engram_ablation: dict = {}
    if cfg.use_engram_pred and model.pred_net.engram is not None:
        model.pred_net.engram.engram_enabled = False
        fp32_off_eval, fp32_off_utts = {}, {}
        for split_name, loader in [
            ("val_clean", val_clean_loader),
            ("val_spk", val_spk_loader),
            ("dev_multidomain", dev_md_loader),
        ]:
            s, u = evaluate_v3(model, loader, sp, device)
            fp32_off_eval[split_name] = s
            fp32_off_utts[split_name] = u
        model.pred_net.engram.engram_enabled = True
        engram_ablation["fp32_engram_off"] = fp32_off_eval
        (run_dir / "fp32_engram_off_utts.json").write_text(json.dumps(fp32_off_utts, ensure_ascii=False), encoding="utf-8")

    # 2. Fold STU -> Conv1d(k=2*hw+1) & verify exact fold parity
    folded = model.fold_v3_for_export(half_width=hw).to(device).eval()
    probe_feats = torch.randn(2, 240, 80, device=device)
    probe_ml = torch.tensor([240, 180], dtype=torch.long, device=device)
    with torch.no_grad():
        e_orig, _, _ = model.encode_from_feats(probe_feats, probe_ml)
        e_fold, _, _ = folded.encode_from_feats(probe_feats, probe_ml)
        fold_parity_max_diff = float((e_orig - e_fold).abs().max().item())

    # 3. Folded W4A8 evaluation (+ real packed-INT4 CPU host-RAM Engram parity verification!)
    folded.set_qat(True, default_bits=4, int4_engram=False)
    if cfg.use_engram_pred and folded.pred_net.engram is not None:
        # First run fake-quant INT4 on val_clean to verify 0.00 decode parity against real packed-INT4 host-RAM
        folded.pred_net.engram.int4_table_fakequant = True
        _, u_fq = evaluate_v3(folded, val_clean_loader, sp, device)
        folded.pred_net.engram.int4_table_fakequant = False
        folded.pred_net.engram.build_cpu_packed_int4_tables()

    w4a8_eval: dict = {}
    w4a8_utts: dict = {}
    for split_name, loader in [
        ("val_clean", val_clean_loader),
        ("val_spk", val_spk_loader),
        ("dev_multidomain", dev_md_loader),
    ]:
        s, u = evaluate_v3(folded, loader, sp, device)
        w4a8_eval[split_name] = s
        w4a8_utts[split_name] = u

    if cfg.use_engram_pred and folded.pred_net.engram is not None:
        mismatches = sum(1 for a, b in zip(u_fq, w4a8_utts["val_clean"]) if a["hyp_tc"] != b["hyp_tc"])
        engram_ablation["packed_int4_host_ram_vs_fakequant_val_clean_mismatches"] = mismatches
        engram_ablation["packed_int4_host_ram_parity_exact"] = (mismatches == 0)

        # W4A8 Engram-Off ablation
        folded.pred_net.engram.engram_enabled = False
        w4a8_off_eval, w4a8_off_utts = {}, {}
        for split_name, loader in [
            ("val_clean", val_clean_loader),
            ("val_spk", val_spk_loader),
            ("dev_multidomain", dev_md_loader),
        ]:
            s, u = evaluate_v3(folded, loader, sp, device)
            w4a8_off_eval[split_name] = s
            w4a8_off_utts[split_name] = u
        folded.pred_net.engram.engram_enabled = True
        engram_ablation["w4a8_engram_off"] = w4a8_off_eval
        (run_dir / "w4a8_engram_off_utts.json").write_text(json.dumps(w4a8_off_utts, ensure_ascii=False), encoding="utf-8")

    # 4. Real CPU Decode Latency Benchmark (folded FP32 + real packed-INT4 CPU host-RAM Engram if enabled)
    folded_cpu = folded.to("cpu").eval()
    folded_cpu.set_qat(False, int4_engram=False)  # real CPU inference without fake-quant STE overhead
    lat_cfg = prereg["evaluation"]["cpu_latency_bench"]
    cpu_lat = benchmark_cpu_decode_latency(
        folded_cpu,
        val_clean_ds,
        sp,
        n_clips=int(lat_cfg["n_clips"]),
        warmup_clips=int(lat_cfg["warmup_clips"]),
        num_threads=int(lat_cfg["num_threads"]),
    )

    # 5. Long-Audio 30s / 60s Encoder Latency & Memory Benchmark (run on seed 42 for every arm)
    long_cfg = prereg["evaluation"]["long_audio_bench"]
    long_bench = (
        benchmark_long_audio_encoder(
            folded_cpu,
            device=device,
            durations_sec=[int(x) for x in long_cfg["durations_sec"]],
            warmup_iters=int(long_cfg["warmup_iters"]),
            timed_iters=int(long_cfg["timed_iters"]),
            num_threads=int(long_cfg["num_threads"]),
        )
        if seed == 42
        else None
    )

    ema.restore(model, bk)
    total_elapsed = round(elapsed_prev_sec + (time.perf_counter() - t0), 1)

    result = {
        "run_id": run_id,
        "arm": arm_name,
        "seed": seed,
        "cfg": asdict(cfg),
        "params_and_bytes": acct,
        "total_steps": global_step,
        "skipped_microbatches": skipped_microbatches,
        "train_elapsed_sec": train_elapsed,
        "total_elapsed_sec": total_elapsed,
        "peak_vram_reserved_mib": vram_peak_res,
        "peak_vram_allocated_mib": vram_peak_alloc,
        "fold_half_width": hw,
        "fold_parity_max_abs_diff": round(fold_parity_max_diff, 7),
        "fp32": fp32_eval,
        "fold_w4a8": w4a8_eval,
        "w4a8_minus_fp32_norm_wer_pp": {
            k: round(w4a8_eval[k]["norm_wer_pct"] - fp32_eval[k]["norm_wer_pct"], 2)
            for k in ("val_clean", "val_spk", "dev_multidomain")
        },
        "cpu_decode_latency": cpu_lat,
        "long_audio_encoder_bench": long_bench,
        "engram_ablation": engram_ablation if engram_ablation else None,
        "history": history,
    }
    eval_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "fp32_utts.json").write_text(json.dumps(fp32_utts, ensure_ascii=False), encoding="utf-8")
    (run_dir / "w4a8_utts.json").write_text(json.dumps(w4a8_utts, ensure_ascii=False), encoding="utf-8")
    if resume_ckpt.exists():
        resume_ckpt.unlink()

    print(
        f"=== DONE {run_id} (train={train_elapsed/60:.1f}m, peakVRAM={vram_peak_res:.0f}MiB, foldDiff={fold_parity_max_diff:.2e}) ===\n"
        f"  FP32 : clean={fp32_eval['val_clean']['norm_wer_pct']:.2f}% (tc={fp32_eval['val_clean']['tc_wer_pct']:.2f}%, pF1={fp32_eval['val_clean']['punct_f1_pct']:.1f}%) | "
        f"spk={fp32_eval['val_spk']['norm_wer_pct']:.2f}% | devMD={fp32_eval['dev_multidomain']['norm_wer_pct']:.2f}%\n"
        f"  W4A8 : clean={w4a8_eval['val_clean']['norm_wer_pct']:.2f}% | spk={w4a8_eval['val_spk']['norm_wer_pct']:.2f}% | devMD={w4a8_eval['dev_multidomain']['norm_wer_pct']:.2f}%\n"
        f"  CPU  : {cpu_lat['total_ms_per_clip']:.1f} ms/clip ({cpu_lat['xrt']:.1f}x RT | dec={cpu_lat['decode_ms_per_clip']:.1f} ms/clip, fEval={cpu_lat['frames_eval_ratio']:.3f})",
        flush=True,
    )
    del model, folded, folded_cpu, opt, opt_sparse, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def aggregate_and_bootstrap(prereg: dict, prereg_sha: str, root: Path) -> dict:
    arms = [a["name"] for a in prereg["arms"]]
    seeds = [int(s) for s in prereg["seeds"]]
    runs_dir = root / "phase5" / "runs" / "gate5d"
    out_dir = root / "phase5" / "results_5d"
    out_dir.mkdir(parents=True, exist_ok=True)
    utts_out_dir = out_dir / "utts"
    utts_out_dir.mkdir(parents=True, exist_ok=True)
    splits = ("val_clean", "val_spk", "dev_multidomain")
    n_boot = int(prereg["evaluation"]["bootstrap_resamples"])
    b_seed = int(prereg["evaluation"]["bootstrap_seed"])

    per_run = {}
    fp32_utts_by_run = {}
    w4a8_utts_by_run = {}
    for arm_name in arms:
        for seed in seeds:
            rid = f"{arm_name}_s{seed}"
            rdir = runs_dir / rid
            per_run[rid] = json.loads((rdir / "eval_results.json").read_text(encoding="utf-8"))
            fp32_utts_by_run[rid] = json.loads((rdir / "fp32_utts.json").read_text(encoding="utf-8"))
            w4a8_utts_by_run[rid] = json.loads((rdir / "w4a8_utts.json").read_text(encoding="utf-8"))
            # Copy compact utterance JSONs into phase5/results_5d/utts/ so they persist cleanly after cleanup
            (utts_out_dir / f"{rid}_fp32_utts.json").write_text((rdir / "fp32_utts.json").read_text(encoding="utf-8"), encoding="utf-8")
            (utts_out_dir / f"{rid}_w4a8_utts.json").write_text((rdir / "w4a8_utts.json").read_text(encoding="utf-8"), encoding="utf-8")
            for extra in ("fp32_engram_off_utts.json", "w4a8_engram_off_utts.json"):
                if (rdir / extra).exists():
                    (utts_out_dir / f"{rid}_{extra}").write_text((rdir / extra).read_text(encoding="utf-8"), encoding="utf-8")

    # Optional bonus combo run (s42)
    combo_rid = "5d_v3_combo_s42"
    combo_dir = runs_dir / combo_rid
    combo_res = None
    if (combo_dir / "eval_results.json").exists():
        combo_res = json.loads((combo_dir / "eval_results.json").read_text(encoding="utf-8"))
        fp32_utts_by_run[combo_rid] = json.loads((combo_dir / "fp32_utts.json").read_text(encoding="utf-8"))
        w4a8_utts_by_run[combo_rid] = json.loads((combo_dir / "w4a8_utts.json").read_text(encoding="utf-8"))
        (utts_out_dir / f"{combo_rid}_fp32_utts.json").write_text((combo_dir / "fp32_utts.json").read_text(encoding="utf-8"), encoding="utf-8")
        (utts_out_dir / f"{combo_rid}_w4a8_utts.json").write_text((combo_dir / "w4a8_utts.json").read_text(encoding="utf-8"), encoding="utf-8")

    arm_means = {}
    for arm_name in arms:
        r_list = [per_run[f"{arm_name}_s{s}"] for s in seeds]
        arm_means[arm_name] = {
            "active_params": r_list[0]["params_and_bytes"]["active_params"],
            "engram_table_params": r_list[0]["params_and_bytes"]["engram_table_params"],
            "deployed_w4a8_mib": r_list[0]["params_and_bytes"]["deployed_w4a8_bytes"]["total_mib"],
            "engram_ram_mib": r_list[0]["params_and_bytes"]["deployed_w4a8_bytes"]["engram_ram_mib"],
            "mean_train_sec": round(float(np.mean([r["train_elapsed_sec"] for r in r_list])), 1),
            "max_peak_vram_reserved_mib": round(float(max(r["peak_vram_reserved_mib"] for r in r_list)), 1),
            "cpu_latency_mean": {
                k: round(float(np.mean([r["cpu_decode_latency"][k] for r in r_list])), 3)
                for k in ("total_ms_per_clip", "encode_ms_per_clip", "decode_ms_per_clip", "xrt", "rtf", "decoder_xrt", "frames_eval_ratio", "joint_evals_per_frame")
            },
            "long_audio_s42": r_list[0]["long_audio_encoder_bench"],
        }
        for prec in ("fp32", "fold_w4a8"):
            arm_means[arm_name][prec] = {}
            for sp_name in splits:
                arm_means[arm_name][prec][sp_name] = {
                    k: round(float(np.mean([r[prec][sp_name][k] for r in r_list])), 2)
                    for k in ("norm_wer_pct", "norm_cer_pct", "tc_wer_pct", "tc_cer_pct", "punct_f1_pct", "case_acc_pct")
                }
                arm_means[arm_name][prec][sp_name]["frames_eval_ratio"] = round(
                    float(np.mean([r[prec][sp_name]["decode_stats"]["frames_eval_ratio"] for r in r_list])), 4
                )
                arm_means[arm_name][prec][sp_name]["joint_evals_per_frame"] = round(
                    float(np.mean([r[prec][sp_name]["decode_stats"]["joint_evals_per_frame"] for r in r_list])), 4
                )
            arm_means[arm_name][prec]["mean_3split_norm_wer"] = round(
                float(np.mean([arm_means[arm_name][prec][sp]["norm_wer_pct"] for sp in splits])), 2
            )
            arm_means[arm_name][prec]["mean_3split_norm_cer"] = round(
                float(np.mean([arm_means[arm_name][prec][sp]["norm_cer_pct"] for sp in splits])), 2
            )
            arm_means[arm_name][prec]["mean_3split_tc_wer"] = round(
                float(np.mean([arm_means[arm_name][prec][sp]["tc_wer_pct"] for sp in splits])), 2
            )
            arm_means[arm_name][prec]["mean_3split_punct_f1"] = round(
                float(np.mean([arm_means[arm_name][prec][sp]["punct_f1_pct"] for sp in splits])), 2
            )
            arm_means[arm_name][prec]["mean_3split_case_acc"] = round(
                float(np.mean([arm_means[arm_name][prec][sp]["case_acc_pct"] for sp in splits])), 2
            )

    def _pool_utts(utts_dict, arm_name, split_names):
        out = []
        for s in seeds:
            for sp_n in split_names:
                out.extend(utts_dict[f"{arm_name}_s{s}"][sp_n])
        return out

    # 10,000-resample paired cluster bootstraps: every arm vs 5d_anchor_v2
    bootstraps = {}
    for prec_label, utts_dict in [("fp32", fp32_utts_by_run), ("fold_w4a8", w4a8_utts_by_run)]:
        bootstraps[prec_label] = {}
        for cand in [a for a in arms if a != "5d_anchor_v2"]:
            key = f"{cand}_vs_5d_anchor_v2"
            bootstraps[prec_label][key] = {}
            for sp_name in splits:
                ua = _pool_utts(utts_dict, "5d_anchor_v2", [sp_name])
                ub = _pool_utts(utts_dict, cand, [sp_name])
                bootstraps[prec_label][key][sp_name] = {
                    "norm_wer": paired_cluster_bootstrap_v2(ua, ub, metric="wer", n_boot=n_boot, seed=b_seed),
                    "norm_cer": paired_cluster_bootstrap_v2(ua, ub, metric="cer", n_boot=n_boot, seed=b_seed),
                    "tc_wer": paired_cluster_bootstrap_v2(ua, ub, metric="tc_wer", n_boot=n_boot, seed=b_seed),
                }
            # Pooled 3-split bootstrap (2 seeds x 3 splits = 2,140 clips, clustered by ref_norm!)
            ua_all = _pool_utts(utts_dict, "5d_anchor_v2", splits)
            ub_all = _pool_utts(utts_dict, cand, splits)
            bootstraps[prec_label][key]["pooled_3split"] = {
                "norm_wer": paired_cluster_bootstrap_v2(ua_all, ub_all, metric="wer", n_boot=n_boot, seed=b_seed),
                "norm_cer": paired_cluster_bootstrap_v2(ua_all, ub_all, metric="cer", n_boot=n_boot, seed=b_seed),
                "tc_wer": paired_cluster_bootstrap_v2(ua_all, ub_all, metric="tc_wer", n_boot=n_boot, seed=b_seed),
            }

    # Engram-On vs Engram-Off causal bootstrap (5d_engram_pred, pooled 2 seeds)
    engram_causal_boot = {}
    for prec_label, fname in [("fp32", "fp32_engram_off_utts.json"), ("fold_w4a8", "w4a8_engram_off_utts.json")]:
        off_by_seed = {
            s: json.loads((runs_dir / f"5d_engram_pred_s{s}" / fname).read_text(encoding="utf-8"))
            for s in seeds
        }
        on_dict = fp32_utts_by_run if prec_label == "fp32" else w4a8_utts_by_run
        engram_causal_boot[prec_label] = {}
        for sp_name in splits:
            u_off = [u for s in seeds for u in off_by_seed[s][sp_name]]
            u_on = [u for s in seeds for u in on_dict[f"5d_engram_pred_s{s}"][sp_name]]
            engram_causal_boot[prec_label][sp_name] = {
                "norm_wer": paired_cluster_bootstrap_v2(u_off, u_on, metric="wer", n_boot=n_boot, seed=b_seed),
                "tc_wer": paired_cluster_bootstrap_v2(u_off, u_on, metric="tc_wer", n_boot=n_boot, seed=b_seed),
            }
        u_off_all = [u for s in seeds for sp_n in splits for u in off_by_seed[s][sp_n]]
        u_on_all = [u for s in seeds for sp_n in splits for u in on_dict[f"5d_engram_pred_s{s}"][sp_n]]
        engram_causal_boot[prec_label]["pooled_3split"] = {
            "norm_wer": paired_cluster_bootstrap_v2(u_off_all, u_on_all, metric="wer", n_boot=n_boot, seed=b_seed),
            "tc_wer": paired_cluster_bootstrap_v2(u_off_all, u_on_all, metric="tc_wer", n_boot=n_boot, seed=b_seed),
        }

    # Optional combo bootstrap (s42 vs 5d_anchor_v2_s42, 5d_stem4x_40ms_s42, and 5d_tdt_s42)
    combo_boot = None
    combo_additivity_boot = None
    if combo_res is not None:
        combo_boot = {}
        combo_additivity_boot = {}
        for ref_name in ("5d_anchor_v2_s42", "5d_stem4x_40ms_s42", "5d_tdt_s42"):
            ref_boot = {}
            for prec_label, utts_dict in [("fp32", fp32_utts_by_run), ("fold_w4a8", w4a8_utts_by_run)]:
                ref_boot[prec_label] = {}
                for sp_name in splits:
                    ua = utts_dict[ref_name][sp_name]
                    ub = utts_dict[combo_rid][sp_name]
                    ref_boot[prec_label][sp_name] = {
                        "norm_wer": paired_cluster_bootstrap_v2(ua, ub, metric="wer", n_boot=n_boot, seed=b_seed),
                        "norm_cer": paired_cluster_bootstrap_v2(ua, ub, metric="cer", n_boot=n_boot, seed=b_seed),
                        "tc_wer": paired_cluster_bootstrap_v2(ua, ub, metric="tc_wer", n_boot=n_boot, seed=b_seed),
                    }
                ua_all = [u for sp_n in splits for u in utts_dict[ref_name][sp_n]]
                ub_all = [u for sp_n in splits for u in utts_dict[combo_rid][sp_n]]
                ref_boot[prec_label]["pooled_3split"] = {
                    "norm_wer": paired_cluster_bootstrap_v2(ua_all, ub_all, metric="wer", n_boot=n_boot, seed=b_seed),
                    "norm_cer": paired_cluster_bootstrap_v2(ua_all, ub_all, metric="cer", n_boot=n_boot, seed=b_seed),
                    "tc_wer": paired_cluster_bootstrap_v2(ua_all, ub_all, metric="tc_wer", n_boot=n_boot, seed=b_seed),
                }
            if ref_name == "5d_anchor_v2_s42":
                combo_boot = ref_boot
            else:
                combo_additivity_boot[f"combo_vs_{ref_name}"] = ref_boot

    agg = {
        "prereg_sha256": prereg_sha,
        "arm_means": arm_means,
        "bootstraps_10k_vs_anchor": bootstraps,
        "engram_on_minus_off_bootstrap_10k": engram_causal_boot,
        "combo_s42_summary": {k: v for k, v in combo_res.items() if k != "history"} if combo_res is not None else None,
        "combo_s42_bootstrap_vs_anchor_s42": combo_boot,
        "combo_s42_additivity_bootstraps": combo_additivity_boot,
        "per_run_summary": {
            rid: {k: v for k, v in r.items() if k != "history"}
            for rid, r in per_run.items()
        },
    }
    out_p = out_dir / "gate5d_summary.json"
    out_p.write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Gate 5D Aggregated Summary Saved -> {out_p} ===", flush=True)
    return agg


def main() -> None:
    root = repo_root()
    p = argparse.ArgumentParser()
    p.add_argument("--prereg", type=str, default=str(root / "phase5" / "gate5d_prereg.json"))
    p.add_argument("--prereg-sha", type=str, default=str(root / "phase5" / "gate5d_prereg.sha256"))
    p.add_argument("--only-arm", type=str, default="")
    p.add_argument("--only-seed", type=int, default=0)
    p.add_argument("--combo-flags", type=str, default="", help="Comma-separated flags for bonus 5d_v3_combo s42, e.g. 'tdt,swa_nope'")
    p.add_argument("--aggregate-only", action="store_true")
    args = p.parse_args()

    prereg, sha = verify_prereg_sha256(Path(args.prereg), Path(args.prereg_sha))
    print(f"[PREREG VERIFIED] SHA-256 = {sha}", flush=True)

    if args.aggregate_only:
        aggregate_and_bootstrap(prereg, sha, root)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(prereg["hardware"]["cuda_memory_fraction"]), device=0)
        print(f"[CUDA] {torch.cuda.get_device_name(0)} | per_process_memory_fraction=0.78 (<3.2 GB)", flush=True)

    if args.combo_flags:
        flags = [f.strip() for f in args.combo_flags.split(",") if f.strip()]
        cfg = build_combo_config(flags, seed=42)
        train_and_eval_run("5d_v3_combo", 42, cfg, prereg, root, device)
        aggregate_and_bootstrap(prereg, sha, root)
        return

    for seed in prereg["seeds"]:
        if args.only_seed and int(seed) != args.only_seed:
            continue
        for arm in prereg["arms"]:
            arm_name = arm["name"]
            if args.only_arm and arm_name != args.only_arm:
                continue
            cfg = build_gate5d_config(arm_name, seed=int(seed), grad_checkpoint=bool(arm["grad_checkpoint"]))
            train_and_eval_run(arm_name, int(seed), cfg, prereg, root, device)

    if not args.only_arm and not args.only_seed:
        aggregate_and_bootstrap(prereg, sha, root)


if __name__ == "__main__":
    main()
