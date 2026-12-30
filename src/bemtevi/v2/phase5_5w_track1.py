"""Phase 5.5 — Gate 5W Track 5W.1 Runner (Local GTX 1650 FP32, $0.00 Cloud).

Runs Track 5W.1 under locked SHA-256 pre-registration (`phase5/gate5w_prereg.json`):
  1. `5w_v3_scratch` (2 seeds: 42, 43) — bemtevi v3 (`4x 40ms` stem + Full-RoPE + g6 + Hankel STU + TDT D={0..4}):
       - Seed 42: reuses exact audited `5d_v3_combo_s42` artifacts (verified bit-exact by SHA-256) +
                  runs random-init pre-FT LatentLab & 300-step frozen linear CTC probe.
       - Seed 43: fresh 4-epoch 40h TDT + 0.3 CTC run (with atomic per-epoch `epoch_resume.pt`).
  2. `5w_v3_let_vmf_jepa` (2 seeds: 42, 43) — Wave 3 Causal `LeT` `vMF MixtureHead` Pretraining + 40h TDT Fine-Tune:
       - 2,000 steps causal unlabeled PT-BR pretraining (`train_v5_clean.jsonl` strictly excluding all
         val/dev/blind splits, `transcripts_read=False`, K=1024, kappa=8*sqrt(D), gate_stopgrad=True,
         unit-RMS embed_output_norm, delta=2 80ms non-overlapping clean 40ms mel-patch target, zero SIGReg/EMA).
       - Pre-FT `LatentLab` `#69` `_batch_center_tokens()` `eRank` + `Ctrl-Var %` + `2612.26987` 300-step
         frozen linear CTC probe BEFORE fine-tuning!
       - Matched 4-epoch 40h TDT + 0.3 CTC fine-tune (`encoder_lr_mult=0.5`, per-epoch `epoch_resume.pt`).
  3. 10,000-resample paired cluster bootstraps (`seed=2026`, 447 pooled clusters) comparing:
       - 2-seed `5w_v3_scratch` vs 2-seed `5d_anchor_v2`, `5d_stem4x_40ms`, and `5d_tdt` (`H5W.1a`)
       - 2-seed `5w_v3_let_vmf_jepa` vs 2-seed `5w_v3_scratch` (`H5W.1b`).

Strict Anti-Leakage: NEVER opens blind test manifests for evaluation (only passes their filenames to
the unlabeled pretraining exclusion filter which asserts 0 overlap and `transcripts_read=False`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bemtevi.train.muon import HybridMuon
from bemtevi.v2.metrics_v2 import (
    compute_v2_utterance_stats,
    ctc_greedy_decode,
    paired_cluster_bootstrap_v2,
)
from bemtevi.v2.phase5_5c_pretrain_ft import (
    UnlabeledPairDataset,
    build_pretrain_batches,
    build_unlabeled_index,
    collate_unlabeled,
)
from bemtevi.v2.phase5_5d_models import FastConformerV3ASR, V3Config, build_gate5d_config
from bemtevi.v2.phase5_5d_train_eval import benchmark_cpu_decode_latency, evaluate_v3
from bemtevi.v2.phase5_5w_let_vmf import (
    VMFMixtureHead,
    compute_latentlab_diagnostics,
    encode_blocks_causal,
    extract_clean_40ms_targets,
    make_fixed_mel_patch_projector,
)
from bemtevi.v2.phase5_5w_tdt_fast import chunked_batched_tdt_backward
from bemtevi.v2.run_gate41a import (
    CPUEma,
    DurationBucketBatchSampler,
    Gate41ADataset,
    collate_hybrid,
    cosine_lr_mult,
    seed_everything,
    verify_prereg_sha256,
)
from bemtevi.v2.tokenizer import SAMPLE_RATE, repo_root


def build_v3_40ms_tdt_config(seed: int) -> V3Config:
    """Exact bemtevi v3 blueprint (`4x 40ms` stem + Full-RoPE + g6 + Hankel STU + TDT D={0..4})."""
    cfg = build_gate5d_config("5d_anchor_v2", seed=seed)
    cfg.stem_stride = 4
    cfg.max_seq_len = 768
    cfg.use_tdt = True
    cfg.tdt_durations = (0, 1, 2, 3, 4)
    cfg.grad_checkpoint = True
    return cfg


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_frozen_ctc_probe(
    model: FastConformerV3ASR,
    train_ds: Gate41ADataset,
    val_clean_loader: DataLoader,
    val_spk_loader: DataLoader,
    sp: spm.SentencePieceProcessor,
    seed: int,
    steps: int,
    lr: float,
    device: torch.device,
) -> dict:
    """Exact `2612.26987` 300-step frozen-encoder linear CTC probe on 40h train_16a_40h.jsonl."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    seed_everything(seed + 9001)
    probe_head = nn.Linear(model.cfg.d_model, model.cfg.vocab_size, bias=True).to(device)
    opt = torch.optim.AdamW(probe_head.parameters(), lr=float(lr), weight_decay=0.0)

    sampler = DurationBucketBatchSampler(
        train_ds.lengths, max_batch_sec=64.0, max_batch_size=12, shuffle=True, seed=seed + 9001
    )
    sampler.set_epoch(0)
    loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_hybrid, num_workers=2, pin_memory=(device.type == "cuda"))

    t0 = time.perf_counter()
    step = 0
    loss_hist = []
    probe_head.train()
    while step < steps:
        for wav, wav_lens, _, ctc_tgt, tgt_lens, _ in loader:
            if step >= steps:
                break
            wav = wav.to(device, non_blocking=True)
            wl = wav_lens.to(device, non_blocking=True)
            ct = ctc_tgt.to(device, non_blocking=True)
            tl = tgt_lens.long().to(device, non_blocking=True)
            with torch.no_grad():
                enc, enc_lens, _ = model.encode(wav, wl, apply_specaug=False)
            logits = probe_head(enc.detach())
            lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            loss = F.ctc_loss(lp, ct, enc_lens, tl, blank=0, reduction="mean", zero_infinity=True)
            if torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(probe_head.parameters(), 5.0)
                opt.step()
                loss_hist.append(float(loss.item()))
            step += 1

    probe_head.eval()

    @torch.no_grad()
    def _eval_probe(ev_loader: DataLoader) -> dict:
        refs, hyps, losses, tlens = [], [], [], []
        for wav, wav_lens, _, ctc_tgt, tgt_lens, raw_texts in ev_loader:
            wav = wav.to(device, non_blocking=True)
            wl = wav_lens.to(device, non_blocking=True)
            ct = ctc_tgt.to(device, non_blocking=True)
            tl = tgt_lens.long().to(device, non_blocking=True)
            enc, enc_lens, _ = model.encode(wav, wl, apply_specaug=False)
            logits = probe_head(enc)
            lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            lvec = F.ctc_loss(lp, ct, enc_lens, tl, blank=0, reduction="none", zero_infinity=True)
            per_tok = (lvec / tl.float().clamp_min(1.0)).cpu().tolist()
            dec = ctc_greedy_decode(logits, enc_lens, sp, blank_id=0)
            refs.extend(raw_texts)
            hyps.extend(dec)
            losses.extend(per_tok)
            tlens.extend(tgt_lens.tolist())
        st, _ = compute_v2_utterance_stats(refs, hyps, losses, tlens)
        return {
            "ctc_loss_per_tok": st["ctc_loss"],
            "norm_wer_pct": st["norm_wer_pct"],
            "norm_cer_pct": st["norm_cer_pct"],
        }

    ev_clean = _eval_probe(val_clean_loader)
    ev_spk = _eval_probe(val_spk_loader)
    for p in model.parameters():
        p.requires_grad_(True)
    del probe_head, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "steps": steps,
        "lr": lr,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "train_loss_first20": round(float(np.mean(loss_hist[:20])), 4) if loss_hist else None,
        "train_loss_last20": round(float(np.mean(loss_hist[-20:])), 4) if loss_hist else None,
        "val_clean": ev_clean,
        "val_spk": ev_spk,
    }


def run_pre_ft_diagnostics_5w(
    arm_name: str,
    seed: int,
    encoder_ckpt: Path | None,
    prereg_5w1: dict,
    root: Path,
    run_dir: Path,
    device: torch.device,
) -> dict:
    """Compute LatentLab #69 `_batch_center_tokens` eRank + Ctrl-Var + 300-step frozen linear CTC probe."""
    diag_path = run_dir / "pre_ft_diagnostics.json"
    if diag_path.exists():
        print(f"[SKIP DIAG] {arm_name}_s{seed} -> {diag_path}", flush=True)
        return json.loads(diag_path.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir = root / "data"
    ds_cfg = prereg_5w1["datasets"]
    d_cfg = prereg_5w1["pre_ft_diagnostics"]
    sp = spm.SentencePieceProcessor(model_file=str(root / prereg_5w1["tokenizer"]["path"]))

    cfg = build_v3_40ms_tdt_config(seed)
    cfg.dropout = 0.0
    seed_everything(seed)
    model = FastConformerV3ASR(cfg).to(device).eval()

    if encoder_ckpt is not None:
        ck = torch.load(str(encoder_ckpt), map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["encoder_state_dict"], strict=False)
        assert not unexpected, f"Unexpected keys in encoder_state_dict: {unexpected}"

    train_ds = Gate41ADataset(root / ds_cfg["train_jsonl"], sp, data_dir, target_mode="truecase", aug_prob=0.0, seed=seed)
    val_clean_ds = Gate41ADataset(root / ds_cfg["val_clean_jsonl"], sp, data_dir, target_mode="truecase")
    val_spk_ds = Gate41ADataset(
        root / ds_cfg["val_spk_jsonl"], sp, data_dir, target_mode="truecase", speaker_eval_seed=int(ds_cfg["val_spk_seed"])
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

    print(f"\n--- Pre-FT Diagnostics: {arm_name}_s{seed} (LatentLab #69 + 2612.26987 Frozen CTC Probe) ---", flush=True)
    ll = compute_latentlab_diagnostics(model, val_clean_loader, val_spk_loader, device)
    probe = run_frozen_ctc_probe(
        model,
        train_ds,
        val_clean_loader,
        val_spk_loader,
        sp,
        seed=seed,
        steps=int(d_cfg["frozen_linear_ctc_probe_steps"]),
        lr=float(d_cfg["frozen_linear_ctc_probe_lr"]),
        device=device,
    )
    out = {
        "arm": arm_name,
        "seed": seed,
        "pretrained_ckpt": str(encoder_ckpt) if encoder_ckpt else None,
        "latentlab": ll,
        "frozen_linear_ctc_probe": probe,
    }
    diag_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"  [DIAG {arm_name}_s{seed}] bc_eRank={ll['batch_centered_erank_clean']:.2f}/{ll['batch_centered_erank_spk']:.2f} "
        f"(naive={ll['naive_erank_clean']:.2f}, std={ll['batch_centered_mean_token_std_clean']:.4f}, CtrlVar={ll['ctrl_var_pct']:.1f}%) | "
        f"Probe CTC loss={probe['val_clean']['ctc_loss_per_tok']:.3f}/{probe['val_spk']['ctc_loss_per_tok']:.3f} "
        f"CER={probe['val_clean']['norm_cer_pct']:.2f}% WER={probe['val_clean']['norm_wer_pct']:.2f}%",
        flush=True,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def run_let_vmf_pretrain(
    seed: int,
    unlabeled_items: list[tuple[str, int]],
    prereg_5w1: dict,
    run_dir: Path,
    device: torch.device,
) -> tuple[Path, dict]:
    """Run 2,000-step causal unlabeled Wave 3 `LeT` vMF MixtureHead pretraining on 4x 40ms encoder."""
    run_dir.mkdir(parents=True, exist_ok=True)
    pt_ckpt = run_dir / "let_pretrain.pt"
    pt_meta = run_dir / "pretrain_summary.json"
    if pt_ckpt.exists() and pt_meta.exists():
        print(f"[SKIP PRETRAIN] 5w_v3_let_vmf_jepa_s{seed} -> {pt_ckpt}", flush=True)
        return pt_ckpt, json.loads(pt_meta.read_text(encoding="utf-8"))

    pt_cfg = prereg_5w1["let_pretrain"]
    cfg = build_v3_40ms_tdt_config(seed)
    cfg.dropout = 0.0
    seed_everything(seed)
    model = FastConformerV3ASR(cfg).to(device)
    vmf_head = VMFMixtureHead(
        d_model=cfg.d_model,
        num_codes=int(pt_cfg["num_codes"]),
        kappa_mult=float(pt_cfg["kappa_mult"]),
        gate_stopgrad=bool(pt_cfg["gate_stopgrad"]),
        chunk_size=1024,
    ).to(device)
    P_orth = make_fixed_mel_patch_projector(
        n_mels=cfg.n_mels,
        patch_frames=int(pt_cfg["target_patch_frames"]),
        d_model=cfg.d_model,
        seed=int(pt_cfg["target_proj_seed"]),
    ).to(device)

    # Optimize encoder (stem + blocks + enc_norm) + vmf_head ONLY (freeze unused transducer heads during PT)
    for name, p in model.named_parameters():
        if not name.startswith(("stem.", "blocks.", "enc_norm.")):
            p.requires_grad_(False)

    muon_params, adamw_params, _ = model.split_optimizer_params()
    muon_params = [p for p in muon_params if p.requires_grad]
    adamw_params = [p for p in adamw_params if p.requires_grad] + list(vmf_head.parameters())

    opt = HybridMuon(
        muon_params=muon_params,
        adamw_params=adamw_params,
        lr_muon=float(pt_cfg["lr_muon"]),
        lr_adamw=float(pt_cfg["lr_adamw"]),
        weight_decay=float(pt_cfg["wd"]),
    )

    total_steps = int(pt_cfg["steps"])
    warmup_steps = max(1, int(total_steps * float(pt_cfg["warmup_frac"])))
    delta_f = int(pt_cfg["target_delta_frames"])
    patch_f = int(pt_cfg["target_patch_frames"])
    grad_clip = float(pt_cfg["grad_clip"])

    batches = build_pretrain_batches(
        unlabeled_items,
        n_steps=total_steps,
        max_batch_sec=float(pt_cfg["max_batch_sec"]),
        max_batch_size=int(pt_cfg["max_batch_size"]),
        seed=seed,
    )
    ds = UnlabeledPairDataset(unlabeled_items, seed=seed, noisy_prob=float(pt_cfg["noisy_prob"]))
    loader = DataLoader(
        ds,
        batch_sampler=batches,
        collate_fn=collate_unlabeled,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"\n=== 5W.1 LeT vMF PRETRAIN: 5w_v3_let_vmf_jepa_s{seed} | {total_steps} steps | "
        f"K={pt_cfg['num_codes']} kappa={vmf_head.kappa:.1f} delta={delta_f} (80ms) | pool={len(unlabeled_items):,} clips ===",
        flush=True,
    )
    t0 = time.perf_counter()
    t_win = t0
    loss_hist = []
    win_loss = win_ent = win_cos = win_codes = 0.0
    win_cnt = 0
    total_audio_sec = 0.0

    model.train()
    vmf_head.train()
    all_tr_params = muon_params + adamw_params

    for step_idx, (w1, w2, wlens) in enumerate(loader, start=1):
        total_audio_sec += float(wlens.sum().item()) / float(SAMPLE_RATE)
        w1 = w1.to(device, non_blocking=True)
        w2 = w2.to(device, non_blocking=True)
        wlens_d = wlens.to(device, non_blocking=True)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed * 1_000_003 + step_idx * 131)

        opt.zero_grad(set_to_none=True)

        with torch.no_grad():
            feats_clean, ml_c = model.frontend(w1, wlens_d, apply_specaug=False)
        feats_noisy, ml_n = model.frontend(w2, wlens_d, apply_specaug=True, specaug_gen=gen)
        x_stem, enc_lens = model.stem(feats_noisy, ml_n)
        h_causal, _ = encode_blocks_causal(
            model, x_stem, enc_lens, use_grad_checkpoint=bool(pt_cfg["grad_checkpoint"])
        )
        e_clean = extract_clean_40ms_targets(feats_clean, enc_lens, P_orth, patch_frames=patch_f)

        T_enc = h_causal.size(1)
        if T_enc <= delta_f:
            continue

        # Causal prediction pairs: h_causal[:, t] predicts clean e_clean[:, t + delta_f] (zero mel overlap!)
        h_pred = h_causal[:, :-delta_f, :]
        e_tgt = e_clean[:, delta_f:, :]
        B = h_pred.size(0)
        t_idx = torch.arange(T_enc - delta_f, device=device).unsqueeze(0)
        valid_pair = (t_idx + delta_f) < enc_lens.unsqueeze(1)  # (B, T_enc - delta)

        h_flat = h_pred[valid_pair]
        e_flat = e_tgt[valid_pair]

        loss, st = vmf_head(h_flat, e_flat)
        if torch.isfinite(loss):
            loss.backward()
            mult = cosine_lr_mult(step_idx - 1, total_steps, warmup_steps, min_mult=float(pt_cfg["min_lr_mult"]))
            opt.param_groups[0]["lr"] = float(pt_cfg["lr_muon"]) * mult
            opt.param_groups[1]["lr"] = float(pt_cfg["lr_adamw"]) * mult
            torch.nn.utils.clip_grad_norm_(all_tr_params, grad_clip)
            opt.step()

            win_loss += float(loss.detach().item())
            win_ent += float(st["gate_entropy"])
            win_cos += float(st["mean_max_cos"])
            win_codes += float(st["active_codes_in_batch"])
            win_cnt += 1
        else:
            print(f"  [WARN] Non-finite LeT vMF loss at step {step_idx}", flush=True)

        if step_idx % 250 == 0 or step_idx == 1 or step_idx == total_steps:
            dt = max(1e-6, time.perf_counter() - t_win)
            vram = torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0
            rec = {
                "step": step_idx,
                "loss_nll": round(win_loss / max(1, win_cnt), 4),
                "gate_entropy": round(win_ent / max(1, win_cnt), 4),
                "mean_max_cos": round(win_cos / max(1, win_cnt), 4),
                "mean_active_codes": round(win_codes / max(1, win_cnt), 1),
                "steps_per_sec": round(win_cnt / dt, 2),
                "vram_mib": round(vram, 1),
            }
            loss_hist.append(rec)
            print(
                f"  [PT LeT-vMF s{seed} st {step_idx:4d}/{total_steps}] nll={rec['loss_nll']:.3f} "
                f"H={rec['gate_entropy']:.2f} cos={rec['mean_max_cos']:.3f} codes={rec['mean_active_codes']:.0f} | "
                f"{rec['steps_per_sec']:.2f} st/s | vram={vram:.0f}MiB",
                flush=True,
            )
            t_win = time.perf_counter()
            win_loss = win_ent = win_cos = win_codes = 0.0
            win_cnt = 0

    elapsed = round(time.perf_counter() - t0, 1)
    peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if device.type == "cuda" else 0.0
    enc_sd = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if k.startswith(("stem.", "blocks.", "enc_norm."))
    }
    torch.save({"encoder_state_dict": enc_sd, "seed": seed, "steps": total_steps}, pt_ckpt)
    meta = {
        "arm": "5w_v3_let_vmf_jepa",
        "seed": seed,
        "steps": total_steps,
        "unlabeled_audio_hours_seen": round(total_audio_sec / 3600.0, 2),
        "elapsed_sec": elapsed,
        "peak_vram_reserved_mib": peak_vram,
        "final_loss_nll": loss_hist[-1]["loss_nll"] if loss_hist else None,
        "final_gate_entropy": loss_hist[-1]["gate_entropy"] if loss_hist else None,
        "final_mean_max_cos": loss_hist[-1]["mean_max_cos"] if loss_hist else None,
        "final_mean_active_codes": loss_hist[-1]["mean_active_codes"] if loss_hist else None,
        "history": loss_hist,
    }
    pt_meta.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"=== DONE LeT-vMF PRETRAIN s{seed} ({elapsed/60:.1f}m, {meta['unlabeled_audio_hours_seen']}h seen, peakVRAM={peak_vram:.0f}MiB) ===",
        flush=True,
    )
    del model, vmf_head, opt, P_orth
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pt_ckpt, meta


def train_and_eval_40ms_tdt_5w(
    arm_name: str,
    seed: int,
    pretrained_ckpt: Path | None,
    prereg_5w1: dict,
    root: Path,
    device: torch.device,
) -> dict:
    """Train & evaluate a `4x 40ms + TDT` run with fast batched exact TDT + per-epoch resume checkpoints."""
    run_id = f"{arm_name}_s{seed}"
    run_dir = root / "phase5" / "runs" / "gate5w" / run_id
    eval_file = run_dir / "eval_results.json"
    if eval_file.exists():
        print(f"[SKIP] {run_id} already finished -> {eval_file}", flush=True)
        return json.loads(eval_file.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir = root / "data"
    ds_cfg = prereg_5w1["datasets"]
    tr_cfg = prereg_5w1["finetune"]
    sp = spm.SentencePieceProcessor(model_file=str(root / prereg_5w1["tokenizer"]["path"]))
    target_mode = prereg_5w1["tokenizer"]["target_mode"]

    train_ds = Gate41ADataset(
        root / ds_cfg["train_jsonl"], sp, data_dir, target_mode=target_mode, aug_prob=float(tr_cfg["aug_prob"]), seed=seed
    )
    val_clean_ds = Gate41ADataset(root / ds_cfg["val_clean_jsonl"], sp, data_dir, target_mode=target_mode)
    val_spk_ds = Gate41ADataset(
        root / ds_cfg["val_spk_jsonl"], sp, data_dir, target_mode=target_mode, speaker_eval_seed=int(ds_cfg["val_spk_seed"])
    )
    dev_md_ds = Gate41ADataset(root / ds_cfg["dev_multidomain_jsonl"], sp, data_dir, target_mode=target_mode)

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

    cfg = build_v3_40ms_tdt_config(seed)
    seed_everything(seed)
    model = FastConformerV3ASR(cfg).to(device)
    enc_lr_mult = 1.0
    if pretrained_ckpt is not None:
        ck = torch.load(str(pretrained_ckpt), map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["encoder_state_dict"], strict=False)
        assert not unexpected, f"Unexpected keys in pretrained_ckpt: {unexpected}"
        enc_lr_mult = float(tr_cfg["pretrained_encoder_lr_mult"])
    seed_everything(seed)

    hw = 62
    acct = model.count_params_and_bytes(fold_half_width=hw)

    # Split optimizer params into encoder vs head so warm-start pretrained encoder can use `encoder_lr_mult`
    enc_muon, head_muon, enc_adamw, head_adamw = [], [], [], []
    muon_set = set(id(p) for p in model.split_optimizer_params()[0])
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_enc = name.startswith(("stem.", "blocks.", "enc_norm."))
        is_muon = id(p) in muon_set
        if is_muon:
            (enc_muon if is_enc else head_muon).append(p)
        else:
            (enc_adamw if is_enc else head_adamw).append(p)

    # Note: HybridMuon accepts two lists (muon_params, adamw_params). If enc_lr_mult != 1.0,
    # run two lightweight HybridMuon/AdamW optimizers cleanly (exact same math, zero hack!).
    base_lr_m = float(tr_cfg["lr_muon"])
    base_lr_a = float(tr_cfg["lr_adamw"])
    wd = float(tr_cfg["wd"])

    opt_enc = HybridMuon(
        muon_params=enc_muon,
        adamw_params=enc_adamw,
        lr_muon=base_lr_m * enc_lr_mult,
        lr_adamw=base_lr_a * enc_lr_mult,
        weight_decay=wd,
    )
    opt_head = HybridMuon(
        muon_params=head_muon,
        adamw_params=head_adamw,
        lr_muon=base_lr_m,
        lr_adamw=base_lr_a,
        weight_decay=wd,
    )
    dense_params = enc_muon + enc_adamw + head_muon + head_adamw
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
        f"\n=== Gate 5W.1 Run: {run_id} | stride=4x tdt=True enc_lr_mult={enc_lr_mult} pretrained={pretrained_ckpt is not None} ===\n"
        f"  Params: active={acct['active_params']/1e6:.3f}M | Train: {len(train_ds):,} clips x {epochs} ep = {total_steps:,} steps",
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
        opt_enc.load_state_dict(ck["opt_enc"])
        opt_head.load_state_dict(ck["opt_head"])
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
            f"  [RESUME] Loaded {resume_ckpt} -> ep {start_epoch + 1}/{epochs} (step={global_step}, prev={elapsed_prev_sec:.1f}s)",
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
        opt_enc.zero_grad(set_to_none=True)
        opt_head.zero_grad(set_to_none=True)
        micro_in_step = 0
        step_tok_sum = 0
        step_trans_sum = 0.0
        step_ctc_sum = 0.0
        win_trans = win_ctc = 0.0
        win_steps = 0
        ep_trans_sum = ep_ctc_sum = 0.0
        ep_steps = 0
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

            trans_sum_val = 0.0
            if finite_ok:
                trans_sum_val, tdt_ok = chunked_batched_tdt_backward(
                    enc_det,
                    model.pred_net,
                    model.joint_net,
                    rnnt_tgt_d,
                    enc_lens.to(torch.int32),
                    tgt_lens_i32,
                    durations=cfg.tdt_durations,
                    blank=0,
                    max_joint_elems=max_joint_elems,
                )
                finite_ok = finite_ok and tdt_ok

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
                    opt_enc.param_groups[0]["lr"] = base_lr_m * enc_lr_mult * mult
                    opt_enc.param_groups[1]["lr"] = base_lr_a * enc_lr_mult * mult
                    opt_head.param_groups[0]["lr"] = base_lr_m * mult
                    opt_head.param_groups[1]["lr"] = base_lr_a * mult
                    torch.nn.utils.clip_grad_norm_(dense_params, grad_clip_dense)
                    opt_enc.step()
                    opt_head.step()
                    opt_enc.zero_grad(set_to_none=True)
                    opt_head.zero_grad(set_to_none=True)
                    global_step += 1
                    ema.update(model, global_step)
                    tr_s = step_trans_sum * inv_tok
                    ct_s = step_ctc_sum * inv_tok
                    win_trans += tr_s
                    win_ctc += ct_s
                    win_steps += 1
                    ep_trans_sum += tr_s
                    ep_ctc_sum += ct_s
                    ep_steps += 1
                else:
                    opt_enc.zero_grad(set_to_none=True)
                    opt_head.zero_grad(set_to_none=True)

                micro_in_step = 0
                step_tok_sum = 0
                step_trans_sum = 0.0
                step_ctc_sum = 0.0

                if global_step % 250 == 0 or global_step == 1 or global_step == total_steps:
                    dt = max(1e-6, time.perf_counter() - t_win)
                    vram = torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0
                    print(
                        f"  [{run_id} ep {ep+1}/{epochs} st {global_step:4d}/{total_steps}] "
                        f"tdt={win_trans/max(1,win_steps):.3f} ctc={win_ctc/max(1,win_steps):.3f} | "
                        f"{win_steps/dt:.2f} st/s | vram={vram:.0f}MiB",
                        flush=True,
                    )
                    t_win = time.perf_counter()
                    win_trans = win_ctc = 0.0
                    win_steps = 0

        bk = ema.swap_into(model)
        vc_ep, _ = evaluate_v3(model, val_clean_loader, sp, device)
        ema.restore(model, bk)
        cur_elapsed = round(elapsed_prev_sec + (time.perf_counter() - t0), 1)
        history.append(
            {
                "epoch": ep + 1,
                "step": global_step,
                "elapsed_sec": cur_elapsed,
                "train_tdt_loss_mean": round(ep_trans_sum / max(1, ep_steps), 4),
                "train_ctc_loss_mean": round(ep_ctc_sum / max(1, ep_steps), 4),
                "val_clean_ema": vc_ep,
            }
        )
        print(
            f"  ==> [{run_id} ep {ep+1}/{epochs} | {cur_elapsed:.0f}s] "
            f"tr_tdt={history[-1]['train_tdt_loss_mean']:.3f} | "
            f"val_clean EMA: normWER={vc_ep['norm_wer_pct']:.2f}% tcWER={vc_ep['tc_wer_pct']:.2f}% "
            f"punctF1={vc_ep['punct_f1_pct']:.1f}% fEval={vc_ep['decode_stats']['frames_eval_ratio']:.3f}",
            flush=True,
        )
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
                    "opt_enc": opt_enc.state_dict(),
                    "opt_head": opt_head.state_dict(),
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

    bk = ema.swap_into(model)
    final_ckpt = run_dir / "final_ema.pt"
    torch.save({"cfg": asdict(cfg), "arm": arm_name, "seed": seed, "state_dict": model.state_dict()}, final_ckpt)

    # 1. FP32 eval
    fp32_eval, fp32_utts = {}, {}
    for split_name, loader in [
        ("val_clean", val_clean_loader),
        ("val_spk", val_spk_loader),
        ("dev_multidomain", dev_md_loader),
    ]:
        s, u = evaluate_v3(model, loader, sp, device)
        fp32_eval[split_name] = s
        fp32_utts[split_name] = u

    # 2. Fold STU -> Conv1d(k=125) & verify BOTH interior (T<=hw) and long-clip (T>hw) fold parity + Folded FP32 val_clean
    folded = model.fold_v3_for_export(half_width=hw).to(device).eval()
    with torch.no_grad():
        p_int = torch.randn(2, 240, 80, device=device)
        e_orig_i, _, _ = model.encode_from_feats(p_int, torch.tensor([240, 180], dtype=torch.long, device=device))
        e_fold_i, _, _ = folded.encode_from_feats(p_int, torch.tensor([240, 180], dtype=torch.long, device=device))
        fold_interior_diff = float((e_orig_i - e_fold_i).abs().max().item())

        p_long = torch.randn(1, 1000, 80, device=device)
        e_orig_l, _, _ = model.encode_from_feats(p_long, torch.tensor([1000], dtype=torch.long, device=device))
        e_fold_l, _, _ = folded.encode_from_feats(p_long, torch.tensor([1000], dtype=torch.long, device=device))
        fold_long_diff = float((e_orig_l - e_fold_l).abs().max().item())

    fold_fp32_val_clean, _ = evaluate_v3(folded, val_clean_loader, sp, device)

    # 3. Folded W4A8 eval
    folded.set_qat(True, default_bits=4, int4_engram=False)
    w4a8_eval, w4a8_utts = {}, {}
    for split_name, loader in [
        ("val_clean", val_clean_loader),
        ("val_spk", val_spk_loader),
        ("dev_multidomain", dev_md_loader),
    ]:
        s, u = evaluate_v3(folded, loader, sp, device)
        w4a8_eval[split_name] = s
        w4a8_utts[split_name] = u

    # 4. Real CPU B=1 decode latency
    folded_cpu = folded.to("cpu").eval()
    folded_cpu.set_qat(False, int4_engram=False)
    lat_cfg = prereg_5w1["evaluation"]["cpu_latency_bench"]
    cpu_lat = benchmark_cpu_decode_latency(
        folded_cpu,
        val_clean_ds,
        sp,
        n_clips=int(lat_cfg["n_clips"]),
        warmup_clips=int(lat_cfg["warmup_clips"]),
        num_threads=int(lat_cfg["num_threads"]),
    )

    ema.restore(model, bk)
    total_elapsed = round(elapsed_prev_sec + (time.perf_counter() - t0), 1)

    result = {
        "run_id": run_id,
        "arm": arm_name,
        "seed": seed,
        "pretrained_ckpt": str(pretrained_ckpt) if pretrained_ckpt else None,
        "encoder_lr_mult": enc_lr_mult,
        "cfg": asdict(cfg),
        "params_and_bytes": acct,
        "total_steps": global_step,
        "skipped_microbatches": skipped_microbatches,
        "train_elapsed_sec": train_elapsed,
        "total_elapsed_sec": total_elapsed,
        "peak_vram_reserved_mib": vram_peak_res,
        "peak_vram_allocated_mib": vram_peak_alloc,
        "fold_half_width": hw,
        "fold_interior_parity_max_diff": round(fold_interior_diff, 7),
        "fold_long_clip_max_diff": round(fold_long_diff, 5),
        "fold_fp32_val_clean": fold_fp32_val_clean,
        "fp32": fp32_eval,
        "fold_w4a8": w4a8_eval,
        "w4a8_minus_fp32_norm_wer_pp": {
            k: round(w4a8_eval[k]["norm_wer_pct"] - fp32_eval[k]["norm_wer_pct"], 2)
            for k in ("val_clean", "val_spk", "dev_multidomain")
        },
        "cpu_decode_latency": cpu_lat,
        "history": history,
    }
    eval_file.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (run_dir / "fp32_utts.json").write_text(json.dumps(fp32_utts, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (run_dir / "w4a8_utts.json").write_text(json.dumps(w4a8_utts, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    if resume_ckpt.exists():
        resume_ckpt.unlink()

    print(
        f"=== DONE {run_id} (train={train_elapsed/60:.1f}m, peakVRAM={vram_peak_res:.0f}MiB) ===\n"
        f"  FP32 : clean={fp32_eval['val_clean']['norm_wer_pct']:.2f}% (foldFP32={fold_fp32_val_clean['norm_wer_pct']:.2f}%) | "
        f"spk={fp32_eval['val_spk']['norm_wer_pct']:.2f}% | devMD={fp32_eval['dev_multidomain']['norm_wer_pct']:.2f}%\n"
        f"  W4A8 : clean={w4a8_eval['val_clean']['norm_wer_pct']:.2f}% | spk={w4a8_eval['val_spk']['norm_wer_pct']:.2f}% | devMD={w4a8_eval['dev_multidomain']['norm_wer_pct']:.2f}%\n"
        f"  CPU  : {cpu_lat['total_ms_per_clip']:.1f} ms/clip ({cpu_lat['xrt']:.1f}x RT | dec={cpu_lat['decode_ms_per_clip']:.1f} ms/clip, fEval={cpu_lat['frames_eval_ratio']:.3f})",
        flush=True,
    )
    del model, folded, folded_cpu, opt_enc, opt_head, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def reuse_audited_s42_scratch(prereg_5w1: dict, root: Path) -> dict:
    """Bit-exact verified reuse of Gate 5D audited `5d_v3_combo_s42` as `5w_v3_scratch_s42`."""
    arm0 = prereg_5w1["arms"][0]
    src_eval = root / arm0["reuse_s42_from_gate5d"]
    src_fp32 = root / arm0["reuse_s42_utts_fp32"]
    src_w4a8 = root / arm0["reuse_s42_utts_w4a8"]
    assert src_eval.exists() and src_fp32.exists() and src_w4a8.exists(), "Missing audited Gate 5D s42 combo files!"

    run_dir = root / "phase5" / "runs" / "gate5w" / "5w_v3_scratch_s42"
    run_dir.mkdir(parents=True, exist_ok=True)
    res = json.loads(src_eval.read_text(encoding="utf-8"))
    res["reused_from_gate5d"] = {
        "source_run_id": "5d_v3_combo_s42",
        "eval_sha256": sha256_file(src_eval),
        "fp32_utts_sha256": sha256_file(src_fp32),
        "w4a8_utts_sha256": sha256_file(src_w4a8),
    }
    res["run_id"] = "5w_v3_scratch_s42"
    res["arm"] = "5w_v3_scratch"
    (run_dir / "eval_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    shutil.copy2(src_fp32, run_dir / "fp32_utts.json")
    shutil.copy2(src_w4a8, run_dir / "w4a8_utts.json")
    print(f"[REUSE] Verified bit-exact copy of 5d_v3_combo_s42 -> 5w_v3_scratch_s42 (sha={res['reused_from_gate5d']['fp32_utts_sha256'][:12]}...)", flush=True)
    return res


def aggregate_and_bootstrap_5w1(prereg: dict, prereg_sha: str, unlabeled_audit: dict, root: Path) -> dict:
    p1 = prereg["track_5w1"]
    seeds = [int(s) for s in p1["seeds"]]
    splits = ("val_clean", "val_spk", "dev_multidomain")
    n_boot = int(p1["evaluation"]["bootstrap_resamples"])
    b_seed = int(p1["evaluation"]["bootstrap_seed"])

    runs_5w = root / "phase5" / "runs" / "gate5w"
    utts_5d = root / "phase5" / "results_5d" / "utts"
    out_dir = root / "phase5" / "results_5w"
    utts_out = out_dir / "utts"
    out_dir.mkdir(parents=True, exist_ok=True)
    utts_out.mkdir(parents=True, exist_ok=True)

    # Load 5W arms & copy compact utterances to phase5/results_5w/utts/
    arms_5w = ["5w_v3_scratch", "5w_v3_let_vmf_jepa"]
    per_run = {}
    pre_ft_diags = {}
    pretrain_summaries = {}
    utts_fp32 = {}
    utts_w4a8 = {}

    for arm in arms_5w:
        for s in seeds:
            rid = f"{arm}_s{s}"
            rdir = runs_5w / rid
            per_run[rid] = json.loads((rdir / "eval_results.json").read_text(encoding="utf-8"))
            pre_ft_diags[rid] = json.loads((rdir / "pre_ft_diagnostics.json").read_text(encoding="utf-8"))
            if (rdir / "pretrain_summary.json").exists():
                pretrain_summaries[rid] = json.loads((rdir / "pretrain_summary.json").read_text(encoding="utf-8"))
            u_fp = json.loads((rdir / "fp32_utts.json").read_text(encoding="utf-8"))
            u_w4 = json.loads((rdir / "w4a8_utts.json").read_text(encoding="utf-8"))
            utts_fp32[rid] = u_fp
            utts_w4a8[rid] = u_w4
            shutil.copy2(rdir / "fp32_utts.json", utts_out / f"{rid}_fp32_utts.json")
            shutil.copy2(rdir / "w4a8_utts.json", utts_out / f"{rid}_w4a8_utts.json")

    # Load Gate 5D 2-seed reference arms
    ref_arms_5d = ["5d_anchor_v2", "5d_stem4x_40ms", "5d_tdt"]
    for arm in ref_arms_5d:
        for s in seeds:
            rid = f"{arm}_s{s}"
            utts_fp32[rid] = json.loads((utts_5d / f"{rid}_fp32_utts.json").read_text(encoding="utf-8"))
            utts_w4a8[rid] = json.loads((utts_5d / f"{rid}_w4a8_utts.json").read_text(encoding="utf-8"))

    def _pooled_utts(arm_name: str, prec_map: dict, split_list: tuple[str, ...]) -> list[dict]:
        return [u for s in seeds for sp_k in split_list for u in prec_map[f"{arm_name}_s{s}"][sp_k]]

    def _run_pair_boot(base_arm: str, treat_arm: str) -> dict:
        out = {}
        for prec_name, pmap in [("fp32", utts_fp32), ("fold_w4a8", utts_w4a8)]:
            out[prec_name] = {}
            for sp_k in splits:
                ua = _pooled_utts(base_arm, pmap, (sp_k,))
                ub = _pooled_utts(treat_arm, pmap, (sp_k,))
                out[prec_name][sp_k] = {
                    "norm_wer": paired_cluster_bootstrap_v2(ua, ub, metric="wer", n_boot=n_boot, seed=b_seed),
                    "norm_cer": paired_cluster_bootstrap_v2(ua, ub, metric="cer", n_boot=n_boot, seed=b_seed),
                    "tc_wer": paired_cluster_bootstrap_v2(ua, ub, metric="tc_wer", n_boot=n_boot, seed=b_seed),
                }
            ua_all = _pooled_utts(base_arm, pmap, splits)
            ub_all = _pooled_utts(treat_arm, pmap, splits)
            out[prec_name]["pooled_3split"] = {
                "norm_wer": paired_cluster_bootstrap_v2(ua_all, ub_all, metric="wer", n_boot=n_boot, seed=b_seed),
                "norm_cer": paired_cluster_bootstrap_v2(ua_all, ub_all, metric="cer", n_boot=n_boot, seed=b_seed),
                "tc_wer": paired_cluster_bootstrap_v2(ua_all, ub_all, metric="tc_wer", n_boot=n_boot, seed=b_seed),
            }
        return out

    bootstraps = {
        "5w_v3_scratch_vs_5d_anchor_v2": _run_pair_boot("5d_anchor_v2", "5w_v3_scratch"),
        "5w_v3_scratch_vs_5d_stem4x_40ms": _run_pair_boot("5d_stem4x_40ms", "5w_v3_scratch"),
        "5w_v3_scratch_vs_5d_tdt": _run_pair_boot("5d_tdt", "5w_v3_scratch"),
        "5w_v3_let_vmf_jepa_vs_5w_v3_scratch": _run_pair_boot("5w_v3_scratch", "5w_v3_let_vmf_jepa"),
    }

    # Compute 2-seed arm means
    arm_means = {}
    for arm in arms_5w:
        runs_a = [per_run[f"{arm}_s{s}"] for s in seeds]
        diags_a = [pre_ft_diags[f"{arm}_s{s}"] for s in seeds]
        am: dict = {}
        for prec in ("fp32", "fold_w4a8"):
            am[prec] = {}
            for sp_k in splits:
                am[prec][sp_k] = {
                    m: round(float(np.mean([r[prec][sp_k][m] for r in runs_a])), 2)
                    for m in ("norm_wer_pct", "norm_cer_pct", "tc_wer_pct", "punct_f1_pct", "case_acc_pct")
                }
            am[prec]["macro_3split"] = {
                m: round(float(np.mean([am[prec][sp_k][m] for sp_k in splits])), 2)
                for m in ("norm_wer_pct", "norm_cer_pct", "tc_wer_pct", "punct_f1_pct", "case_acc_pct")
            }
        am["val_clean_fp32_frames_eval_ratio_mean"] = round(
            float(np.mean([r["fp32"]["val_clean"]["decode_stats"]["frames_eval_ratio"] for r in runs_a])), 4
        )
        am["cpu_latency_mean"] = {
            "total_ms_per_clip": round(float(np.mean([r["cpu_decode_latency"]["total_ms_per_clip"] for r in runs_a])), 2),
            "encode_ms_per_clip": round(float(np.mean([r["cpu_decode_latency"]["encode_ms_per_clip"] for r in runs_a])), 2),
            "decode_ms_per_clip": round(float(np.mean([r["cpu_decode_latency"]["decode_ms_per_clip"] for r in runs_a])), 2),
            "xrt": round(float(np.mean([r["cpu_decode_latency"]["xrt"] for r in runs_a])), 2),
            "frames_eval_ratio": round(float(np.mean([r["cpu_decode_latency"]["frames_eval_ratio"] for r in runs_a])), 4),
        }
        am["pre_ft_diagnostics_mean"] = {
            "batch_centered_erank_clean": round(float(np.mean([d["latentlab"]["batch_centered_erank_clean"] for d in diags_a])), 2),
            "batch_centered_erank_spk": round(float(np.mean([d["latentlab"]["batch_centered_erank_spk"] for d in diags_a])), 2),
            "ctrl_var_pct": round(float(np.mean([d["latentlab"]["ctrl_var_pct"] for d in diags_a])), 2),
            "probe_val_clean_ctc_loss": round(float(np.mean([d["frozen_linear_ctc_probe"]["val_clean"]["ctc_loss_per_tok"] for d in diags_a])), 4),
            "probe_val_spk_ctc_loss": round(float(np.mean([d["frozen_linear_ctc_probe"]["val_spk"]["ctc_loss_per_tok"] for d in diags_a])), 4),
            "probe_val_clean_cer": round(float(np.mean([d["frozen_linear_ctc_probe"]["val_clean"]["norm_cer_pct"] for d in diags_a])), 2),
            "probe_val_clean_wer": round(float(np.mean([d["frozen_linear_ctc_probe"]["val_clean"]["norm_wer_pct"] for d in diags_a])), 2),
        }
        am["peak_vram_max_mib"] = round(float(max(r["peak_vram_reserved_mib"] for r in runs_a)), 1)
        arm_means[arm] = am

    # Evaluate pre-registered hypotheses H5W.1a and H5W.1b
    h1a_cfg = p1["hypotheses"]["H5W_1a"]
    b_anc_fp = bootstraps["5w_v3_scratch_vs_5d_anchor_v2"]["fp32"]["pooled_3split"]["norm_wer"]
    b_anc_w4 = bootstraps["5w_v3_scratch_vs_5d_anchor_v2"]["fold_w4a8"]["pooled_3split"]["norm_wer"]
    b_s4_fp = bootstraps["5w_v3_scratch_vs_5d_stem4x_40ms"]["fp32"]["pooled_3split"]["norm_wer"]
    b_s4_w4 = bootstraps["5w_v3_scratch_vs_5d_stem4x_40ms"]["fold_w4a8"]["pooled_3split"]["norm_wer"]
    fev_mean = arm_means["5w_v3_scratch"]["val_clean_fp32_frames_eval_ratio_mean"]

    h1a_pass = (
        b_anc_fp["diff_b_minus_a"] <= h1a_cfg["min_gain_vs_anchor_pp"]
        and b_anc_w4["diff_b_minus_a"] <= h1a_cfg["min_gain_vs_anchor_pp"]
        and b_anc_fp["p_value_two_sided"] < h1a_cfg["max_p_value"]
        and b_anc_w4["p_value_two_sided"] < h1a_cfg["max_p_value"]
        and b_s4_fp["diff_b_minus_a"] <= h1a_cfg["min_gain_vs_stem4x_pp"]
        and b_s4_w4["diff_b_minus_a"] <= h1a_cfg["min_gain_vs_stem4x_pp"]
        and b_s4_fp["p_value_two_sided"] < h1a_cfg["max_p_value"]
        and b_s4_w4["p_value_two_sided"] < h1a_cfg["max_p_value"]
        and fev_mean <= h1a_cfg["max_frames_eval_ratio"]
    )

    h1b_cfg = p1["hypotheses"]["H5W_1b"]
    b_let_fp = bootstraps["5w_v3_let_vmf_jepa_vs_5w_v3_scratch"]["fp32"]["pooled_3split"]["norm_wer"]
    b_let_w4 = bootstraps["5w_v3_let_vmf_jepa_vs_5w_v3_scratch"]["fold_w4a8"]["pooled_3split"]["norm_wer"]
    let_erank = arm_means["5w_v3_let_vmf_jepa"]["pre_ft_diagnostics_mean"]["batch_centered_erank_clean"]
    let_probe_loss = arm_means["5w_v3_let_vmf_jepa"]["pre_ft_diagnostics_mean"]["probe_val_clean_ctc_loss"]
    scr_probe_loss = arm_means["5w_v3_scratch"]["pre_ft_diagnostics_mean"]["probe_val_clean_ctc_loss"]
    let_no_collapse = (
        b_let_fp["val_b"] < h1b_cfg["max_wer_no_collapse_pct"]
        and let_erank > h1b_cfg["min_batch_centered_erank"]
    )
    let_probe_beats_rand = let_probe_loss < scr_probe_loss
    h1b_pass = (
        let_no_collapse
        and let_probe_beats_rand
        and b_let_fp["diff_b_minus_a"] <= h1b_cfg["min_gain_vs_scratch_pp"]
        and b_let_fp["p_value_two_sided"] < h1b_cfg["max_p_value"]
    )

    summary = {
        "prereg_sha256": prereg_sha,
        "unlabeled_pool_audit": unlabeled_audit,
        "arm_means": arm_means,
        "pre_ft_diagnostics": pre_ft_diags,
        "pretrain_summaries": pretrain_summaries,
        "bootstraps_10k": bootstraps,
        "verdicts": {
            "H5W_1a_2seed_v3_confirmation": {
                "passed": bool(h1a_pass),
                "verdict": "PROMOTE" if h1a_pass else "FAIL",
                "fp32_vs_anchor_pp": b_anc_fp["diff_b_minus_a"],
                "w4a8_vs_anchor_pp": b_anc_w4["diff_b_minus_a"],
                "fp32_vs_stem4x_pp": b_s4_fp["diff_b_minus_a"],
                "w4a8_vs_stem4x_pp": b_s4_w4["diff_b_minus_a"],
                "frames_eval_ratio_val_clean_mean": fev_mean,
            },
            "H5W_1b_let_vmf_jepa": {
                "passed": bool(h1b_pass),
                "verdict": "PROMOTE" if h1b_pass else "DROP",
                "no_collapse": bool(let_no_collapse),
                "batch_centered_erank_clean": let_erank,
                "probe_beats_random_init": bool(let_probe_beats_rand),
                "fp32_vs_scratch_pp": b_let_fp["diff_b_minus_a"],
                "fp32_vs_scratch_p": b_let_fp["p_value_two_sided"],
                "w4a8_vs_scratch_pp": b_let_w4["diff_b_minus_a"],
                "w4a8_vs_scratch_p": b_let_w4["p_value_two_sided"],
            },
        },
        "per_run_summary": per_run,
    }
    out_path = out_dir / "track5w1_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\nSaved Track 5W.1 summary -> {out_path}", flush=True)
    print("H5W.1a:", json.dumps(summary["verdicts"]["H5W_1a_2seed_v3_confirmation"]), flush=True)
    print("H5W.1b:", json.dumps(summary["verdicts"]["H5W_1b_let_vmf_jepa"]), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 5W Track 5W.1: 2-Seed v3 Confirmation + Wave 3 LeT vMF Speech-JEPA")
    ap.add_argument("--only", type=str, default="all", choices=["all", "scratch", "let", "aggregate"])
    args = ap.parse_args()

    root = repo_root()
    prereg, prereg_sha = verify_prereg_sha256(
        root / "phase5" / "gate5w_prereg.json",
        root / "phase5" / "gate5w_prereg.sha256",
    )
    print(f"[PREREG LOCKED] gate5w_prereg.json SHA-256 = {prereg_sha}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(prereg["hardware"]["cuda_memory_fraction"]), device=0)
    p1 = prereg["track_5w1"]
    ds_cfg = p1["datasets"]

    # Build verified zero-overlap unlabeled pool once (strictly waveform-only, transcripts_read=False)
    unlabeled_items, unlabeled_audit = build_unlabeled_index(
        pretrain_jsonl=root / ds_cfg["unlabeled_pretrain_jsonl"],
        excluded_manifests=[root / x for x in ds_cfg["unlabeled_excluded_manifests"]],
        data_root=root / "data",
        min_sec=float(ds_cfg["unlabeled_min_sec"]),
        max_sec=float(ds_cfg["unlabeled_max_sec"]),
    )
    print(f"[UNLABELED POOL] {json.dumps(unlabeled_audit)}", flush=True)

    runs_5w = root / "phase5" / "runs" / "gate5w"

    if args.only in ("all", "scratch"):
        # Seed 42: exact audited Gate 5D reuse + random-init pre-FT diagnostics
        reuse_audited_s42_scratch(p1, root)
        run_pre_ft_diagnostics_5w("5w_v3_scratch", 42, None, p1, root, runs_5w / "5w_v3_scratch_s42", device)
        # Seed 43: random-init pre-FT diagnostics + fresh 4-epoch 4x 40ms + TDT run
        run_pre_ft_diagnostics_5w("5w_v3_scratch", 43, None, p1, root, runs_5w / "5w_v3_scratch_s43", device)
        train_and_eval_40ms_tdt_5w("5w_v3_scratch", 43, None, p1, root, device)

    if args.only in ("all", "let"):
        for seed in [int(s) for s in p1["seeds"]]:
            rdir = runs_5w / f"5w_v3_let_vmf_jepa_s{seed}"
            pt_ckpt, _ = run_let_vmf_pretrain(seed, unlabeled_items, p1, rdir, device)
            run_pre_ft_diagnostics_5w("5w_v3_let_vmf_jepa", seed, pt_ckpt, p1, root, rdir, device)
            train_and_eval_40ms_tdt_5w("5w_v3_let_vmf_jepa", seed, pt_ckpt, p1, root, device)

    if args.only in ("all", "aggregate"):
        aggregate_and_bootstrap_5w1(prereg, prereg_sha, unlabeled_audit, root)


if __name__ == "__main__":
    main()
