"""Phase 6 — Gate 6C Track 6C.1 Runner (Windows GTX 1650 FP32, $0.00 Cloud).

Strict 2-seed (`42, 43`) `bemtevi v3` frontier on `40h` PT-BR (`train_16a_40h.jsonl`),
4 epochs, `HybridNorMuonPE` + fast batched TDT (`D={0..4}`) + `SC-CTC` at layers `{2, 5}`,
anchored directly against audited Gate 6B champion `6b_sc_ctc` (reused from `phase6/results_6b/utts/`,
never retrained!):

  - Arm 1 (`6c_stateless_hainan`, seeds 42, 43): Clean-room Stateless `Conv1d(k=2)` Predictor
    (`d_pred=384`) + `HAINAN` (`arXiv:2505.23670`) 20% predictor masking, evaluated in BOTH:
      1. Primary AR Stateless TDT mode (FP32, Folded W4A8, CPU B=1 4T `enc_ms` + `dec_ms`)
      2. Diagnostic HAINAN NAR TDT mode (`pred_out = 0`, FP32, Folded W4A8, CPU B=1 4T `enc_ms` + `dec_ms`)
  - Arm 2 (`6c_svformer_canon`, seeds 42, 43): Cross-track Gate 6M transfer — `SVFormer`
    Early-Acoustic Shared-V Highway (`V_l = V_1` for `l in {4,5,6,7}`) + Bidirectional zero-init
    `Canon-D` inside SwiGLU (`14.77M < 15.00M` params, `9.08 MiB < 9.154 MiB` W4A8).

Strict Anti-Leakage: NEVER opens blind test manifests (`fleurs_test.jsonl`, `cv_test.jsonl`).
Saves atomic per-epoch `epoch_resume.pt` after every epoch; compresses committed utterance outputs
as `.json.gz` under `phase6/results_6c/utts/`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bemtevi.v2.metrics_v2 import paired_cluster_bootstrap_v2
from bemtevi.v2.phase5_5d_train_eval import benchmark_cpu_decode_latency, evaluate_v3
from bemtevi.v2.phase5_5w_tdt_fast import chunked_batched_tdt_backward
from bemtevi.v2.phase6_6a_normuon_pe import HybridNorMuonPE
from bemtevi.v2.phase6_6c_stateless_hainan import (
    FastConformerV3StatelessHainanASR,
    benchmark_cpu_decode_latency_hainan,
    build_v3_stateless_hainan_config,
    chunked_batched_tdt_backward_hainan,
    evaluate_v3_hainan_mode,
)
from bemtevi.v2.phase6_6c_svformer_canon import (
    FastConformerV3SVFormerCanonASR,
    build_v3_svformer_canon_config,
)
from bemtevi.v2.run_gate41a import (
    CPUEma,
    DurationBucketBatchSampler,
    Gate41ADataset,
    collate_hybrid,
    cosine_lr_mult,
    seed_everything,
    verify_prereg_sha256,
)
from bemtevi.v2.tokenizer import repo_root


def load_json_maybe_gz(path: Path):
    if path.exists():
        raw = path.read_bytes()
        return json.loads(gzip.decompress(raw).decode("utf-8") if path.suffix == ".gz" else raw.decode("utf-8"))
    gz = path.with_name(path.name + ".gz")
    if gz.exists():
        return json.loads(gzip.decompress(gz.read_bytes()).decode("utf-8"))
    raise FileNotFoundError(f"Missing JSON file: {path} (and {gz})")


def write_json_gz(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
    with gzip.open(path, "wb", compresslevel=6) as f:
        f.write(raw)


def train_and_eval_arm_6c1(
    arm_name: str,
    seed: int,
    prereg_6c1: dict,
    root: Path,
    device: torch.device,
) -> dict:
    """Train & evaluate `6c_stateless_hainan` or `6c_svformer_canon` with exact `6b_sc_ctc` recipe."""
    assert arm_name in ("6c_stateless_hainan", "6c_svformer_canon")
    run_id = f"{arm_name}_s{seed}"
    run_dir = root / "phase6" / "runs" / "gate6c" / run_id
    eval_file = run_dir / "eval_results.json"

    if eval_file.exists():
        print(f"[SKIP] {run_id} already finished -> {eval_file}", flush=True)
        return json.loads(eval_file.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir = root / "data"
    ds_cfg = prereg_6c1["datasets"]
    tr_cfg = prereg_6c1["training"]
    base_cfg = prereg_6c1["model_base_config"]
    sp = spm.SentencePieceProcessor(model_file=str(root / prereg_6c1["tokenizer"]["path"]))
    target_mode = prereg_6c1["tokenizer"]["target_mode"]

    train_ds = Gate41ADataset(
        root / ds_cfg["train_jsonl"],
        sp,
        data_dir,
        target_mode=target_mode,
        aug_prob=float(tr_cfg["aug_prob"]),
        seed=seed,
    )
    val_clean_ds = Gate41ADataset(root / ds_cfg["val_clean_jsonl"], sp, data_dir, target_mode=target_mode)
    val_spk_ds = Gate41ADataset(
        root / ds_cfg["val_spk_jsonl"],
        sp,
        data_dir,
        target_mode=target_mode,
        speaker_eval_seed=int(ds_cfg["val_spk_seed"]),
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

    seed_everything(seed)
    hw40 = int(base_cfg["fold_half_width_40ms"])
    sc_layers = tuple(int(x) for x in base_cfg["sc_layers"])
    ctc_w_final = float(base_cfg["ctc_weight_final"])
    ctc_w_inter = float(base_cfg["ctc_weight_inter_each"])
    hainan_p_mask = float(prereg_6c1["stateless_hainan_config"]["hainan_mask_prob"])

    if arm_name == "6c_stateless_hainan":
        cfg = build_v3_stateless_hainan_config(seed)
        model = FastConformerV3StatelessHainanASR(
            cfg, sc_layers=sc_layers, hainan_mask_prob=hainan_p_mask
        ).to(device)
    else:
        cfg = build_v3_svformer_canon_config(seed)
        sv_cfg = prereg_6c1["svformer_canon_config"]
        model = FastConformerV3SVFormerCanonASR(
            cfg,
            sc_layers=sc_layers,
            sv_source_layer=int(sv_cfg["svformer_shared_v_source_layer"]),
            sv_shared_layers=tuple(int(x) for x in sv_cfg["svformer_shared_v_layers"]),
            canon_kernel=int(sv_cfg["canon_d_kernel_size"]),
        ).to(device)
    seed_everything(seed)

    acct = model.count_params_and_bytes(fold_half_width=hw40)
    muon_params, adamw_params, _ = model.split_optimizer_params()
    dense_params = muon_params + adamw_params

    base_lr_m = float(tr_cfg["lr_muon"])
    base_lr_a = float(tr_cfg["lr_adamw"])
    wd = float(tr_cfg["wd"])

    opt = HybridNorMuonPE(
        muon_params=muon_params,
        adamw_params=adamw_params,
        lr_muon=base_lr_m,
        lr_adamw=base_lr_a,
        normuon_beta2=float(tr_cfg["normuon_beta2"]),
        weight_decay=wd,
    )
    ema = CPUEma(model, decay=float(tr_cfg["ema_decay"]))

    epochs = int(tr_cfg["epochs"])
    grad_accum = int(tr_cfg["grad_accum"])
    max_joint_elems = int(tr_cfg["max_joint_elems"])
    grad_clip_dense = float(tr_cfg["grad_clip_dense"])

    steps_est = 0
    for ep in range(epochs):
        train_sampler.set_epoch(ep)
        steps_est += math.ceil(len(train_sampler) / grad_accum)
    total_steps = steps_est
    warmup_steps = max(1, int(total_steps * float(tr_cfg["warmup_frac"])))

    final_ckpt = run_dir / "final_ema.pt"

    print(
        f"\n=== Gate 6C.1 Run: {run_id} | arm={arm_name} | opt={type(opt).__name__} ===\n"
        f"  Params: active={acct['active_params']/1e6:.4f}M (W4A8={acct['deployed_w4a8_bytes']['total_mib']:.3f} MiB) | "
        f"Train: {len(train_ds):,} clips x {epochs} ep = {total_steps:,} steps",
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
        opt.zero_grad(set_to_none=True)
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
            tgt_lens_l = tgt_lens_i32.long()

            spec_gen = torch.Generator(device="cpu")
            spec_gen.manual_seed(seed * 1_000_003 + global_step * 97 + micro_in_step)

            enc, enc_lens, _, inter_logits = model.encode_with_sc(
                wav, wav_lens_d, apply_specaug=True, specaug_gen=spec_gen
            )

            enc_det = enc.detach().requires_grad_(True)
            inter_dets = [t.detach().requires_grad_(True) for t in inter_logits]

            ctc_logits = model.ctc_head(enc_det)
            ctc_lp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
            ctc_loss_sum = F.ctc_loss(
                ctc_lp, ctc_tgt_d, enc_lens, tgt_lens_l, blank=0, reduction="sum", zero_infinity=True
            )
            finite_ok = bool(torch.isfinite(ctc_loss_sum).item())
            if finite_ok and ctc_w_final > 0.0:
                (ctc_w_final * ctc_loss_sum).backward()

            if finite_ok and inter_dets and ctc_w_inter > 0.0:
                for t_det in inter_dets:
                    lp_i = F.log_softmax(t_det.float(), dim=-1).transpose(0, 1)
                    li_sum = F.ctc_loss(
                        lp_i, ctc_tgt_d, enc_lens, tgt_lens_l, blank=0, reduction="sum", zero_infinity=True
                    )
                    if not bool(torch.isfinite(li_sum).item()):
                        finite_ok = False
                        break
                    (ctc_w_inter * li_sum).backward()
                    del lp_i, li_sum

            trans_sum_val = 0.0
            if finite_ok:
                if isinstance(model, FastConformerV3StatelessHainanASR):
                    h_gen = torch.Generator(device="cpu")
                    h_gen.manual_seed(seed * 2_000_003 + global_step * 193 + micro_in_step * 17)
                    keep_cpu = (torch.rand((wav.size(0), 1, 1), generator=h_gen) >= hainan_p_mask).float()
                    keep_mask = keep_cpu.to(device=device)
                    trans_sum_val, tdt_ok = chunked_batched_tdt_backward_hainan(
                        enc_det,
                        model.pred_net,
                        model.joint_net,
                        rnnt_tgt_d,
                        enc_lens.to(torch.int32),
                        tgt_lens_i32,
                        keep_mask=keep_mask,
                        durations=cfg.tdt_durations,
                        blank=0,
                        max_joint_elems=max_joint_elems,
                    )
                else:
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

            grads_finite = (
                finite_ok
                and enc_det.grad is not None
                and bool(torch.isfinite(enc_det.grad).all().item())
                and all(td.grad is not None and bool(torch.isfinite(td.grad).all().item()) for td in inter_dets)
            )
            if grads_finite:
                torch.autograd.backward(
                    [enc, *inter_logits],
                    [enc_det.grad, *[td.grad for td in inter_dets]],
                )
                step_trans_sum += trans_sum_val
                step_ctc_sum += float(ctc_loss_sum.detach().item())
                step_tok_sum += n_tok
            else:
                skipped_microbatches += 1
                print(f"  [WARN] Non-finite grad at step {global_step}, skipping micro-batch", flush=True)

            del enc, enc_det, inter_logits, inter_dets, ctc_logits, ctc_lp, ctc_loss_sum
            micro_in_step += 1

            if is_step_end:
                if step_tok_sum > 0:
                    inv_tok = 1.0 / float(step_tok_sum)
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.mul_(inv_tok)
                    mult = cosine_lr_mult(global_step, total_steps, warmup_steps, min_mult=float(tr_cfg["min_lr_mult"]))
                    opt.param_groups[0]["lr"] = base_lr_m * mult
                    opt.param_groups[1]["lr"] = base_lr_a * mult
                    torch.nn.utils.clip_grad_norm_(dense_params, grad_clip_dense)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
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
                    opt.zero_grad(set_to_none=True)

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
            cur_vram_res = round(
                max(prev_peak_vram_res, torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0),
                1,
            )
            cur_vram_alloc = round(
                max(prev_peak_vram_alloc, torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0),
                1,
            )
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
    vram_peak_res = round(
        max(prev_peak_vram_res, torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0), 1
    )
    vram_peak_alloc = round(
        max(prev_peak_vram_alloc, torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0), 1
    )

    bk = ema.swap_into(model)
    torch.save({"cfg": asdict(cfg), "arm": arm_name, "seed": seed, "state_dict": model.state_dict()}, final_ckpt)

    # 1. FP32 eval (primary)
    fp32_eval, fp32_utts = {}, {}
    for split_name, loader in [
        ("val_clean", val_clean_loader),
        ("val_spk", val_spk_loader),
        ("dev_multidomain", dev_md_loader),
    ]:
        s, u = evaluate_v3(model, loader, sp, device)
        fp32_eval[split_name] = s
        fp32_utts[split_name] = u

    # Diagnostic HAINAN NAR FP32 eval
    nar_fp32_eval, nar_fp32_utts = {}, {}
    if isinstance(model, FastConformerV3StatelessHainanASR):
        for split_name, loader in [
            ("val_clean", val_clean_loader),
            ("val_spk", val_spk_loader),
            ("dev_multidomain", dev_md_loader),
        ]:
            s, u = evaluate_v3_hainan_mode(model, loader, sp, device, nar_mode=True)
            nar_fp32_eval[split_name] = s
            nar_fp32_utts[split_name] = u

    # 2. Fold STU -> Conv1d(k=125) & verify fold parity
    folded = model.fold_v3_for_export(half_width=hw40).to(device).eval()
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

    # 3. Folded W4A8 eval (primary + NAR diagnostic for HAINAN)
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

    nar_w4a8_eval, nar_w4a8_utts = {}, {}
    if isinstance(folded, FastConformerV3StatelessHainanASR):
        for split_name, loader in [
            ("val_clean", val_clean_loader),
            ("val_spk", val_spk_loader),
            ("dev_multidomain", dev_md_loader),
        ]:
            s, u = evaluate_v3_hainan_mode(folded, loader, sp, device, nar_mode=True)
            nar_w4a8_eval[split_name] = s
            nar_w4a8_utts[split_name] = u

    # 4. Real CPU B=1 decode latency (4T, decomposed into enc_ms + dec_ms!)
    folded_cpu = folded.to("cpu").eval()
    folded_cpu.set_qat(False, int4_engram=False)
    lat_cfg = prereg_6c1["evaluation"]["cpu_latency_bench"]
    cpu_lat = benchmark_cpu_decode_latency(
        folded_cpu,
        val_clean_ds,
        sp,
        n_clips=int(lat_cfg["n_clips"]),
        warmup_clips=int(lat_cfg["warmup_clips"]),
        num_threads=int(lat_cfg["num_threads"]),
    )
    cpu_lat_nar = None
    if isinstance(folded_cpu, FastConformerV3StatelessHainanASR):
        cpu_lat_nar = benchmark_cpu_decode_latency_hainan(
            folded_cpu,
            val_clean_ds,
            sp,
            n_clips=int(lat_cfg["n_clips"]),
            warmup_clips=int(lat_cfg["warmup_clips"]),
            num_threads=int(lat_cfg["num_threads"]),
            nar_mode=True,
        )

    ema.restore(model, bk)
    total_elapsed = round(elapsed_prev_sec + (time.perf_counter() - t0), 1)

    extra_diag: dict = {
        "sc_proj_weight_norms": {k: round(float(m.weight.norm().item()), 4) for k, m in model.sc_projs.items()}
    }
    if isinstance(model, FastConformerV3SVFormerCanonASR):
        with torch.no_grad():
            extra_diag["canon_d_weight_norms"] = {
                f"b{i}_ffn1": round(float(blk.ffn1.canon_d.weight.norm().item()), 4)
                for i, blk in enumerate(model.blocks)
            }
            extra_diag["canon_d_ffn2_weight_norms"] = {
                f"b{i}_ffn2": round(float(blk.ffn2.canon_d.weight.norm().item()), 4)
                for i, blk in enumerate(model.blocks)
            }

    result = {
        "run_id": run_id,
        "arm": arm_name,
        "seed": seed,
        "optimizer": type(opt).__name__,
        "cfg": asdict(cfg),
        "params_and_bytes": acct,
        "total_steps": global_step,
        "skipped_microbatches": skipped_microbatches,
        "train_elapsed_sec": train_elapsed,
        "total_elapsed_sec": total_elapsed,
        "peak_vram_reserved_mib": vram_peak_res,
        "peak_vram_allocated_mib": vram_peak_alloc,
        "fold_half_width_40ms": hw40,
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
        "nar_diagnostic": (
            {
                "fp32": nar_fp32_eval,
                "fold_w4a8": nar_w4a8_eval,
                "cpu_decode_latency": cpu_lat_nar,
            }
            if isinstance(model, FastConformerV3StatelessHainanASR)
            else None
        ),
        "extra_diagnostics": extra_diag,
        "history": history,
    }
    eval_file.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    write_json_gz(run_dir / "fp32_utts.json.gz", fp32_utts)
    write_json_gz(run_dir / "w4a8_utts.json.gz", w4a8_utts)
    if nar_fp32_utts:
        write_json_gz(run_dir / "nar_fp32_utts.json.gz", nar_fp32_utts)
        write_json_gz(run_dir / "nar_w4a8_utts.json.gz", nar_w4a8_utts)
    if resume_ckpt.exists():
        resume_ckpt.unlink()

    print(
        f"=== DONE {run_id} (train={train_elapsed/60:.1f}m, peakVRAM={vram_peak_res:.0f}MiB) ===\n"
        f"  FP32 : clean={fp32_eval['val_clean']['norm_wer_pct']:.2f}% (foldFP32={fold_fp32_val_clean['norm_wer_pct']:.2f}%) | "
        f"spk={fp32_eval['val_spk']['norm_wer_pct']:.2f}% | devMD={fp32_eval['dev_multidomain']['norm_wer_pct']:.2f}%\n"
        f"  W4A8 : clean={w4a8_eval['val_clean']['norm_wer_pct']:.2f}% | spk={w4a8_eval['val_spk']['norm_wer_pct']:.2f}% | devMD={w4a8_eval['dev_multidomain']['norm_wer_pct']:.2f}%\n"
        f"  CPU  : {cpu_lat['total_ms_per_clip']:.1f} ms/clip ({cpu_lat['xrt']:.1f}x RT | enc={cpu_lat['encode_ms_per_clip']:.1f} ms, dec={cpu_lat['decode_ms_per_clip']:.1f} ms)",
        flush=True,
    )
    if cpu_lat_nar is not None:
        print(
            f"  NAR  : FP32 clean={nar_fp32_eval['val_clean']['norm_wer_pct']:.2f}% | W4A8 clean={nar_w4a8_eval['val_clean']['norm_wer_pct']:.2f}% | "
            f"CPU={cpu_lat_nar['total_ms_per_clip']:.1f} ms (dec={cpu_lat_nar['decode_ms_per_clip']:.1f} ms, {cpu_lat_nar['xrt']:.1f}x RT)",
            flush=True,
        )
    del model, folded, folded_cpu, opt, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def aggregate_and_bootstrap_6c1(prereg: dict, prereg_sha: str, root: Path) -> dict:
    p1 = prereg["track_6c1"]
    seeds = [int(s) for s in p1["seeds"]]
    splits = ("val_clean", "val_spk", "dev_multidomain")
    n_boot = int(p1["evaluation"]["bootstrap_resamples"])
    b_seed = int(p1["evaluation"]["bootstrap_seed"])

    runs_6c = root / "phase6" / "runs" / "gate6c"
    utts_6b = root / "phase6" / "results_6b" / "utts"
    out_dir = root / "phase6" / "results_6c"
    utts_out = out_dir / "utts"
    out_dir.mkdir(parents=True, exist_ok=True)
    utts_out.mkdir(parents=True, exist_ok=True)

    arms_6c = ["6c_stateless_hainan", "6c_svformer_canon"]
    per_run = {}
    utts_fp32 = {}
    utts_w4a8 = {}

    for arm in arms_6c:
        for s in seeds:
            rid = f"{arm}_s{s}"
            rdir = runs_6c / rid
            per_run[rid] = json.loads((rdir / "eval_results.json").read_text(encoding="utf-8"))
            u_fp = load_json_maybe_gz(rdir / "fp32_utts.json.gz")
            u_w4 = load_json_maybe_gz(rdir / "w4a8_utts.json.gz")
            utts_fp32[rid] = u_fp
            utts_w4a8[rid] = u_w4
            write_json_gz(utts_out / f"{rid}_fp32_utts.json.gz", u_fp)
            write_json_gz(utts_out / f"{rid}_w4a8_utts.json.gz", u_w4)
            if arm == "6c_stateless_hainan":
                u_nfp = load_json_maybe_gz(rdir / "nar_fp32_utts.json.gz")
                u_nw4 = load_json_maybe_gz(rdir / "nar_w4a8_utts.json.gz")
                utts_fp32[f"6c_hainan_nar_s{s}"] = u_nfp
                utts_w4a8[f"6c_hainan_nar_s{s}"] = u_nw4
                write_json_gz(utts_out / f"6c_hainan_nar_s{s}_fp32_utts.json.gz", u_nfp)
                write_json_gz(utts_out / f"6c_hainan_nar_s{s}_w4a8_utts.json.gz", u_nw4)

    # Load audited Gate 6B `6b_sc_ctc` baseline utterances directly (NEVER retrain!)
    for s in seeds:
        rid_6b = f"6b_sc_ctc_s{s}"
        utts_fp32[rid_6b] = load_json_maybe_gz(utts_6b / f"{rid_6b}_fp32_utts.json.gz")
        utts_w4a8[rid_6b] = load_json_maybe_gz(utts_6b / f"{rid_6b}_w4a8_utts.json.gz")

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
        "6c_stateless_hainan_vs_6b_sc_ctc": _run_pair_boot("6b_sc_ctc", "6c_stateless_hainan"),
        "6c_svformer_canon_vs_6b_sc_ctc": _run_pair_boot("6b_sc_ctc", "6c_svformer_canon"),
        "6c_stateless_hainan_vs_6c_svformer_canon": _run_pair_boot("6c_svformer_canon", "6c_stateless_hainan"),
        "6c_hainan_nar_vs_6c_stateless_hainan": _run_pair_boot("6c_stateless_hainan", "6c_hainan_nar"),
        "6c_hainan_nar_vs_6b_sc_ctc": _run_pair_boot("6b_sc_ctc", "6c_hainan_nar"),
    }

    anchor = p1["baseline_anchor_reused"]
    anchor_tot_ms = float(anchor["cpu_total_ms_per_clip"])
    anchor_dec_ms = float(anchor["cpu_decode_ms_per_clip"])
    arm_means = {}

    for arm in arms_6c:
        runs_a = [per_run[f"{arm}_s{s}"] for s in seeds]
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
        tot_ms = round(float(np.mean([r["cpu_decode_latency"]["total_ms_per_clip"] for r in runs_a])), 2)
        enc_ms = round(float(np.mean([r["cpu_decode_latency"]["encode_ms_per_clip"] for r in runs_a])), 2)
        dec_ms = round(float(np.mean([r["cpu_decode_latency"]["decode_ms_per_clip"] for r in runs_a])), 2)
        tot_speedup = round(100.0 * (anchor_tot_ms - tot_ms) / anchor_tot_ms, 2)
        dec_speedup = round(100.0 * (anchor_dec_ms - dec_ms) / anchor_dec_ms, 2)
        am["cpu_latency_mean"] = {
            "total_ms_per_clip": tot_ms,
            "encode_ms_per_clip": enc_ms,
            "decode_ms_per_clip": dec_ms,
            "xrt": round(float(np.mean([r["cpu_decode_latency"]["xrt"] for r in runs_a])), 2),
            "total_speedup_vs_6b_sc_ctc_pct": tot_speedup,
            "overhead_vs_6b_sc_ctc_pct": round(-tot_speedup, 2),
            "dec_speedup_vs_6b_sc_ctc_pct": dec_speedup,
            "frames_eval_ratio": round(float(np.mean([r["cpu_decode_latency"]["frames_eval_ratio"] for r in runs_a])), 4),
        }
        if arm == "6c_stateless_hainan":
            nar_tot = round(float(np.mean([r["nar_diagnostic"]["cpu_decode_latency"]["total_ms_per_clip"] for r in runs_a])), 2)
            nar_dec = round(float(np.mean([r["nar_diagnostic"]["cpu_decode_latency"]["decode_ms_per_clip"] for r in runs_a])), 2)
            am["nar_diagnostic_mean"] = {
                "fp32_val_clean_wer": round(float(np.mean([r["nar_diagnostic"]["fp32"]["val_clean"]["norm_wer_pct"] for r in runs_a])), 2),
                "w4a8_val_clean_wer": round(float(np.mean([r["nar_diagnostic"]["fold_w4a8"]["val_clean"]["norm_wer_pct"] for r in runs_a])), 2),
                "cpu_total_ms_per_clip": nar_tot,
                "cpu_decode_ms_per_clip": nar_dec,
                "cpu_xrt": round(float(np.mean([r["nar_diagnostic"]["cpu_decode_latency"]["xrt"] for r in runs_a])), 2),
                "dec_speedup_vs_6b_sc_ctc_pct": round(100.0 * (anchor_dec_ms - nar_dec) / anchor_dec_ms, 2),
                "dec_speedup_vs_ar_stateless_pct": round(100.0 * (dec_ms - nar_dec) / max(1e-6, dec_ms), 2),
            }
        am["train_elapsed_min_mean"] = round(float(np.mean([r["train_elapsed_sec"] / 60.0 for r in runs_a])), 1)
        am["peak_vram_max_mib"] = round(float(max(r["peak_vram_reserved_mib"] for r in runs_a)), 1)
        am["active_params"] = int(runs_a[0]["params_and_bytes"]["active_params"])
        am["deployed_w4a8_mib"] = float(runs_a[0]["params_and_bytes"]["deployed_w4a8_bytes"]["total_mib"])
        arm_means[arm] = am

    # Pre-registered Verdict H6C.1a (`6c_stateless_hainan` vs `6b_sc_ctc`)
    h1a = p1["hypotheses"]["H6C_1a_stateless_hainan"]
    b_sh_fp = bootstraps["6c_stateless_hainan_vs_6b_sc_ctc"]["fp32"]["pooled_3split"]["norm_wer"]
    b_sh_w4 = bootstraps["6c_stateless_hainan_vs_6b_sc_ctc"]["fold_w4a8"]["pooled_3split"]["norm_wer"]
    sh_lat = arm_means["6c_stateless_hainan"]["cpu_latency_mean"]
    sh_w4_mib = arm_means["6c_stateless_hainan"]["deployed_w4a8_mib"]

    sh_wer_win = (
        (b_sh_fp["diff_b_minus_a"] <= h1a["wer_win_pp"] and b_sh_fp["p_value_two_sided"] < h1a["max_p_value"] and b_sh_w4["diff_b_minus_a"] <= h1a["wer_win_max_other_regress_pp"])
        or (b_sh_w4["diff_b_minus_a"] <= h1a["wer_win_pp"] and b_sh_w4["p_value_two_sided"] < h1a["max_p_value"] and b_sh_fp["diff_b_minus_a"] <= h1a["wer_win_max_other_regress_pp"])
    )
    sh_pareto_win = (
        b_sh_fp["diff_b_minus_a"] <= h1a["pareto_max_wer_regress_pp"]
        and b_sh_w4["diff_b_minus_a"] <= h1a["pareto_max_wer_regress_pp"]
        and sh_lat["dec_speedup_vs_6b_sc_ctc_pct"] >= h1a["pareto_min_dec_speedup_pct"]
        and sh_lat["total_ms_per_clip"] < h1a["pareto_max_total_cpu_ms"]
        and sh_w4_mib < h1a["pareto_max_w4a8_mib"]
    )
    sh_promote = bool(sh_wer_win or sh_pareto_win)
    sh_cond = bool(
        (not sh_promote)
        and (
            (
                sh_lat["dec_speedup_vs_6b_sc_ctc_pct"] >= h1a["pareto_min_dec_speedup_pct"]
                and max(b_sh_fp["diff_b_minus_a"], b_sh_w4["diff_b_minus_a"]) <= h1a["conditional_max_wer_regress_pp"]
            )
            or (h1a["conditional_wer_gain_lo_pp"] <= b_sh_fp["diff_b_minus_a"] <= h1a["conditional_wer_gain_hi_pp"])
            or (h1a["conditional_wer_gain_lo_pp"] <= b_sh_w4["diff_b_minus_a"] <= h1a["conditional_wer_gain_hi_pp"])
        )
    )

    # Pre-registered Verdict H6C.1b (`6c_svformer_canon` vs `6b_sc_ctc`)
    h1b = p1["hypotheses"]["H6C_1b_svformer_canon"]
    b_sv_fp = bootstraps["6c_svformer_canon_vs_6b_sc_ctc"]["fp32"]["pooled_3split"]["norm_wer"]
    b_sv_w4 = bootstraps["6c_svformer_canon_vs_6b_sc_ctc"]["fold_w4a8"]["pooled_3split"]["norm_wer"]
    sv_lat = arm_means["6c_svformer_canon"]["cpu_latency_mean"]
    sv_smaller = arm_means["6c_svformer_canon"]["active_params"] < anchor["active_params"]

    sv_promote = bool(
        (
            (b_sv_fp["diff_b_minus_a"] <= h1b["min_gain_pp"] and b_sv_fp["p_value_two_sided"] < h1b["max_p_value"] and b_sv_w4["diff_b_minus_a"] <= h1b["max_other_regress_pp"])
            or (b_sv_w4["diff_b_minus_a"] <= h1b["min_gain_pp"] and b_sv_w4["p_value_two_sided"] < h1b["max_p_value"] and b_sv_fp["diff_b_minus_a"] <= h1b["max_other_regress_pp"])
        )
        and sv_lat["overhead_vs_6b_sc_ctc_pct"] <= h1b["max_cpu_latency_overhead_pct"]
    )
    sv_cond = bool(
        (not sv_promote)
        and (
            (b_sv_w4["diff_b_minus_a"] <= h1b["min_gain_pp"] and b_sv_w4["p_value_two_sided"] < h1b["max_p_value"] and b_sv_fp["diff_b_minus_a"] <= 0.35)
            or (
                sv_smaller
                and (
                    (h1b["conditional_trend_lo_pp"] <= b_sv_fp["diff_b_minus_a"] <= h1b["conditional_trend_hi_pp"])
                    or (h1b["conditional_trend_lo_pp"] <= b_sv_w4["diff_b_minus_a"] <= h1b["conditional_trend_hi_pp"])
                )
            )
        )
    )

    summary = {
        "prereg_sha256": prereg_sha,
        "baseline_anchor": anchor,
        "arm_means": arm_means,
        "bootstraps_10k": bootstraps,
        "verdicts": {
            "H6C_1a_stateless_hainan": {
                "passed": sh_promote,
                "wer_win": bool(sh_wer_win),
                "decoder_pareto_win": bool(sh_pareto_win),
                "verdict": "PROMOTE" if sh_promote else ("CONDITIONAL" if sh_cond else "DROP"),
                "fp32_vs_6b_sc_ctc_pp": b_sh_fp["diff_b_minus_a"],
                "fp32_vs_6b_sc_ctc_p": b_sh_fp["p_value_two_sided"],
                "w4a8_vs_6b_sc_ctc_pp": b_sh_w4["diff_b_minus_a"],
                "w4a8_vs_6b_sc_ctc_p": b_sh_w4["p_value_two_sided"],
                "cpu_total_ms_per_clip": sh_lat["total_ms_per_clip"],
                "cpu_dec_ms_per_clip": sh_lat["decode_ms_per_clip"],
                "dec_speedup_pct": sh_lat["dec_speedup_vs_6b_sc_ctc_pct"],
                "deployed_w4a8_mib": sh_w4_mib,
                "nar_fp32_vs_ar_pp": bootstraps["6c_hainan_nar_vs_6c_stateless_hainan"]["fp32"]["pooled_3split"]["norm_wer"]["diff_b_minus_a"],
                "nar_w4a8_vs_ar_pp": bootstraps["6c_hainan_nar_vs_6c_stateless_hainan"]["fold_w4a8"]["pooled_3split"]["norm_wer"]["diff_b_minus_a"],
            },
            "H6C_1b_svformer_canon": {
                "passed": sv_promote,
                "verdict": "PROMOTE" if sv_promote else ("CONDITIONAL" if sv_cond else "DROP"),
                "fp32_vs_6b_sc_ctc_pp": b_sv_fp["diff_b_minus_a"],
                "fp32_vs_6b_sc_ctc_p": b_sv_fp["p_value_two_sided"],
                "w4a8_vs_6b_sc_ctc_pp": b_sv_w4["diff_b_minus_a"],
                "w4a8_vs_6b_sc_ctc_p": b_sv_w4["p_value_two_sided"],
                "cpu_total_ms_per_clip": sv_lat["total_ms_per_clip"],
                "cpu_overhead_pct": sv_lat["overhead_vs_6b_sc_ctc_pct"],
                "active_params": arm_means["6c_svformer_canon"]["active_params"],
                "deployed_w4a8_mib": arm_means["6c_svformer_canon"]["deployed_w4a8_mib"],
            },
        },
        "per_run_summary": per_run,
    }
    out_path = out_dir / "track6c1_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\nSaved Track 6C.1 summary -> {out_path}", flush=True)
    print("H6C.1a (Stateless HAINAN):", json.dumps(summary["verdicts"]["H6C_1a_stateless_hainan"]), flush=True)
    print("H6C.1b (SVFormer + Canon-D):", json.dumps(summary["verdicts"]["H6C_1b_svformer_canon"]), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 6C Track 6C.1: 2-Seed Stateless HAINAN-TDT & SVFormer/Canon-D")
    ap.add_argument(
        "--only",
        type=str,
        default="all",
        choices=["all", "hainan", "svformer", "hainan_s42", "hainan_s43", "svformer_s42", "svformer_s43", "aggregate"],
    )
    args = ap.parse_args()

    root = repo_root()
    prereg, prereg_sha = verify_prereg_sha256(
        root / "phase6" / "gate6c_prereg.json",
        root / "phase6" / "gate6c_prereg.sha256",
    )
    print(f"[PREREG LOCKED] gate6c_prereg.json SHA-256 = {prereg_sha}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(prereg["hardware"]["cuda_memory_fraction"]), device=0)
        print(f"[CUDA] {torch.cuda.get_device_name(0)} | mem_frac={prereg['hardware']['cuda_memory_fraction']}", flush=True)

    p1 = prereg["track_6c1"]

    if args.only in ("all", "hainan", "hainan_s42"):
        train_and_eval_arm_6c1("6c_stateless_hainan", 42, p1, root, device)
    if args.only in ("all", "hainan", "hainan_s43"):
        train_and_eval_arm_6c1("6c_stateless_hainan", 43, p1, root, device)
    if args.only in ("all", "svformer", "svformer_s42"):
        train_and_eval_arm_6c1("6c_svformer_canon", 42, p1, root, device)
    if args.only in ("all", "svformer", "svformer_s43"):
        train_and_eval_arm_6c1("6c_svformer_canon", 43, p1, root, device)
    if args.only in ("all", "aggregate"):
        aggregate_and_bootstrap_6c1(prereg, prereg_sha, root)


if __name__ == "__main__":
    main()
