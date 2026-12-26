"""Gate 4.1C: Runpod Cloud BF16/FP32 Multi-Epoch Trainer + Universal Scaling Law Pilot + Auto-Shutdown Safeguard.

Supports:
1. Streaming `.tar` WebDataset shards (Opus/OGG/FLAC/WAV decoded via `soundfile` in memory) AND local `.jsonl` manifests.
2. BF16 AMP (`--amp bf16` for RTX 4090/5090/H100) AND pure FP32 (`--amp fp32` for GTX 1650),
   `--compile` (`torch.compile`) toggle with safe `_orig_mod` unwrapping for Fisher/EMA/checkpoints (fixes H3!).
3. Detached-encoder sub-batched `max_joint_elems` chunking so long utterances never OOM (fixes M2!).
4. Universal Scaling Law pilot mode (`--pilot-steps`) logging exact `(N, D, lr, wd, val_loss, val_wer)`
   and computing `eta(T) = eta_ref / sqrt(T)`, `lambda(T) = lambda_ref / sqrt(T)` extrapolations.
5. Complete 3-stage pipeline (`--stage 1|2|3|all`, zero hardcoded `phase2/` paths — fixes H2!):
   - Stage 1: FP32/BF16 + Epoch-1 self-loss outlier logging (`outlier_clips.jsonl`)
   - Fold `k=63` + `direct_ag` (`fold_v2_for_export`)
   - Stage 2: `{2,4,8}`-bit Exact DP MCKP QAT (`--mckp-budget-ratio`)
   - Stage 3: `ISO-Muon + MAPO + MaxRL` WER-RL polish (saving `stage3_rl.pt`!)
   - Real binary ONNX export (`mckp_onnx.py`)
   - Incremental HF checkpoint push (`--hf-ckpt-repo`)
   - Completion/crash sentinel (`RUN_COMPLETE.json` / `RUN_CRASHED.json`) + hardened Runpod REST API
     auto-shutdown safeguard (`data=b"{}"`, explicit `User-Agent`, `--runpod-terminate-on-exit` for $0.00/hr!).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import tarfile
import time
import traceback
import urllib.request
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sentencepiece as spm
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from huggingface_hub import HfApi
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from bemtevi.train.muon import HybridMuon
from bemtevi.v2.augment_v2 import make_disjoint_noisy_view
from bemtevi.v2.mckp_onnx import (
    ORT_NATIVE_BITS,
    compute_encoder_fisher_sensitivity,
    ort_matmul_nbits_bytes,
    run_gate41b_mckp,
    solve_exact_dp_mckp,
)
from bemtevi.v2.model_v2 import FastConformerV2ASR, QATLinear, V2Config
from bemtevi.v2.run_gate41a import (
    CPUEma,
    DurationBucketBatchSampler,
    Gate41ADataset,
    collate_hybrid,
    cosine_lr_mult,
    evaluate_v2,
    seed_everything,
)
from bemtevi.v2.text_norm import normalize_ptbr_truecase
from bemtevi.v2.tokenizer import SAMPLE_RATE, frames_8x, repo_root
from bemtevi.v2.wer_rl import run_wer_rl_smoke_test


def _unwrap_model(m: nn.Module) -> FastConformerV2ASR:
    """Unwrap torch.compile OptimizedModule (`_orig_mod`) so Fisher, EMA, and checkpoints stay clean (fixes H3!)."""
    while hasattr(m, "_orig_mod"):
        m = m._orig_mod
    return m  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 1. Streaming WebDataset (.tar) Reader for Opus/OGG/FLAC/WAV Shards
# ---------------------------------------------------------------------------

class GPUEma:
    """Fast on-GPU EMA using fused foreach ops (~0.2 ms/step for 98M params, ~392 MiB VRAM)."""

    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
        self.decay = float(decay)
        self.shadow = {
            k: v.detach().float().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        one_minus_d = 1.0 - d
        sd = model.state_dict()
        keys = list(self.shadow.keys())
        sh_list = [self.shadow[k] for k in keys]
        src_list = [sd[k].detach().float() for k in keys]
        torch._foreach_mul_(sh_list, d)
        torch._foreach_add_(sh_list, src_list, alpha=one_minus_d)

    @torch.no_grad()
    def swap_into(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup = {}
        sd = model.state_dict()
        for k, s in self.shadow.items():
            backup[k] = sd[k].detach().clone()
            sd[k].copy_(s.to(device=sd[k].device, dtype=sd[k].dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        sd = model.state_dict()
        for k, b in backup.items():
            sd[k].copy_(b.to(device=sd[k].device, dtype=sd[k].dtype))

    def cpu_shadow(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}


class WebDatasetTarASR(IterableDataset):
    """Multi-worker, duration-bucketed streaming `.tar` WebDataset reader (Vorbis/Opus/FLAC/WAV)."""

    def __init__(
        self,
        shard_paths: list[Path],
        sp: spm.SentencePieceProcessor,
        aug_prob: float = 0.40,
        seed: int = 42,
        shuffle_shards: bool = True,
        max_batch_sec: float = 192.0,
        max_batch_size: int = 32,
        bucket_buffer: int = 512,
        drop_texts: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.shard_paths = list(shard_paths)
        self.sp = sp
        self.aug_prob = float(aug_prob)
        self.seed = int(seed)
        self.shuffle_shards = bool(shuffle_shards)
        self.max_batch_sec = float(max_batch_sec)
        self.max_batch_size = int(max_batch_size)
        self.bucket_buffer = int(bucket_buffer)
        self.drop_texts: set[str] = set(drop_texts) if drop_texts else set()
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_drop_texts(self, drop_texts: set[str]) -> None:
        self.drop_texts = set(drop_texts)

    def _emit_bucketed_batches(self, buf: list[tuple[np.ndarray, list[int], str]], rng_b: random.Random):
        buf.sort(key=lambda x: len(x[0]))
        batches: list[list[tuple[np.ndarray, list[int], str]]] = []
        cur: list[tuple[np.ndarray, list[int], str]] = []
        cur_max_sec = 0.0
        for item in buf:
            sec = len(item[0]) / float(SAMPLE_RATE)
            new_max = max(cur_max_sec, sec)
            if cur and (len(cur) >= self.max_batch_size or (len(cur) + 1) * new_max > self.max_batch_sec):
                batches.append(cur)
                cur = [item]
                cur_max_sec = sec
            else:
                cur.append(item)
                cur_max_sec = new_max
        if cur:
            batches.append(cur)
        rng_b.shuffle(batches)
        for b in batches:
            yield collate_hybrid(b)

    def __iter__(self):
        shards = list(self.shard_paths)
        if self.shuffle_shards:
            rng_s = random.Random(self.seed + self.epoch * 1009)
            rng_s.shuffle(shards)
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        n_workers = wi.num_workers if wi is not None else 1
        my_shards = shards[wid::n_workers]
        rng_np = np.random.default_rng(self.seed * 1_000_003 + self.epoch * 99_991 + wid * 7919)
        rng_b = random.Random(self.seed * 31 + self.epoch * 997 + wid * 131)

        buf: list[tuple[np.ndarray, list[int], str]] = []
        for spath in my_shards:
            pending_audio: dict[str, bytes] = {}
            pending_meta: dict[str, dict] = {}
            try:
                tf = tarfile.open(spath, "r")
            except Exception:
                continue
            with tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    stem = member.name.rsplit(".", 1)[0]
                    ext = member.name.rsplit(".", 1)[-1].lower()
                    if ext == "json":
                        pending_meta[stem] = json.loads(raw.decode("utf-8"))
                    else:
                        pending_audio[stem] = raw

                    if stem in pending_audio and stem in pending_meta:
                        aud_bytes = pending_audio.pop(stem)
                        meta = pending_meta.pop(stem)
                        txt = normalize_ptbr_truecase(meta.get("text", ""))
                        if not txt:
                            continue
                        if self.drop_texts and txt in self.drop_texts:
                            continue
                        try:
                            wav, sr = sf.read(io.BytesIO(aud_bytes), dtype="float32", always_2d=False)
                        except Exception:
                            continue
                        if wav.ndim > 1:
                            wav = wav.mean(axis=-1)
                        if sr != SAMPLE_RATE:
                            from bemtevi.v2.cloud_prep import resample_to_16k
                            wav = resample_to_16k(wav, sr)
                        ids = self.sp.encode(txt, out_type=int)
                        if not ids or frames_8x(len(wav)) < len(ids):
                            continue
                        if self.aug_prob > 0.0 and rng_np.random() < self.aug_prob:
                            wav = make_disjoint_noisy_view(wav, sr=SAMPLE_RATE, rng=rng_np)
                        buf.append((wav.astype(np.float32), ids, txt))
                        if len(buf) >= self.bucket_buffer:
                            yield from self._emit_bucketed_batches(buf, rng_b)
                            buf = []
        if buf:
            yield from self._emit_bucketed_batches(buf, rng_b)


# ---------------------------------------------------------------------------
# 2. Runpod Auto-Shutdown Safeguard & Incremental HF Checkpoint Push
# ---------------------------------------------------------------------------

def trigger_runpod_stop_on_exit(terminate: bool = False) -> dict:
    """Stop or terminate the current Runpod Pod via REST API (uses explicit JSON body + User-Agent; fixes M2!).

    Note: Stopping still bills disk storage; use `terminate=True` (`--runpod-terminate-on-exit`)
    after HF checkpoint upload completes to guarantee $0.00/hr ongoing cost!
    """
    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    if not api_key or not pod_id:
        return {"called": False, "reason": "RUNPOD_API_KEY or RUNPOD_POD_ID not set"}
    url = f"https://rest.runpod.io/v1/pods/{pod_id}" + ("" if terminate else "/stop")
    method = "DELETE" if terminate else "POST"
    body = None if terminate else b"{}"
    req = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "bemtevi-v2-cloud/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return {"called": True, "method": method, "status": resp.status, "pod_id": pod_id, "zero_ongoing_cost": bool(terminate)}
    except Exception as e:
        return {"called": True, "method": method, "error": str(e), "pod_id": pod_id}


_HF_REPOS_READY: set[str] = set()


def push_ckpt_to_hf(ckpt_path: Path, hf_repo: str, path_in_repo: str) -> bool:
    if not hf_repo:
        return False
    api = HfApi()
    if hf_repo not in _HF_REPOS_READY:
        api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
        _HF_REPOS_READY.add(hf_repo)
    for attempt in range(3):
        try:
            api.upload_file(path_or_fileobj=str(ckpt_path), path_in_repo=path_in_repo, repo_id=hf_repo, repo_type="model")
            return True
        except Exception as e:
            if attempt == 2:
                print(f"[HF WARN] Failed pushing {path_in_repo} after 3 tries: {e}", flush=True)
                return False
            time.sleep(5 * (attempt + 1))
    return False


# ---------------------------------------------------------------------------
# 3. Main Cloud Trainer (Stage 1 / Pilot / Stage 2 MCKP QAT / Stage 3 RL / All)
# ---------------------------------------------------------------------------

def _save_atomic_ckpt(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _build_train_loader(args: argparse.Namespace, sp: spm.SentencePieceProcessor):
    if args.tar_dir:
        shards = sorted(Path(args.tar_dir).glob("*.tar"))
        assert len(shards) > 0, f"No .tar shards found in {args.tar_dir}"
        nw = min(int(args.num_workers), len(shards))
        ds = WebDatasetTarASR(
            shards,
            sp,
            aug_prob=args.aug_prob,
            seed=args.seed,
            max_batch_sec=args.max_batch_sec,
            max_batch_size=args.batch_size,
            bucket_buffer=args.bucket_buffer,
        )
        kw = {"num_workers": nw, "batch_size": None, "pin_memory": torch.cuda.is_available()}
        if nw > 0:
            kw["prefetch_factor"] = 2
            kw["persistent_workers"] = False
        loader = DataLoader(ds, **kw)
        return ds, None, loader, True
    data_dir = Path(args.data_dir)
    ds = Gate41ADataset(Path(args.train_jsonl), sp, data_dir, target_mode="truecase", aug_prob=args.aug_prob, seed=args.seed)
    sampler = DurationBucketBatchSampler(ds.lengths, max_batch_sec=args.max_batch_sec, max_batch_size=args.batch_size, shuffle=True, seed=args.seed)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_hybrid, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
    return ds, sampler, loader, False


def _run_sgd_stage(
    args: argparse.Namespace,
    stage_label: str,
    raw_model: FastConformerV2ASR,
    train_ds,
    train_sampler,
    train_loader: DataLoader,
    is_iterable: bool,
    val_loader: DataLoader | None,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    run_dir: Path,
    max_steps_override: int = 0,
    epochs_override: int = 0,
) -> tuple[Path, dict]:
    use_bf16 = (args.amp == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported())
    autocast_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 else nullcontext

    # Compile encode_from_feats (dynamic=True for variable-length speech) while keeping raw_model unwrapped for EMA/state_dict!
    encode_fn = (
        torch.compile(raw_model.encode_from_feats, dynamic=True)
        if (args.compile and hasattr(torch, "compile"))
        else raw_model.encode_from_feats
    )
    muon_params, adamw_params = raw_model.split_muon_adamw_params()
    opt = HybridMuon(muon_params, adamw_params, lr_muon=args.lr_muon, lr_adamw=args.lr_adamw, weight_decay=args.wd)
    use_gpu_ema = (device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory > 8 * 1024**3)
    ema = GPUEma(raw_model, decay=args.ema_decay) if use_gpu_ema else CPUEma(raw_model, decay=args.ema_decay)

    global_step = 0
    start_epoch = 0
    last_ckpt = run_dir / f"{stage_label}_last.pt"
    if stage_label == "stage1" and not last_ckpt.exists() and (run_dir / "last.pt").exists():
        last_ckpt = run_dir / "last.pt"

    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["opt"])
        for k, v in ck["ema"].items():
            if k in ema.shadow:
                ema.shadow[k].copy_(v.to(ema.shadow[k].device))
        global_step = int(ck["global_step"])
        start_epoch = int(ck["epoch"])
        print(f"[RESUME {stage_label}] Loaded {last_ckpt}: epoch={start_epoch}, global_step={global_step}", flush=True)

    epochs = epochs_override if epochs_override > 0 else args.epochs
    hard_step_cap = max_steps_override if max_steps_override > 0 else (args.pilot_steps if args.pilot_steps > 0 else args.max_steps)
    if hard_step_cap > 0:
        sched_total_steps = hard_step_cap
    elif not is_iterable and train_sampler is not None:
        sched_total_steps = max(1, math.ceil(len(train_sampler) / args.grad_accum) * epochs)
    else:
        sched_total_steps = max(1, args.est_total_steps)
    warmup_steps = max(1, int(sched_total_steps * args.warmup_frac))

    t0 = time.perf_counter()
    losses_log: list[float] = []
    tot_tokens_seen = 0
    tot_audio_sec = 0.0
    outlier_path = run_dir / "outlier_clips.jsonl"
    ep1_win: deque[float] = deque(maxlen=4096)
    best_val_wer = float("inf")
    val_history: list[dict] = []

    done = False
    ep = start_epoch
    for ep in range(start_epoch, epochs):
        if done:
            break
        if ep >= 1 and args.drop_ep1_outliers and outlier_path.exists() and hasattr(train_ds, "set_drop_texts"):
            bad_txts: set[str] = set()
            with outlier_path.open("r", encoding="utf-8") as of:
                for ln in of:
                    if ln.strip():
                        bad_txts.add(json.loads(ln).get("text", ""))
            if bad_txts:
                train_ds.set_drop_texts(bad_txts)
                print(f"  [cloud {stage_label} ep {ep+1}] Dropping {len(bad_txts)} Epoch-1 self-loss outlier texts", flush=True)
        if hasattr(train_ds, "set_epoch"):
            train_ds.set_epoch(ep)
        if not is_iterable and train_sampler is not None:
            train_sampler.set_epoch(ep)
        raw_model.train()
        opt.zero_grad(set_to_none=True)
        micro = 0
        step_tok = 0
        step_loss_sum = 0.0

        for wav, wav_lens, rnnt_tgt, ctc_tgt, tgt_lens, raw_texts in train_loader:
            wav = wav.to(device, non_blocking=True)
            wav_lens_d = wav_lens.to(device, non_blocking=True)
            rnnt_tgt_d = rnnt_tgt.to(device, non_blocking=True)
            ctc_tgt_d = ctc_tgt.to(device, non_blocking=True)
            tgt_lens_i32 = tgt_lens.to(device, non_blocking=True)

            # Detached-encoder sub-batched RNN-T + CTC backward (prevents long-utterance OOM; fixes M2!)
            with autocast_ctx():
                feats, mel_lens = raw_model.frontend(wav, wav_lens_d, apply_specaug=True)
                enc, enc_lens, _ = encode_fn(feats, mel_lens)
            enc_det = enc.detach().requires_grad_(True)

            with autocast_ctx():
                ctc_logits = raw_model.ctc_head(enc_det)
            ctc_lp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
            ctc_vec = F.ctc_loss(ctc_lp, ctc_tgt_d, enc_lens, tgt_lens_i32.long(), blank=0, reduction="none", zero_infinity=True)
            ctc_sum = ctc_vec.sum()
            if args.ctc_weight > 0.0 and torch.isfinite(ctc_sum):
                (args.ctc_weight * ctc_sum).backward()

            if ep == 0 and args.log_outliers and global_step >= 2000:
                per_tok = (ctc_vec.detach() / tgt_lens_i32.float().clamp_min(1.0)).cpu().tolist()
                if len(ep1_win) >= 512:
                    arr = np.fromiter(ep1_win, dtype=np.float64, count=len(ep1_win))
                    mu = float(arr.mean())
                    sd = float(arr.std() + 1e-6)
                    thresh = mu + 3.0 * sd
                    bad_rows = [
                        json.dumps({"step": global_step, "ctc_per_tok": round(lv, 3), "text": txt}, ensure_ascii=False)
                        for lv, txt in zip(per_tok, raw_texts)
                        if lv > thresh
                    ]
                    if bad_rows:
                        with outlier_path.open("a", encoding="utf-8") as of:
                            of.write("\n".join(bad_rows) + "\n")
                ep1_win.extend(per_tok)

            B_cur = wav.size(0)
            enc_lens_cpu = enc_lens.cpu().tolist()
            tgt_lens_cpu = tgt_lens.tolist()
            rnnt_sum_val = 0.0
            i = 0
            while i < B_cur:
                j = i + 1
                sub_t, sub_u = enc_lens_cpu[i], tgt_lens_cpu[i]
                while j < B_cur:
                    nt = max(sub_t, enc_lens_cpu[j])
                    nu = max(sub_u, tgt_lens_cpu[j])
                    if (j - i + 1) * nt * (nu + 1) > args.max_joint_elems:
                        break
                    sub_t, sub_u = nt, nu
                    j += 1
                e_sub = enc_det[i:j, :sub_t].contiguous()
                t_sub = rnnt_tgt_d[i:j, :sub_u].contiguous()
                el_sub = enc_lens[i:j].to(torch.int32).contiguous()
                tl_sub = tgt_lens_i32[i:j].contiguous()
                sos = torch.zeros((j - i, 1), dtype=torch.long, device=device)
                with autocast_ctx():
                    pred_out, _ = raw_model.pred_net(torch.cat([sos, t_sub.long()], dim=1))
                    joint_sub = raw_model.joint_net(e_sub, pred_out)
                r_loss = torchaudio.functional.rnnt_loss(joint_sub.float(), t_sub, el_sub, tl_sub, blank=0, reduction="sum")
                assert torch.isfinite(r_loss), f"Non-finite RNN-T loss at step {global_step}!"
                r_loss.backward()
                rnnt_sum_val += float(r_loss.detach().item())
                del joint_sub, pred_out, r_loss
                i = j

            assert enc_det.grad is not None and torch.isfinite(enc_det.grad).all(), f"Non-finite encoder grad at step {global_step}!"
            enc.backward(enc_det.grad)

            n_tok = int(tgt_lens_i32.sum().clamp_min(1).item())
            step_tok += n_tok
            tot_tokens_seen += n_tok
            tot_audio_sec += float(wav_lens.sum().item()) / float(SAMPLE_RATE)
            step_loss_sum += rnnt_sum_val + args.ctc_weight * float(ctc_sum.detach().item())
            micro += 1

            if micro >= args.grad_accum:
                inv_tok = 1.0 / float(max(1, step_tok))
                for p in raw_model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(inv_tok)
                mult = cosine_lr_mult(global_step, sched_total_steps, warmup_steps, min_mult=0.05)
                opt.param_groups[0]["lr"] = args.lr_muon * mult
                opt.param_groups[1]["lr"] = args.lr_adamw * mult
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                ema.update(raw_model, global_step)

                step_val = step_loss_sum * inv_tok
                losses_log.append(step_val)
                micro = 0
                step_tok = 0
                step_loss_sum = 0.0

                if global_step == 1 or global_step % args.log_every == 0 or (hard_step_cap > 0 and global_step >= hard_step_cap):
                    vram = torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0
                    el_s = max(1e-3, time.perf_counter() - t0)
                    rt_x = tot_audio_sec / el_s
                    print(
                        f"  [cloud {stage_label} ep {ep+1} st {global_step}/{sched_total_steps}] loss={step_val:.3f} | "
                        f"amp={'bf16' if use_bf16 else 'fp32'} | aud_h={tot_audio_sec/3600:.2f}h ({rt_x:.0f}xRT) | vram={vram:.0f}MiB",
                        flush=True,
                    )

                if val_loader is not None and not args.skip_val and args.val_every > 0 and global_step % args.val_every == 0:
                    bk_v = ema.swap_into(raw_model)
                    vs, _ = evaluate_v2(raw_model, val_loader, sp, device)
                    v_wer = float(vs.get("tc_wer_pct", vs.get("norm_wer_pct", 999.0)))
                    vs["step"] = global_step
                    val_history.append(vs)
                    print(
                        f"  [VAL {stage_label} st {global_step}] norm_wer={vs['norm_wer_pct']:.2f}% | "
                        f"tc_wer={vs.get('tc_wer_pct', 0.0):.2f}% | punct_f1={vs.get('punct_f1_pct', 0.0):.2f}% | "
                        f"case={vs.get('case_acc_pct', 0.0):.2f}% | ctc={vs['ctc_loss']:.3f}",
                        flush=True,
                    )
                    if v_wer < best_val_wer:
                        best_val_wer = v_wer
                        best_p = run_dir / f"{stage_label}_best_ema.pt"
                        _save_atomic_ckpt(best_p, {"cfg": asdict(raw_model.cfg), "state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}, "global_step": global_step, "val_summary": vs})
                        if args.hf_ckpt_repo:
                            push_ckpt_to_hf(best_p, args.hf_ckpt_repo, f"checkpoints/{args.run_name}/{best_p.name}")
                    ema.restore(raw_model, bk_v)
                    raw_model.train()

                if args.save_every > 0 and global_step % args.save_every == 0:
                    ema_cpu = ema.cpu_shadow() if hasattr(ema, "cpu_shadow") else ema.shadow
                    _save_atomic_ckpt(
                        last_ckpt,
                        {"epoch": ep, "global_step": global_step, "cfg": asdict(raw_model.cfg), "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}, "opt": opt.state_dict(), "ema": ema_cpu},
                    )
                    if args.hf_ckpt_repo:
                        push_ckpt_to_hf(last_ckpt, args.hf_ckpt_repo, f"checkpoints/{args.run_name}/{last_ckpt.name}")

                if hard_step_cap > 0 and global_step >= hard_step_cap:
                    done = True
                    break

    final_ep = ep if done else min(epochs, ep + 1)
    ema_cpu = ema.cpu_shadow() if hasattr(ema, "cpu_shadow") else ema.shadow
    _save_atomic_ckpt(
        last_ckpt,
        {"epoch": final_ep, "global_step": global_step, "cfg": asdict(raw_model.cfg), "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}, "opt": opt.state_dict(), "ema": ema_cpu},
    )
    bk = ema.swap_into(raw_model)
    final_ema_path = run_dir / f"{stage_label}_ema.pt"
    _save_atomic_ckpt(final_ema_path, {"cfg": asdict(raw_model.cfg), "state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}, "global_step": global_step})
    val_summary = None
    if val_loader is not None and not args.skip_val:
        val_summary, _ = evaluate_v2(raw_model, val_loader, sp, device)
    ema.restore(raw_model, bk)

    return final_ema_path, {
        "stage": stage_label,
        "amp": "bf16" if use_bf16 else "fp32",
        "global_step": global_step,
        "all_losses_finite": all(math.isfinite(x) for x in losses_log),
        "loss_first": round(losses_log[0], 4) if losses_log else None,
        "loss_last": round(losses_log[-1], 4) if losses_log else None,
        "tokens_seen": tot_tokens_seen,
        "audio_hours_seen": round(tot_audio_sec / 3600.0, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "val_summary": val_summary,
        "val_history": val_history,
    }


def run_cloud_train(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        props = torch.cuda.get_device_properties(0)
        if props.total_memory <= 6 * 1024**3:
            torch.cuda.set_per_process_memory_fraction(0.78, device=0)
        torch.cuda.reset_peak_memory_stats(device)

    seed_everything(args.seed)
    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    train_ds, train_sampler, train_loader, is_iterable = _build_train_loader(args, sp)

    val_loader = None
    val_jsonl_p = Path(args.val_jsonl) if args.val_jsonl else None
    if val_jsonl_p is not None and val_jsonl_p.exists():
        val_ds = Gate41ADataset(val_jsonl_p, sp, Path(args.data_dir), target_mode="truecase")
        val_loader = DataLoader(
            val_ds,
            batch_sampler=DurationBucketBatchSampler(val_ds.lengths, max_batch_sec=64.0, max_batch_size=12, shuffle=False),
            collate_fn=collate_hybrid,
        )

    # Direct Stage 3 entry point (`--stage 3`, fixes H2!)
    if args.stage == "3":
        assert args.init_from, "--stage 3 requires --init-from <checkpoint.pt>"
        rl_out = run_dir / "stage3_rl.pt"
        rl_report = run_wer_rl_smoke_test(
            Path(args.init_from),
            Path(args.tokenizer),
            steps=args.rl_steps,
            lr_iso=args.lr_muon,
            lr_adamw=args.lr_adamw,
            train_loader=train_loader,
            val_loader=val_loader,
            save_ckpt_path=rl_out,
            report_path=run_dir / "stage3_rl_report.json",
        )
        summary = {"run_name": args.run_name, "stage": "3", "rl_ckpt": str(rl_out), "rl_report": rl_report}
        (run_dir / "RUN_COMPLETE.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.hf_ckpt_repo:
            push_ckpt_to_hf(rl_out, args.hf_ckpt_repo, f"checkpoints/{args.run_name}/stage3_rl.pt")
        return summary

    if args.init_from:
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        cfg = V2Config(**ck0["cfg"])
        raw_model = FastConformerV2ASR(cfg).to(device)
        raw_model.load_state_dict(ck0.get("state_dict") or ck0.get("model"), strict=True)
    else:
        cfg = V2Config(
            vocab_size=sp.get_piece_size(),
            stem_channels=args.stem_channels,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            ffn_hidden=args.ffn_hidden,
            pred_dim=args.pred_dim,
            joint_dim=args.joint_dim,
            dropout=args.dropout,
            grad_checkpoint=args.grad_checkpoint,
            init_seed=args.seed,
            use_g6_attn_gate=args.use_g6,
            use_direct_ag=args.use_direct_ag,
        )
        raw_model = FastConformerV2ASR(cfg).to(device)

    summary: dict = {"run_name": args.run_name, "stage": args.stage, "stages": {}}
    active_ckpt: Path | None = None

    # Stage 1 (or Stage 1 of `--stage all`)
    if args.stage in ("1", "all"):
        s1_ckpt, s1_info = _run_sgd_stage(
            args, "stage1", raw_model, train_ds, train_sampler, train_loader, is_iterable, val_loader, sp, device, run_dir
        )
        summary["stages"]["stage1"] = s1_info
        active_ckpt = s1_ckpt

        # Universal Scaling Law pilot extrapolation
        if args.pilot_steps > 0:
            n_params = raw_model.count_params()["total"]
            target_ratio = max(1.0, args.target_prod_hours / max(1e-6, s1_info["audio_hours_seen"]))
            scale_div = math.sqrt(target_ratio)
            summary["pilot_scaling_law"] = {
                "N_params": n_params,
                "D_tokens_pilot": s1_info["tokens_seen"],
                "D_hours_pilot": s1_info["audio_hours_seen"],
                "lr_muon_ref": args.lr_muon,
                "lr_adamw_ref": args.lr_adamw,
                "wd_ref": args.wd,
                "val_loss": s1_info["val_summary"]["ctc_loss"] if s1_info["val_summary"] else None,
                "val_wer_pct": s1_info["val_summary"]["norm_wer_pct"] if s1_info["val_summary"] else None,
                "target_prod_hours": args.target_prod_hours,
                "extrapolated_lr_muon": round(args.lr_muon / scale_div, 7),
                "extrapolated_lr_adamw": round(args.lr_adamw / scale_div, 7),
                "extrapolated_wd": round(args.wd / scale_div, 7),
            }

    # Stage 2: Fold STU -> k=63 + direct_ag -> Uniform W4A8 or {2,4,8}-bit Exact DP MCKP QAT (fixes H2 + H3!)
    if args.stage in ("2", "all"):
        if active_ckpt is not None:
            ck_s1 = torch.load(active_ckpt, map_location="cpu", weights_only=False)
            raw_model.load_state_dict(ck_s1["state_dict"], strict=True)
        if raw_model.cfg.folded_k == 0 or raw_model.cfg.use_direct_ag:
            raw_model = raw_model.fold_v2_for_export(half_width=31).to(device)
        if args.uniform_w4_qat:
            enc_layers = {
                nm: m for nm, m in raw_model.named_modules()
                if isinstance(m, QATLinear) and m.in_features % 128 == 0 and nm.startswith(("stem.", "blocks.", "joint_net.enc_proj"))
            }
            bit_map = {nm: 4 for nm in enc_layers}
            w4_b = sum(ort_matmul_nbits_bytes(m.out_features, m.in_features, 4) for m in enc_layers.values())
            mckp_meta = {"n_layers": len(enc_layers), "bit_choices": [4], "actual_bytes": w4_b, "uniform_w4_bytes": w4_b, "byte_ratio_vs_w4": 1.0, "bit_histogram": {4: len(enc_layers)}, "source": "uniform_w4_qat"}
        else:
            sens = compute_encoder_fisher_sensitivity(raw_model, train_loader, device=device, max_batches=16)
            enc_layers = {nm: m for nm, m in raw_model.named_modules() if nm in sens and isinstance(m, QATLinear)}
            assert len(enc_layers) > 0, "Fisher sensitivity matched 0 layers!"
            layer_costs = {nm: {b: ort_matmul_nbits_bytes(m.out_features, m.in_features, b) for b in ORT_NATIVE_BITS} for nm, m in enc_layers.items()}
            w4_b = sum(layer_costs[nm][4] for nm in enc_layers)
            bit_map, mckp_meta = solve_exact_dp_mckp(layer_costs, sens, int(round(w4_b * args.mckp_budget_ratio)))
        raw_model.set_qat(True, default_bits=4, bit_map=bit_map)
        (run_dir / "stage2_mckp_bits.json").write_text(json.dumps({"meta": mckp_meta, "bit_map": bit_map}, indent=2), encoding="utf-8")

        s2_ckpt, s2_info = _run_sgd_stage(
            args,
            "stage2_qat",
            raw_model,
            train_ds,
            train_sampler,
            train_loader,
            is_iterable,
            val_loader,
            sp,
            device,
            run_dir,
            max_steps_override=args.stage2_max_steps,
            epochs_override=args.stage2_epochs,
        )
        s2_info["mckp_meta"] = mckp_meta
        summary["stages"]["stage2_qat"] = s2_info
        active_ckpt = s2_ckpt

    # Stage 3 + Real ONNX Export when `--stage all` (saves RL ckpt & exports ONNX from RL ckpt; fixes H2!)
    if args.stage == "all":
        assert active_ckpt is not None
        rl_ckpt = run_dir / "stage3_rl.pt"
        rl_report = run_wer_rl_smoke_test(
            active_ckpt,
            Path(args.tokenizer),
            steps=args.rl_steps,
            train_loader=train_loader,
            val_loader=val_loader,
            save_ckpt_path=rl_ckpt,
            report_path=run_dir / "stage3_rl_report.json",
        )
        summary["stages"]["stage3_rl"] = rl_report
        active_ckpt = rl_ckpt

        onnx_report = run_gate41b_mckp(
            active_ckpt,
            Path(args.tokenizer),
            run_dir / "onnx_export",
            budget_ratio=args.mckp_budget_ratio,
            calib_loader=train_loader,
            val_jsonl=val_jsonl_p,
            report_path=run_dir / "onnx_export_report.json",
        )
        summary["onnx_report"] = onnx_report

    summary["final_ckpt"] = str(active_ckpt) if active_ckpt else None
    summary["peak_vram_reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if device.type == "cuda" else 0.0
    (run_dir / "RUN_COMPLETE.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.hf_ckpt_repo and active_ckpt is not None:
        push_ckpt_to_hf(active_ckpt, args.hf_ckpt_repo, f"checkpoints/{args.run_name}/{active_ckpt.name}")
    print(f"[CLOUD TRAIN COMPLETE] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    root = repo_root()
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--stage", type=str, default="1", choices=["1", "2", "3", "all"])
    p.add_argument("--tar-dir", type=str, default="", help="Directory containing WebDataset .tar shards")
    p.add_argument("--train-jsonl", type=str, default="")
    p.add_argument("--val-jsonl", type=str, default="")
    p.add_argument("--data-dir", type=str, default=str(root / "data"))
    p.add_argument("--tokenizer", type=str, default=str(root / "phase4" / "tokenizer" / "ptbr_truecase_1536.model"))
    p.add_argument("--out-dir", type=str, default=str(root / "phase4" / "scratch" / "cloud_runs"))
    p.add_argument("--init-from", type=str, default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--amp", type=str, default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--stage2-epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--stage2-max-steps", type=int, default=0)
    p.add_argument("--est-total-steps", type=int, default=50000, help="Cosine schedule horizon for streaming .tar when --max-steps 0 (no premature cutoff)")
    p.add_argument("--pilot-steps", type=int, default=0)
    p.add_argument("--target-prod-hours", type=float, default=12000.0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-batch-sec", type=float, default=96.0)
    p.add_argument("--max-joint-elems", type=int, default=28000)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr-muon", type=float, default=6.0e-3)
    p.add_argument("--lr-adamw", type=float, default=1.0e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--ctc-weight", type=float, default=0.3)
    p.add_argument("--aug-prob", type=float, default=0.3)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--stem-channels", type=int, default=128)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=8)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--ffn-hidden", type=int, default=640)
    p.add_argument("--pred-dim", type=int, default=256)
    p.add_argument("--joint-dim", type=int, default=256)
    p.add_argument("--use-g6", action="store_true")
    p.add_argument("--use-direct-ag", action="store_true")
    p.add_argument("--mckp-budget-ratio", type=float, default=0.75)
    p.add_argument("--uniform-w4-qat", action="store_true")
    p.add_argument("--rl-steps", type=int, default=50)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--val-every", type=int, default=0)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--bucket-buffer", type=int, default=512)
    p.add_argument("--log-outliers", action="store_true")
    p.add_argument("--drop-ep1-outliers", action="store_true")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--hf-ckpt-repo", type=str, default="")
    p.add_argument("--runpod-stop-on-exit", action="store_true")
    p.add_argument("--runpod-terminate-on-exit", action="store_true")
    args = p.parse_args()

    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        run_cloud_train(args)
    except Exception as exc:
        crash = {"run_name": args.run_name, "error": str(exc), "traceback": traceback.format_exc()}
        (run_dir / "RUN_CRASHED.json").write_text(json.dumps(crash, indent=2), encoding="utf-8")
        if args.hf_ckpt_repo:
            try:
                push_ckpt_to_hf(run_dir / "RUN_CRASHED.json", args.hf_ckpt_repo, f"checkpoints/{args.run_name}/RUN_CRASHED.json")
            except Exception:
                pass
        raise
    finally:
        if args.runpod_stop_on_exit or args.runpod_terminate_on_exit:
            res = trigger_runpod_stop_on_exit(terminate=args.runpod_terminate_on_exit)
            (run_dir / "runpod_shutdown_log.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
