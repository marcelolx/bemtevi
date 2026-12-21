"""Phase 2 Full 600h ~81M Hybrid FastConformer-RNNT-CTC Trainer (+ Stage 2 W4A8 QAT Cooldown).

Features:
- 81.12M FastConformerHybridASR (C1 Bidir Hankel STU K=16 -> folds to Conv1d k=63 at deployment).
- Joint-memory-safe dynamic duration + token bucketing (`B * T * (U+1) <= max_joint_elems`)
  so peak reserved VRAM stays strictly < 3.2 GB across 0.8s..28s clips on 4 GB GTX 1650!
- Native CUDA `torchaudio.functional.rnnt_loss` + auxiliary CTC (`ctc_weight=0.3`), exact
  cross-micro-batch token-weighted gradients.
- Single-view online disjoint acoustic augmentation (`augment_16b.make_disjoint_noisy_view`,
  keeping `augment.py::speaker_eval` 100% disjoint and held out!).
- HybridMuon (75M Muon 1-buffer + 6.1M AdamW) + CPU-EMA (0 MiB GPU VRAM).
- Automatic resumable checkpointing every `save_every` steps (including exact sampler skip offset!)
  and periodic val evaluation on BOTH Clean `val.jsonl` and Disjoint `val_spk` (RNN-T + CTC greedy).
- Supports Stage 2 W4A8 QAT cooldown (`--init-from`, `--qat`, `--aug-prob 0.30`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset, Sampler

from bemtevi.train.muon import HybridMuon
from bemtevi.train.augment import make_disjoint_noisy_view
from whistle_ptbr.phase2.metrics import compute_utterance_stats, ctc_greedy_decode
from bemtevi.train.model import FastConformerHybridASR, Phase2Config
from whistle_ptbr.phase2.prep_16a import DATA_DIR, PHASE2_DIR, SAMPLE_RATE, frames_8x, normalize_ptbr, wav_nframes
from whistle_ptbr.phase2.train_16a import (
    ASRJsonlDataset,
    CPUEma,
    DurationBucketBatchSampler,
    collate_ctc,
    cosine_lr_mult,
    read_wav_fast,
    seed_everything,
)
from whistle_ptbr.phase2.train_16b import SpeakerEvalASRDataset


class Phase2TrainDataset(Dataset):
    def __init__(
        self,
        jsonl_path: Path,
        sp: spm.SentencePieceProcessor,
        aug_prob: float = 0.50,
        seed: int = 42,
        data_root: Path = DATA_DIR,
    ) -> None:
        self.items: list[tuple[str, list[int], str, int, int]] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                wav_p = str(data_root / r["audio"])
                nt = r.get("norm_text") or normalize_ptbr(r.get("text", ""))
                if not nt:
                    continue
                nf = int(r["nframes"]) if "nframes" in r else wav_nframes(Path(wav_p))
                ids = sp.encode(nt, out_type=int)
                if not ids:
                    continue
                self.items.append((wav_p, ids, nt, nf, len(ids)))
        self.lengths = [it[3] for it in self.items]
        self.tok_lens = [it[4] for it in self.items]
        self.aug_prob = float(aug_prob)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        wav_path, ids, nt, _, _ = self.items[idx]
        wav = read_wav_fast(wav_path)
        rng = np.random.default_rng(self.seed * 1_000_003 + self.epoch * 500_009 + idx)
        if self.aug_prob > 0.0 and rng.random() < self.aug_prob:
            wav = make_disjoint_noisy_view(wav, sr=SAMPLE_RATE, rng=rng)
        elif rng.random() < 0.40:
            # Mild gain jitter on clean clips so model does not overfit to constant RMS
            gain = float(10.0 ** (rng.uniform(-4.0, 4.0) / 20.0))
            wav = np.clip(wav * gain, -1.0, 1.0).astype(np.float32)
        return wav, ids, nt


class JointBudgetBatchSampler(Sampler[list[int]]):
    """Duration-bucketed batch sampler bounded by BOTH total audio seconds AND RNN-T joint tensor size
    `B * max_T * (max_U + 1) <= max_joint_elems` so peak VRAM NEVER spikes on long dense clips!
    """

    def __init__(
        self,
        lengths: list[int],
        tok_lens: list[int],
        max_batch_sec: float = 64.0,
        max_batch_size: int = 12,
        max_joint_elems: int = 55000,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.lengths = lengths
        self.t_lens = [frames_8x(L) for L in lengths]
        self.u_lens = tok_lens
        self.max_samples = int(max_batch_sec * SAMPLE_RATE)
        self.max_batch_size = max_batch_size
        self.max_joint_elems = max_joint_elems
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.skip_batches = 0

    def set_epoch(self, epoch: int, skip_batches: int = 0) -> None:
        self.epoch = int(epoch)
        self.skip_batches = int(skip_batches)

    def _build_batches(self) -> list[list[int]]:
        n = len(self.lengths)
        if not self.shuffle:
            order = sorted(range(n), key=lambda i: self.lengths[i])
        else:
            rng = random.Random(self.seed + self.epoch * 10007)
            order = sorted(range(n), key=lambda i: self.lengths[i] * rng.uniform(0.95, 1.05))

        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max_l = 0
        cur_max_t = 0
        cur_max_u = 0

        for idx in order:
            L = self.lengths[idx]
            T = self.t_lens[idx]
            U = self.u_lens[idx]
            new_l = max(cur_max_l, L)
            new_t = max(cur_max_t, T)
            new_u = max(cur_max_u, U)
            new_b = len(cur) + 1
            if cur and (
                new_b > self.max_batch_size
                or new_l * new_b > self.max_samples
                or new_b * new_t * (new_u + 1) > self.max_joint_elems
            ):
                batches.append(cur)
                cur = [idx]
                cur_max_l, cur_max_t, cur_max_u = L, T, U
            else:
                cur.append(idx)
                cur_max_l, cur_max_t, cur_max_u = new_l, new_t, new_u
        if cur:
            batches.append(cur)

        if self.shuffle:
            rng = random.Random(self.seed + self.epoch * 10007 + 1)
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        batches = self._build_batches()
        if self.skip_batches > 0:
            batches = batches[self.skip_batches :]
        yield from batches

    def __len__(self) -> int:
        return max(0, len(self._build_batches()) - self.skip_batches)


def collate_hybrid(batch: list[tuple[np.ndarray, list[int], str]]):
    B = len(batch)
    wav_lens = [len(w) for w, _, _ in batch]
    max_w = max(wav_lens)
    wav_t = torch.zeros((B, max_w), dtype=torch.float32)
    wav_len_t = torch.tensor(wav_lens, dtype=torch.long)
    for i, (w, _, _) in enumerate(batch):
        wav_t[i, : len(w)] = torch.from_numpy(w)

    tgt_lens = [len(ids) for _, ids, _ in batch]
    max_u = max(tgt_lens)
    rnnt_targets = torch.zeros((B, max_u), dtype=torch.int32)
    for i, (_, ids, _) in enumerate(batch):
        rnnt_targets[i, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
    ctc_targets = torch.tensor([tok for _, ids, _ in batch for tok in ids], dtype=torch.long)
    tgt_len_t = torch.tensor(tgt_lens, dtype=torch.int32)
    texts = [t for _, _, t in batch]
    return wav_t, wav_len_t, rnnt_targets, ctc_targets, tgt_len_t, texts


@torch.no_grad()
def evaluate_hybrid(
    model: FastConformerHybridASR,
    loader: DataLoader,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
) -> tuple[dict, list[dict], list[dict]]:
    """Evaluate BOTH RNN-T greedy (primary) and CTC greedy (diagnostic) on a dataset."""
    model.eval()
    refs: list[str] = []
    hyps_rnnt: list[str] = []
    hyps_ctc: list[str] = []
    ctc_losses: list[float] = []
    utt_tgt_lens: list[int] = []

    for wav, wav_lens, targets, tgt_lens, texts in loader:
        wav = wav.to(device, non_blocking=True)
        wav_lens_d = wav_lens.to(device, non_blocking=True)
        targets_d = targets.to(device, non_blocking=True)
        tgt_lens_d = tgt_lens.to(device, non_blocking=True)

        enc, enc_lens, _ = model.encode(wav, wav_lens_d, apply_specaug=False)
        ctc_logits = model.ctc_head(enc)
        lp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
        lvec = F.ctc_loss(lp, targets_d, enc_lens, tgt_lens_d, blank=0, reduction="none", zero_infinity=True)
        per_tok = (lvec / tgt_lens_d.float().clamp_min(1.0)).cpu().tolist()

        dec_ctc = ctc_greedy_decode(ctc_logits, enc_lens, sp, blank_id=0)
        dec_rnnt = model.decode_rnnt_greedy(enc, enc_lens, sp, max_sym_per_frame=5)

        refs.extend(texts)
        hyps_rnnt.extend(dec_rnnt)
        hyps_ctc.extend(dec_ctc)
        ctc_losses.extend(per_tok)
        utt_tgt_lens.extend(tgt_lens.tolist())

    sum_rnnt, utts_rnnt = compute_utterance_stats(refs, hyps_rnnt, ctc_losses, utt_tgt_lens)
    sum_ctc, utts_ctc = compute_utterance_stats(refs, hyps_ctc, ctc_losses, utt_tgt_lens)
    summary = {
        "n_clips": sum_rnnt["n_clips"],
        "rnnt_wer_pct": sum_rnnt["wer_pct"],
        "rnnt_cer_pct": sum_rnnt["cer_pct"],
        "ctc_wer_pct": sum_ctc["wer_pct"],
        "ctc_cer_pct": sum_ctc["cer_pct"],
        "ctc_loss": sum_ctc["ctc_loss"],
    }
    return summary, utts_rnnt, utts_ctc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-jsonl", type=str, default=str(PHASE2_DIR / "subsets" / "train_p2_600h.jsonl"))
    p.add_argument("--val-jsonl", type=str, default=str(DATA_DIR / "val.jsonl"))
    p.add_argument("--tokenizer", type=str, default=str(PHASE2_DIR / "tokenizer" / "ptbr_unigram_1024.model"))
    p.add_argument("--out-dir", type=str, default=str(PHASE2_DIR / "runs_p2"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init-from", type=str, default="", help="Optional Stage 1 checkpoint (.pt) to initialize weights for Stage 2 QAT")
    p.add_argument("--fold-for-qat", action="store_true", help="Algebraically fold Bidir-STU into Conv1d(k=63) before Stage 2 QAT")
    p.add_argument("--qat", action="store_true", help="Enable exact ORT-matched W4A8 STE fake-quantization (Stage 2 cooldown)")
    p.add_argument("--aug-prob", type=float, default=0.50, help="Probability of online disjoint noisy augmentation")
    p.add_argument("--freq-width", type=int, default=27)
    p.add_argument("--time-masks", type=int, default=5)
    p.add_argument("--ctc-weight", type=float, default=0.30)
    p.add_argument("--max-batch-sec", type=float, default=64.0)
    p.add_argument("--max-batch-size", type=int, default=12)
    p.add_argument("--max-joint-elems", type=int, default=24000, help="Sub-batch cap for detached-encoder RNN-T joint backward (<= 96 MiB!)")
    p.add_argument("--grad-accum", type=int, default=5)
    p.add_argument("--lr-muon", type=float, default=6.0e-3)
    p.add_argument("--lr-adamw", type=float, default=1.0e-3)
    p.add_argument("--min-lr-mult", type=float, default=0.10)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--ema-every", type=int, default=4, help="Update CPU EMA every K steps (with decay^K) to reduce PCIe copy overhead")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--num-workers", type=int, default=3)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Hard-cap PyTorch caching allocator strictly < 3.2 GB on 4 GB GTX 1650 to forbid silent Windows WDDM spill!
        torch.cuda.set_per_process_memory_fraction(0.78, device=0)
    seed_everything(args.seed)

    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    train_ds = Phase2TrainDataset(Path(args.train_jsonl), sp, aug_prob=args.aug_prob, seed=args.seed)
    val_clean_ds = ASRJsonlDataset(Path(args.val_jsonl), sp)
    val_spk_ds = SpeakerEvalASRDataset(Path(args.val_jsonl), sp, seed=12345)

    # Encoder-bound duration packing! Joint tensor memory is strictly bounded inside detached sub-batches below.
    train_sampler = JointBudgetBatchSampler(
        train_ds.lengths,
        train_ds.tok_lens,
        max_batch_sec=args.max_batch_sec,
        max_batch_size=args.max_batch_size,
        max_joint_elems=10_000_000,
        shuffle=True,
        seed=args.seed,
    )
    val_clean_loader = DataLoader(
        val_clean_ds,
        batch_sampler=DurationBucketBatchSampler(val_clean_ds.lengths, max_batch_sec=42.0, max_batch_size=8, shuffle=False),
        collate_fn=collate_ctc,
    )
    val_spk_loader = DataLoader(
        val_spk_ds,
        batch_sampler=DurationBucketBatchSampler(val_spk_ds.lengths, max_batch_sec=42.0, max_batch_size=8, shuffle=False),
        collate_fn=collate_ctc,
    )

    cfg = Phase2Config(
        vocab_size=sp.get_piece_size(),
        dropout=args.dropout,
        grad_checkpoint=True,
        init_seed=args.seed,
        freq_width=args.freq_width,
        time_masks=args.time_masks,
    )
    model = FastConformerHybridASR(cfg).to(device)
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        sd = ck0.get("state_dict") or ck0.get("model")
        model.load_state_dict(sd, strict=True)
        print(f"  [INIT-FROM] Loaded weights from {args.init_from}", flush=True)
        if args.fold_for_qat:
            model = model.fold_for_export(half_width=31, keep_qat_linear=True, export_max_seq_len=384).to(device)
            cfg = model.cfg
            print("  [FOLD-FOR-QAT] Algebraically folded Bidir-STU -> Conv1d(k=63) with QATLinear for Stage 2 QAT!", flush=True)

    model.set_qat(args.qat)
    seed_everything(args.seed)

    pcounts = model.count_params()
    muon_params, adamw_params = model.split_muon_adamw_params()
    opt = HybridMuon(
        muon_params=muon_params,
        adamw_params=adamw_params,
        lr_muon=args.lr_muon,
        lr_adamw=args.lr_adamw,
        weight_decay=args.wd,
    )
    ema = CPUEma(model, decay=args.ema_decay ** args.ema_every)

    steps_est = 0
    for ep in range(args.epochs):
        train_sampler.set_epoch(ep, skip_batches=0)
        steps_est += math.ceil(len(train_sampler) / args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else steps_est
    warmup_steps = max(1, int(total_steps * args.warmup_frac))

    print(
        f"=== Phase 2 Run: {args.run_name} | QAT={args.qat} | seed={args.seed} | device={device} ===\n"
        f"  Params: total={pcounts['total']/1e6:.2f}M (enc+CTC={pcounts['encoder_ctc']/1e6:.2f}M, "
        f"RNN-T dec={pcounts['rnnt_decoder']/1e6:.2f}M | muon={pcounts['muon']/1e6:.2f}M, adamw={pcounts['adamw']/1e6:.2f}M)\n"
        f"  Data  : train={len(train_ds):,} clips | total_steps={total_steps:,} (warmup={warmup_steps}) | "
        f"aug_prob={args.aug_prob}, ctc_w={args.ctc_weight}, max_sec={args.max_batch_sec}, max_joint={args.max_joint_elems}, accum={args.grad_accum}\n"
        f"  Opt   : HybridMuon lr_m={args.lr_muon}, lr_a={args.lr_adamw}, wd={args.wd}, min_mult={args.min_lr_mult}",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict] = []
    best_val_wer = 1e9
    best_summary: dict = {}
    global_step = 0
    start_epoch = 0
    resume_skip_batches = 0

    last_ckpt = run_dir / "last.pt"
    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        for k, v in ck["ema"].items():
            if k in ema.shadow:
                ema.shadow[k].copy_(v)
        start_epoch = int(ck["epoch"])
        resume_skip_batches = int(ck.get("batch_offset", 0))
        global_step = int(ck["global_step"])
        history = list(ck.get("history", []))
        best_val_wer = float(ck.get("best_val_wer", 1e9))
        best_summary = dict(ck.get("best_summary", {}))
        print(
            f"  [RESUME] Loaded {last_ckpt}: epoch={start_epoch+1}, batch_offset={resume_skip_batches}, global_step={global_step}",
            flush=True,
        )

    def _save_last(ep_idx: int, batch_off: int) -> None:
        tmp = run_dir / "last.pt.tmp"
        torch.save(
            {
                "epoch": ep_idx,
                "batch_offset": batch_off,
                "global_step": global_step,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "ema": ema.shadow,
                "history": history,
                "best_val_wer": best_val_wer,
                "best_summary": best_summary,
                "cfg": asdict(cfg),
            },
            tmp,
        )
        tmp.replace(last_ckpt)

    def _run_val(ep_idx: int) -> None:
        nonlocal best_val_wer, best_summary
        bk = ema.swap_into(model)
        vc, uc_rnnt, _ = evaluate_hybrid(model, val_clean_loader, sp, device)
        vs, us_rnnt, _ = evaluate_hybrid(model, val_spk_loader, sp, device)
        ema.restore(model, bk)
        model.train()

        rec = {
            "epoch": ep_idx + 1,
            "step": global_step,
            "elapsed_sec": round(time.perf_counter() - t_run_start, 1),
            "val_clean": vc,
            "val_spk": vs,
        }
        history.append(rec)
        print(
            f"  ==> [VAL ep {ep_idx+1} | step {global_step:,} | {rec['elapsed_sec']/60:.1f}m] "
            f"CLEAN RNN-T WER={vc['rnnt_wer_pct']:.2f}% CER={vc['rnnt_cer_pct']:.2f}% (CTC WER={vc['ctc_wer_pct']:.2f}%) | "
            f"SPK-EVAL RNN-T WER={vs['rnnt_wer_pct']:.2f}% CER={vs['rnnt_cer_pct']:.2f}%",
            flush=True,
        )
        # Save best checkpoint by Clean + Spk mean RNN-T WER
        score = 0.5 * (vc["rnnt_wer_pct"] + vs["rnnt_wer_pct"])
        if score < best_val_wer:
            best_val_wer = score
            best_summary = {"epoch": ep_idx + 1, "step": global_step, "mean_val_wer": round(score, 2), "val_clean": vc, "val_spk": vs}
            bk2 = ema.swap_into(model)
            torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "summary": best_summary}, run_dir / "best_ema.pt")
            ema.restore(model, bk2)
            (run_dir / "best_val_clean_utts.json").write_text(json.dumps(uc_rnnt, ensure_ascii=False, indent=2), encoding="utf-8")
            (run_dir / "best_val_spk_utts.json").write_text(json.dumps(us_rnnt, ensure_ascii=False, indent=2), encoding="utf-8")

    t_run_start = time.perf_counter()
    t_win_start = t_run_start
    win_rnnt, win_ctc, win_steps, win_clipped, win_aud = 0.0, 0.0, 0, 0, 0.0

    done = False
    for ep in range(start_epoch, args.epochs):
        if done:
            break
        skip_b = resume_skip_batches if ep == start_epoch else 0
        resume_skip_batches = 0
        train_ds.set_epoch(ep)
        train_sampler.set_epoch(ep, skip_batches=0)
        total_batches_in_ep = len(train_sampler)
        train_sampler.set_epoch(ep, skip_batches=skip_b)

        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            collate_fn=collate_hybrid,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
        )

        model.train()
        opt.zero_grad(set_to_none=True)
        micro_in_step = 0
        step_tok_sum = 0
        step_rnnt_sum = 0.0
        step_ctc_sum = 0.0
        step_aud_sec = 0.0

        for rel_b, (wav, wav_lens, rnnt_tgt, ctc_tgt, tgt_lens, _) in enumerate(train_loader):
            abs_b = skip_b + rel_b
            wav = wav.to(device, non_blocking=True)
            wav_lens_d = wav_lens.to(device, non_blocking=True)
            rnnt_tgt_d = rnnt_tgt.to(device, non_blocking=True)
            ctc_tgt_d = ctc_tgt.to(device, non_blocking=True)
            tgt_lens_i32 = tgt_lens.to(device, non_blocking=True)

            spec_gen = torch.Generator(device="cpu")
            spec_gen.manual_seed(args.seed * 1_000_003 + global_step * 97 + micro_in_step)

            # Detached-Encoder Sub-Batched RNN-T + CTC Backward (100% mathematically bit-exact chain rule!):
            # Runs encoder ONCE on full 64s batch, then chunks ONLY the RNN-T joint loss so joint VRAM <= 96 MiB!
            enc, enc_lens, _ = model.encode(wav, wav_lens_d, apply_specaug=True, specaug_gen=spec_gen)
            enc_det = enc.detach().requires_grad_(True)

            # 1. Auxiliary CTC backward into ctc_head + enc_det.grad
            ctc_logits = model.ctc_head(enc_det)
            ctc_lp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
            ctc_loss_sum = F.ctc_loss(
                ctc_lp,
                ctc_tgt_d,
                enc_lens,
                tgt_lens_i32.long(),
                blank=0,
                reduction="sum",
                zero_infinity=True,
            )
            finite_ok = bool(torch.isfinite(ctc_loss_sum).item())
            if finite_ok and args.ctc_weight > 0.0:
                (args.ctc_weight * ctc_loss_sum).backward()

            # 2. Sub-batched RNN-T joint backward into pred_net + joint_net + enc_det.grad
            B_cur = wav.size(0)
            enc_lens_cpu = enc_lens.cpu().tolist()
            tgt_lens_cpu = tgt_lens.tolist()
            rnnt_sum_val = 0.0
            i = 0
            while i < B_cur and finite_ok:
                j = i + 1
                sub_t = enc_lens_cpu[i]
                sub_u = tgt_lens_cpu[i]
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
                pred_out, _ = model.pred_net(torch.cat([sos, t_sub.long()], dim=1))
                joint_sub = model.joint_net(e_sub, pred_out)
                r_loss = torchaudio.functional.rnnt_loss(
                    joint_sub.float(),
                    t_sub,
                    el_sub,
                    tl_sub,
                    blank=0,
                    reduction="sum",
                )
                if torch.isfinite(r_loss):
                    r_loss.backward()
                    rnnt_sum_val += float(r_loss.detach().item())
                else:
                    finite_ok = False
                del joint_sub, pred_out, r_loss
                i = j

            # 3. Single checkpointed backward pass through the 13 encoder blocks!
            n_tok = int(tgt_lens_i32.sum().clamp_min(1).item())
            step_start_b = (abs_b // args.grad_accum) * args.grad_accum
            micro_in_this_step = min(args.grad_accum, total_batches_in_ep - step_start_b)
            is_step_end = (micro_in_step + 1 == micro_in_this_step)

            if finite_ok and enc_det.grad is not None and torch.isfinite(enc_det.grad).all():
                enc.backward(enc_det.grad)
                step_rnnt_sum += rnnt_sum_val
                step_ctc_sum += float(ctc_loss_sum.detach().item())
                step_tok_sum += n_tok
            else:
                print(f"  [WARN] Non-finite loss/grad at step {global_step} micro {micro_in_step}, skipping micro-batch!", flush=True)
            del enc, enc_det, ctc_logits, ctc_lp, ctc_loss_sum

            step_aud_sec += float(wav_lens.sum().item()) / SAMPLE_RATE
            micro_in_step += 1

            if is_step_end:
                if step_tok_sum > 0:
                    inv_tok = 1.0 / float(step_tok_sum)
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.mul_(inv_tok)

                    mult = cosine_lr_mult(global_step, total_steps, warmup_steps, min_mult=args.min_lr_mult)
                    opt.param_groups[0]["lr"] = args.lr_muon * mult
                    opt.param_groups[1]["lr"] = args.lr_adamw * mult

                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                    if grad_norm > 1.0:
                        win_clipped += 1
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    global_step += 1
                    if global_step % args.ema_every == 0 or global_step == total_steps:
                        ema.update(model, global_step // args.ema_every)

                    win_rnnt += step_rnnt_sum * inv_tok
                    win_ctc += step_ctc_sum * inv_tok
                    win_steps += 1
                    win_aud += step_aud_sec
                else:
                    opt.zero_grad(set_to_none=True)
                    grad_norm = 0.0

                micro_in_step = 0
                step_rnnt_sum = step_ctc_sum = step_aud_sec = 0.0
                step_tok_sum = 0

                if global_step % args.log_every == 0 or global_step == 1 or global_step == total_steps:
                    dt = max(1e-6, time.perf_counter() - t_win_start)
                    ws = max(1, win_steps)
                    vram_res = torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0
                    vram_alloc = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
                    print(
                        f"  [ep {ep+1:02d} | step {global_step:6d}/{total_steps}] "
                        f"rnnt={win_rnnt/ws:.3f} ctc={win_ctc/ws:.3f} | gn={grad_norm:.2f} (clip={100*win_clipped/ws:.0f}%) | "
                        f"lr_m={opt.param_groups[0]['lr']:.2e} | {ws/dt:.2f} st/s ({win_aud/dt:.1f} aud_s/s) | "
                        f"vram={vram_res:.0f}MiB (alloc={vram_alloc:.0f}MiB)",
                        flush=True,
                    )
                    t_win_start = time.perf_counter()
                    win_rnnt = win_ctc = win_aud = 0.0
                    win_steps = win_clipped = 0

                if args.save_every > 0 and global_step % args.save_every == 0:
                    _save_last(ep, abs_b + 1)

                if args.eval_every > 0 and global_step % args.eval_every == 0 and global_step < total_steps:
                    _run_val(ep)

                if args.max_steps > 0 and global_step >= args.max_steps:
                    _save_last(ep, abs_b + 1)
                    done = True
                    break

        # End of epoch: save checkpoint at start of next epoch & run val (unless exited early via max_steps)
        if not done:
            _save_last(ep + 1, 0)
            _run_val(ep)

    # Save final EMA checkpoint & summary
    bk = ema.swap_into(model)
    final_vc, _, _ = evaluate_hybrid(model, val_clean_loader, sp, device)
    final_vs, _, _ = evaluate_hybrid(model, val_spk_loader, sp, device)
    torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "val_clean": final_vc, "val_spk": final_vs}, run_dir / "final_ema.pt")
    ema.restore(model, bk)

    vram_peak = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if device.type == "cuda" else 0.0
    meta = {
        "run_name": args.run_name,
        "args": vars(args),
        "cfg": asdict(cfg),
        "params": pcounts,
        "total_steps": global_step,
        "elapsed_sec": round(time.perf_counter() - t_run_start, 1),
        "peak_vram_reserved_mib": vram_peak,
        "best": best_summary,
        "final_val_clean": final_vc,
        "final_val_spk": final_vs,
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"\n=== Finished {args.run_name} in {meta['elapsed_sec']/3600:.2f}h | peak_vram={vram_peak:.0f} MiB ===\n"
        f"  FINAL CLEAN: RNN-T WER={final_vc['rnnt_wer_pct']:.2f}% CER={final_vc['rnnt_cer_pct']:.2f}% (CTC WER={final_vc['ctc_wer_pct']:.2f}%)\n"
        f"  FINAL SPK  : RNN-T WER={final_vs['rnnt_wer_pct']:.2f}% CER={final_vs['rnnt_cer_pct']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()

