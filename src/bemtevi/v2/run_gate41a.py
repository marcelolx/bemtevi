"""Gate 4.1A: Pre-Registered 5-Arm x 2-Seed Controlled 40h Architecture + True-Case Mini-Gate.

Self-contained (zero `whistle_ptbr` imports), pure FP32 on GTX 1650 with hard 0.78 VRAM cap (<3.2 GB).
Verifies SHA-256 of `phase4/results_41/gate41_prereg.json` strictly before launching any GPU training.

5 Arms (exact bit-identical init across shared tensors, identical audio batch order & DSP/SpecAug streams):
  1. `41a_v1_norm1024` : v1.0 arch (use_g6=False, use_direct_ag=False) + 1024-tok lowercase anchor
  2. `41a_truecase1536`: v1.0 arch + 1536-tok true-case + punctuation + digits
  3. `41a_g6`          : True-case + use_g6_attn_gate=True
  4. `41a_direct_ag`   : True-case + use_direct_ag=True
  5. `41a_g6_plus_ag`  : True-case + use_g6_attn_gate=True + use_direct_ag=True

Evaluates every arm (CPU EMA) on FP32 and folded-k63 zero-shot ORT-matched W4A8 across:
  - `val_clean` (data/val.jsonl, 385 clips)
  - `val_spk` (unseen speaker_eval seed=12345, 385 clips)
  - `dev_multidomain` (phase2/subsets/dev_multidomain_16a.jsonl, 300 clips)
Strictly zero access to `fleurs_test.jsonl` or `cv_test.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
import wave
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
from bemtevi.v2.augment_v2 import augment_speaker_eval, make_disjoint_noisy_view
from bemtevi.v2.metrics_v2 import (
    compute_v2_utterance_stats,
    ctc_greedy_decode,
    paired_cluster_bootstrap_v2,
)
from bemtevi.v2.model_v2 import FastConformerV2ASR, V2Config
from bemtevi.v2.text_norm import normalize_ptbr_eval, normalize_ptbr_truecase
from bemtevi.v2.tokenizer import SAMPLE_RATE, frames_8x, repo_root, wav_nframes


def read_wav_fast(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        raw = w.readframes(w.getnframes())
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) * (1.0 / 32768.0)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr_mult(step: int, total_steps: int, warmup_steps: int, min_mult: float = 0.05) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * prog))


class CPUEma:
    """EMA weights stored strictly in CPU RAM (0 MB GPU VRAM)."""

    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
        self.decay = float(decay)
        self.shadow = {
            k: v.detach().cpu().float().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        one_minus_d = 1.0 - d
        sd = model.state_dict()
        for k, s in self.shadow.items():
            s.mul_(d).add_(sd[k].detach().cpu().float(), alpha=one_minus_d)

    @torch.no_grad()
    def swap_into(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup = {}
        sd = model.state_dict()
        for k, s in self.shadow.items():
            backup[k] = sd[k].detach().cpu().clone()
            sd[k].copy_(s.to(device=sd[k].device, dtype=sd[k].dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        sd = model.state_dict()
        for k, b in backup.items():
            sd[k].copy_(b.to(device=sd[k].device, dtype=sd[k].dtype))


class Gate41ADataset(Dataset):
    """Loads jsonl manifest preserving identical item ordering across lowercase & true-case arms."""

    def __init__(
        self,
        jsonl_path: Path,
        sp: spm.SentencePieceProcessor,
        data_root: Path,
        target_mode: str = "truecase",
        aug_prob: float = 0.0,
        speaker_eval_seed: int | None = None,
        seed: int = 42,
    ) -> None:
        self.items: list[tuple[str, list[int], str, int]] = []
        self.target_mode = target_mode
        self.aug_prob = float(aug_prob)
        self.speaker_eval_seed = speaker_eval_seed
        self.seed = int(seed)
        self.epoch = 0

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                raw_text = r.get("text", "")
                tgt_text = normalize_ptbr_truecase(raw_text) if target_mode == "truecase" else normalize_ptbr_eval(raw_text)
                if not tgt_text:
                    continue
                wav_p = str(data_root / r["audio"])
                nf = int(r["nframes"]) if "nframes" in r else wav_nframes(Path(wav_p))
                ids = sp.encode(tgt_text, out_type=int)
                if not ids:
                    continue
                self.items.append((wav_p, ids, raw_text, nf))
        self.lengths = [it[3] for it in self.items]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        wav_path, ids, raw_text, _ = self.items[idx]
        wav = read_wav_fast(wav_path)
        if self.speaker_eval_seed is not None:
            rng = np.random.default_rng(self.speaker_eval_seed + idx * 7919)
            wav = augment_speaker_eval(wav, sr=SAMPLE_RATE, rng=rng)
        elif self.aug_prob > 0.0:
            rng = np.random.default_rng(self.seed * 1_000_003 + self.epoch * 500_009 + idx)
            if rng.random() < self.aug_prob:
                wav = make_disjoint_noisy_view(wav, sr=SAMPLE_RATE, rng=rng)
            elif rng.random() < 0.40:
                gain = float(10.0 ** (rng.uniform(-4.0, 4.0) / 20.0))
                wav = np.clip(wav * gain, -1.0, 1.0).astype(np.float32)
        return wav, ids, raw_text


class DurationBucketBatchSampler(Sampler[list[int]]):
    """Duration-only batching so ALL 5 arms receive the EXACT same audio micro-batches in identical order!"""

    def __init__(
        self,
        lengths: list[int],
        max_batch_sec: float = 96.0,
        max_batch_size: int = 20,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.lengths = lengths
        self.max_samples = int(max_batch_sec * SAMPLE_RATE)
        self.max_batch_size = max_batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_batches(self) -> list[list[int]]:
        n = len(self.lengths)
        if not self.shuffle:
            order = sorted(range(n), key=lambda i: self.lengths[i])
        else:
            rng = random.Random(self.seed + self.epoch * 10007)
            order = sorted(range(n), key=lambda i: self.lengths[i] * rng.uniform(0.95, 1.05))
        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max = 0
        for idx in order:
            L = self.lengths[idx]
            new_max = max(cur_max, L)
            if cur and (len(cur) >= self.max_batch_size or new_max * (len(cur) + 1) > self.max_samples):
                batches.append(cur)
                cur = [idx]
                cur_max = L
            else:
                cur.append(idx)
                cur_max = new_max
        if cur:
            batches.append(cur)
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch * 10007 + 1)
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        yield from self._build_batches()

    def __len__(self) -> int:
        return len(self._build_batches())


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
    raw_texts = [t for _, _, t in batch]
    return wav_t, wav_len_t, rnnt_targets, ctc_targets, tgt_len_t, raw_texts


@torch.no_grad()
def evaluate_v2(
    model: FastConformerV2ASR,
    loader: DataLoader,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    """Evaluate RNN-T greedy (primary) + CTC loss/WER (diagnostic) across all v2 metrics."""
    model.eval()
    refs_raw: list[str] = []
    hyps_rnnt: list[str] = []
    hyps_ctc: list[str] = []
    ctc_losses: list[float] = []
    utt_tgt_lens: list[int] = []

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
        dec_rnnt = model.decode_rnnt_greedy(enc, enc_lens, sp, max_sym_per_frame=5)

        refs_raw.extend(raw_texts)
        hyps_rnnt.extend(dec_rnnt)
        hyps_ctc.extend(dec_ctc)
        ctc_losses.extend(per_tok)
        utt_tgt_lens.extend(tgt_lens.tolist())

    sum_rnnt, utts_rnnt = compute_v2_utterance_stats(refs_raw, hyps_rnnt, ctc_losses, utt_tgt_lens)
    sum_ctc, _ = compute_v2_utterance_stats(refs_raw, hyps_ctc, ctc_losses, utt_tgt_lens)
    sum_rnnt["ctc_norm_wer_pct"] = sum_ctc["norm_wer_pct"]
    sum_rnnt["ctc_norm_cer_pct"] = sum_ctc["norm_cer_pct"]
    return sum_rnnt, utts_rnnt


def verify_prereg_sha256(prereg_path: Path, sha_path: Path) -> tuple[dict, str]:
    assert prereg_path.exists(), f"Missing pre-registration file: {prereg_path}"
    assert sha_path.exists(), f"Missing pre-registration SHA-256 lock file: {sha_path}"
    raw_bytes = prereg_path.read_bytes()
    actual = hashlib.sha256(raw_bytes).hexdigest()
    expected = sha_path.read_text(encoding="utf-8").strip().split()[0].lower()
    assert actual == expected, f"Pre-reg SHA-256 MISMATCH! actual={actual} vs expected={expected}"
    return json.loads(raw_bytes.decode("utf-8")), actual


def train_and_eval_arm(
    arm: dict,
    seed: int,
    prereg: dict,
    root: Path,
    device: torch.device,
) -> dict:
    arm_name = arm["name"]
    run_id = f"{arm_name}_s{seed}"
    run_dir = root / "phase4" / "runs" / "gate41a" / run_id
    eval_file = run_dir / "eval_results.json"
    if eval_file.exists():
        print(f"[SKIP] {run_id} already finished -> {eval_file}", flush=True)
        return json.loads(eval_file.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir = root / "data"
    tr_cfg = prereg["training"]
    m_cfg = prereg["model_pilot"]

    tok_path = root / arm["tokenizer"]
    sp = spm.SentencePieceProcessor(model_file=str(tok_path))

    train_ds = Gate41ADataset(
        root / prereg["datasets"]["train_jsonl"],
        sp,
        data_dir,
        target_mode=arm["target_mode"],
        aug_prob=float(tr_cfg["aug_prob"]),
        seed=seed,
    )
    val_clean_ds = Gate41ADataset(root / prereg["datasets"]["val_clean_jsonl"], sp, data_dir, target_mode=arm["target_mode"])
    val_spk_ds = Gate41ADataset(
        root / prereg["datasets"]["val_clean_jsonl"],
        sp,
        data_dir,
        target_mode=arm["target_mode"],
        speaker_eval_seed=12345,
    )
    dev_md_ds = Gate41ADataset(root / prereg["datasets"]["dev_multidomain_jsonl"], sp, data_dir, target_mode=arm["target_mode"])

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

    cfg = V2Config(
        vocab_size=sp.get_piece_size(),
        n_mels=80,
        stem_channels=int(m_cfg["stem_channels"]),
        d_model=int(m_cfg["d_model"]),
        n_layers=int(m_cfg["n_layers"]),
        n_heads=int(m_cfg["n_heads"]),
        ffn_hidden=int(m_cfg["ffn_hidden"]),
        max_seq_len=384,
        stu_k=int(m_cfg["stu_k"]),
        pred_dim=int(m_cfg["pred_dim"]),
        joint_dim=int(m_cfg["joint_dim"]),
        dropout=float(tr_cfg["dropout"]),
        grad_checkpoint=bool(tr_cfg["grad_checkpoint"]),
        init_seed=seed,
        use_g6_attn_gate=bool(arm["use_g6_attn_gate"]),
        g6_init_bias=float(m_cfg["g6_init_bias"]),
        use_direct_ag=bool(arm["use_direct_ag"]),
        freq_width=int(tr_cfg["freq_width"]),
        time_masks=int(tr_cfg["time_masks"]),
    )

    seed_everything(seed)
    model = FastConformerV2ASR(cfg).to(device)
    # Reset global RNG after deterministic per-parameter SHA-256 init so dropout streams match bit-for-bit!
    seed_everything(seed)

    pcounts = model.count_params()
    muon_params, adamw_params = model.split_muon_adamw_params()
    opt = HybridMuon(
        muon_params=muon_params,
        adamw_params=adamw_params,
        lr_muon=float(tr_cfg["lr_muon"]),
        lr_adamw=float(tr_cfg["lr_adamw"]),
        weight_decay=float(tr_cfg["wd"]),
    )
    ema = CPUEma(model, decay=float(tr_cfg["ema_decay"]))

    epochs = int(tr_cfg["epochs"])
    grad_accum = int(tr_cfg["grad_accum"])
    ctc_weight = float(tr_cfg["ctc_weight"])
    max_joint_elems = int(tr_cfg["max_joint_elems"])

    steps_est = 0
    for ep in range(epochs):
        train_sampler.set_epoch(ep)
        steps_est += math.ceil(len(train_sampler) / grad_accum)
    total_steps = steps_est
    warmup_steps = max(1, int(total_steps * float(tr_cfg["warmup_frac"])))

    print(
        f"\n=== Gate 4.1A Run: {run_id} | g6={cfg.use_g6_attn_gate} ag={cfg.use_direct_ag} vocab={cfg.vocab_size} ({arm['target_mode']}) ===\n"
        f"  Params: total={pcounts['total']/1e6:.3f}M (muon={pcounts['muon']/1e6:.3f}M, adamw={pcounts['adamw']/1e6:.3f}M)\n"
        f"  Train : {len(train_ds):,} clips x {epochs} ep = {total_steps:,} steps (warmup={warmup_steps})",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    global_step = 0
    history = []

    for ep in range(epochs):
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
        step_rnnt_sum = 0.0
        step_ctc_sum = 0.0
        win_rnnt, win_ctc, win_steps = 0.0, 0.0, 0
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
            rnnt_sum_val = 0.0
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
                r_loss = torchaudio.functional.rnnt_loss(joint_sub.float(), t_sub, el_sub, tl_sub, blank=0, reduction="sum")
                if torch.isfinite(r_loss):
                    r_loss.backward()
                    rnnt_sum_val += float(r_loss.detach().item())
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
                step_rnnt_sum += rnnt_sum_val
                step_ctc_sum += float(ctc_loss_sum.detach().item())
                step_tok_sum += n_tok
            else:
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
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    global_step += 1
                    ema.update(model, global_step)
                    win_rnnt += step_rnnt_sum * inv_tok
                    win_ctc += step_ctc_sum * inv_tok
                    win_steps += 1
                else:
                    opt.zero_grad(set_to_none=True)

                micro_in_step = 0
                step_tok_sum = 0
                step_rnnt_sum = 0.0
                step_ctc_sum = 0.0

                if global_step % 200 == 0 or global_step == 1 or global_step == total_steps:
                    dt = max(1e-6, time.perf_counter() - t_win)
                    vram = torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0
                    print(
                        f"  [{run_id} ep {ep+1}/{epochs} st {global_step:4d}/{total_steps}] "
                        f"rnnt={win_rnnt/max(1,win_steps):.3f} ctc={win_ctc/max(1,win_steps):.3f} | "
                        f"{win_steps/dt:.2f} st/s | vram={vram:.0f}MiB",
                        flush=True,
                    )
                    t_win = time.perf_counter()
                    win_rnnt = win_ctc = 0.0
                    win_steps = 0

        # End-of-epoch quick val_clean EMA check
        bk = ema.swap_into(model)
        vc_ep, _ = evaluate_v2(model, val_clean_loader, sp, device)
        ema.restore(model, bk)
        history.append({"epoch": ep + 1, "step": global_step, "elapsed_sec": round(time.perf_counter() - t0, 1), "val_clean_ema": vc_ep})
        print(
            f"  ==> [{run_id} ep {ep+1}/{epochs} | {history[-1]['elapsed_sec']:.0f}s] "
            f"val_clean EMA: normWER={vc_ep['norm_wer_pct']:.2f}% tcWER={vc_ep['tc_wer_pct']:.2f}% "
            f"punctF1={vc_ep['punct_f1_pct']:.1f}% caseAcc={vc_ep['case_acc_pct']:.1f}%",
            flush=True,
        )

    # Save final EMA checkpoint
    bk = ema.swap_into(model)
    final_ckpt = run_dir / "final_ema.pt"
    torch.save({"cfg": asdict(cfg), "arm": arm, "seed": seed, "state_dict": model.state_dict()}, final_ckpt)

    # 1. Evaluate FP32 (unfolded EMA) on all 3 splits
    fp32_eval = {}
    fp32_utts = {}
    for split_name, loader in [("val_clean", val_clean_loader), ("val_spk", val_spk_loader), ("dev_multidomain", dev_md_loader)]:
        s, u = evaluate_v2(model, loader, sp, device)
        fp32_eval[split_name] = s
        fp32_utts[split_name] = u

    # 2. Fold STU -> Conv1d(k=63) + Direct-AG -> norm/bias/rows & verify exact fold parity on T=30!
    folded = model.fold_v2_for_export(half_width=31).to(device).eval()
    probe_feats = torch.randn(2, 240, 80, device=device)
    probe_ml = torch.tensor([240, 180], dtype=torch.long, device=device)
    with torch.no_grad():
        e_orig, _, _ = model.encode_from_feats(probe_feats, probe_ml)
        e_fold, _, _ = folded.encode_from_feats(probe_feats, probe_ml)
        fold_parity_max_diff = float((e_orig - e_fold).abs().max().item())

    # 3. Evaluate folded-k63 zero-shot ORT-matched W4A8 on all 3 splits
    folded.set_qat(True, default_bits=4)
    w4a8_eval = {}
    w4a8_utts = {}
    for split_name, loader in [("val_clean", val_clean_loader), ("val_spk", val_spk_loader), ("dev_multidomain", dev_md_loader)]:
        s, u = evaluate_v2(folded, loader, sp, device)
        w4a8_eval[split_name] = s
        w4a8_utts[split_name] = u

    ema.restore(model, bk)
    elapsed = round(time.perf_counter() - t0, 1)
    vram_peak = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if device.type == "cuda" else 0.0

    result = {
        "run_id": run_id,
        "arm": arm_name,
        "seed": seed,
        "target_mode": arm["target_mode"],
        "use_g6_attn_gate": cfg.use_g6_attn_gate,
        "use_direct_ag": cfg.use_direct_ag,
        "vocab_size": cfg.vocab_size,
        "params": pcounts,
        "total_steps": global_step,
        "elapsed_sec": elapsed,
        "peak_vram_reserved_mib": vram_peak,
        "fold_parity_max_abs_diff_t30": round(fold_parity_max_diff, 7),
        "fp32": fp32_eval,
        "fold_k63_w4a8": w4a8_eval,
        "w4a8_minus_fp32_norm_wer_pp": {
            k: round(w4a8_eval[k]["norm_wer_pct"] - fp32_eval[k]["norm_wer_pct"], 2)
            for k in ("val_clean", "val_spk", "dev_multidomain")
        },
        "history": history,
    }
    eval_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "fp32_utts.json").write_text(json.dumps(fp32_utts, ensure_ascii=False), encoding="utf-8")
    (run_dir / "w4a8_utts.json").write_text(json.dumps(w4a8_utts, ensure_ascii=False), encoding="utf-8")

    print(
        f"=== DONE {run_id} ({elapsed/60:.1f}m, peakVRAM={vram_peak:.0f}MiB, foldDiff={fold_parity_max_diff:.2e}) ===\n"
        f"  FP32 : clean={fp32_eval['val_clean']['norm_wer_pct']:.2f}% (tc={fp32_eval['val_clean']['tc_wer_pct']:.2f}%, pF1={fp32_eval['val_clean']['punct_f1_pct']:.1f}%, case={fp32_eval['val_clean']['case_acc_pct']:.1f}%) | "
        f"spk={fp32_eval['val_spk']['norm_wer_pct']:.2f}% | devMD={fp32_eval['dev_multidomain']['norm_wer_pct']:.2f}%\n"
        f"  W4A8 : clean={w4a8_eval['val_clean']['norm_wer_pct']:.2f}% ({result['w4a8_minus_fp32_norm_wer_pp']['val_clean']:+.2f}pp) | "
        f"spk={w4a8_eval['val_spk']['norm_wer_pct']:.2f}% ({result['w4a8_minus_fp32_norm_wer_pp']['val_spk']:+.2f}pp) | "
        f"devMD={w4a8_eval['dev_multidomain']['norm_wer_pct']:.2f}% ({result['w4a8_minus_fp32_norm_wer_pp']['dev_multidomain']:+.2f}pp)",
        flush=True,
    )
    del model, folded, opt, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def aggregate_and_bootstrap(prereg: dict, prereg_sha: str, root: Path) -> dict:
    arms = [a["name"] for a in prereg["arms"]]
    seeds = list(prereg["seeds"])
    runs_dir = root / "phase4" / "runs" / "gate41a"
    splits = ("val_clean", "val_spk", "dev_multidomain")

    per_run = {}
    fp32_utts_by_run = {}
    w4a8_utts_by_run = {}
    for arm_name in arms:
        for seed in seeds:
            rid = f"{arm_name}_s{seed}"
            per_run[rid] = json.loads((runs_dir / rid / "eval_results.json").read_text(encoding="utf-8"))
            fp32_utts_by_run[rid] = json.loads((runs_dir / rid / "fp32_utts.json").read_text(encoding="utf-8"))
            w4a8_utts_by_run[rid] = json.loads((runs_dir / rid / "w4a8_utts.json").read_text(encoding="utf-8"))

    # Per-arm 2-seed means
    arm_means = {}
    for arm_name in arms:
        r_list = [per_run[f"{arm_name}_s{s}"] for s in seeds]
        arm_means[arm_name] = {}
        for prec in ("fp32", "fold_k63_w4a8"):
            arm_means[arm_name][prec] = {}
            for sp_name in splits:
                arm_means[arm_name][prec][sp_name] = {
                    k: round(float(np.mean([r[prec][sp_name][k] for r in r_list])), 2)
                    for k in ("norm_wer_pct", "norm_cer_pct", "tc_wer_pct", "tc_cer_pct", "punct_f1_pct", "case_acc_pct")
                }
            arm_means[arm_name][prec]["mean_3split_norm_wer"] = round(
                float(np.mean([arm_means[arm_name][prec][sp]["norm_wer_pct"] for sp in splits])), 2
            )
            arm_means[arm_name][prec]["mean_3split_tc_wer"] = round(
                float(np.mean([arm_means[arm_name][prec][sp]["tc_wer_pct"] for sp in splits])), 2
            )
        arm_means[arm_name]["mean_w4a8_gap_norm_wer_pp"] = round(
            arm_means[arm_name]["fold_k63_w4a8"]["mean_3split_norm_wer"]
            - arm_means[arm_name]["fp32"]["mean_3split_norm_wer"],
            2,
        )

    # Pooled 2-seed utterance concatenation (note: clusters remain keyed by ref_norm, pooling across seeds!)
    def _pool_utts(utts_dict, arm_name, split_name):
        out = []
        for s in seeds:
            out.extend(utts_dict[f"{arm_name}_s{s}"][split_name])
        return out

    bootstraps = {}
    for prec_label, utts_dict in [("fp32", fp32_utts_by_run), ("fold_k63_w4a8", w4a8_utts_by_run)]:
        bootstraps[prec_label] = {}
        # 1. Every true-case architecture arm vs 41a_truecase1536
        for cand in ("41a_g6", "41a_direct_ag", "41a_g6_plus_ag"):
            key = f"{cand}_vs_41a_truecase1536"
            bootstraps[prec_label][key] = {}
            for sp_name in splits:
                ua = _pool_utts(utts_dict, "41a_truecase1536", sp_name)
                ub = _pool_utts(utts_dict, cand, sp_name)
                bootstraps[prec_label][key][sp_name] = {
                    "norm_wer": paired_cluster_bootstrap_v2(ua, ub, metric="wer", n_boot=10000, seed=2026),
                    "tc_wer": paired_cluster_bootstrap_v2(ua, ub, metric="tc_wer", n_boot=10000, seed=2026),
                }
        # 2. True-case arms vs v1.0 lowercase anchor on normalized WER
        for cand in ("41a_truecase1536", "41a_g6", "41a_direct_ag", "41a_g6_plus_ag"):
            key = f"{cand}_vs_41a_v1_norm1024"
            bootstraps[prec_label][key] = {}
            for sp_name in splits:
                ua = _pool_utts(utts_dict, "41a_v1_norm1024", sp_name)
                ub = _pool_utts(utts_dict, cand, sp_name)
                bootstraps[prec_label][key][sp_name] = {
                    "norm_wer": paired_cluster_bootstrap_v2(ua, ub, metric="wer", n_boot=10000, seed=2026),
                    "norm_cer": paired_cluster_bootstrap_v2(ua, ub, metric="cer", n_boot=10000, seed=2026),
                }

    # Pick winning true-case arm by lowest 3-split mean folded W4A8 normalized WER (tie-break: FP32 3-split mean)
    tc_arms = ["41a_truecase1536", "41a_g6", "41a_direct_ag", "41a_g6_plus_ag"]
    winner = min(
        tc_arms,
        key=lambda a: (arm_means[a]["fold_k63_w4a8"]["mean_3split_norm_wer"], arm_means[a]["fp32"]["mean_3split_norm_wer"]),
    )

    agg = {
        "prereg_sha256": prereg_sha,
        "winner_truecase_arm": winner,
        "arm_means": arm_means,
        "bootstraps_pooled_10k": bootstraps,
        "per_run_summary": {
            rid: {
                k: v for k, v in r.items() if k != "history"
            }
            for rid, r in per_run.items()
        },
    }
    out_p = root / "phase4" / "results_41" / "gate41a_summary.json"
    out_p.write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Gate 4.1A Aggregated Summary Saved -> {out_p} | Winner={winner} ===", flush=True)
    return agg


def main() -> None:
    root = repo_root()
    p = argparse.ArgumentParser()
    p.add_argument("--prereg", type=str, default=str(root / "phase4" / "results_41" / "gate41_prereg.json"))
    p.add_argument("--prereg-sha", type=str, default=str(root / "phase4" / "results_41" / "gate41_prereg.sha256"))
    p.add_argument("--only-arm", type=str, default="")
    p.add_argument("--only-seed", type=int, default=0)
    p.add_argument("--aggregate-only", action="store_true")
    args = p.parse_args()

    prereg, sha = verify_prereg_sha256(Path(args.prereg), Path(args.prereg_sha))
    print(f"[PREREG VERIFIED] SHA-256 = {sha}", flush=True)

    if args.aggregate_only:
        aggregate_and_bootstrap(prereg, sha, root)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.78, device=0)
        print(f"[CUDA] {torch.cuda.get_device_name(0)} | per_process_memory_fraction=0.78 (<3.2 GB)", flush=True)

    for seed in prereg["seeds"]:
        if args.only_seed and seed != args.only_seed:
            continue
        for arm in prereg["arms"]:
            if args.only_arm and arm["name"] != args.only_arm:
                continue
            train_and_eval_arm(arm, int(seed), prereg, root, device)

    if not args.only_arm and not args.only_seed:
        aggregate_and_bootstrap(prereg, sha, root)


if __name__ == "__main__":
    main()
