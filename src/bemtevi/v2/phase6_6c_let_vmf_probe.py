"""Phase 6 — Gate 6C Track 6C.2b: Fast 25-Minute Probe Gate —
Bidirectional `320ms` (`8`-Frame) Masked-Span `LeT vMF` Speech-JEPA vs Gate `5W.1` Causal `80ms` `LeT vMF`.

Design:
  1. Exact `4x 40ms` encoder (`FastConformerV3ASR`, `build_v3_40ms_tdt_config(seed=42)`).
  2. Unlabeled training (`transcripts_read = False`, ZERO blind test access!) for `2` epochs on
     `train_16a_40h.jsonl` (`18,299` clips):
       - Mask `50%` of `40ms` frames in contiguous `8`-frame (`320ms`) spans, replacing masked stem
         frames with a learnable `[MASK]` vector (`mask_embed` of shape `(d_model,)`).
       - Compute non-collapsible `LeT` target representations on the **unmasked** clean sequence
         (`extract_clean_40ms_targets` via fixed semi-orthogonal projector `P_orth`, exact Gate `5W.1`
         target space so collapse is mathematically prevented with ZERO EMA and ZERO SIGReg!), AND
         stop-grad unmasked encoder states `enc_unmasked.detach()` for the `0.05` `t+4` (`160ms`)
         bidirectional context consistency loss (`1 - cos(h_masked[:, :-4], enc_unmasked[:, 4:].detach())`).
       - Primary loss: exact `VMFMixtureHead` (`K=1024, kappa=8*sqrt(D), gate_stopgrad=True`, unit-RMS norm)
         evaluated strictly on the masked `320ms` span frames!
       - Saves atomic per-epoch `epoch_resume.pt`.
  3. Evaluation (strictly on `val_clean` + `val_spk`, ZERO blind test access!):
       - LatentLab `#69` batch-centered `eRank` (`bc_eRank`), naive `eRank`, `Ctrl-Var %`, and blank-collapse check.
       - Frozen Linear CTC Probe (`nn.Linear(d_model, vocab_size)` trained on `train_16a_40h.jsonl` for 1 full
         epoch, ALSO evaluated at exact step `300` for 100% apples-to-apples comparison vs Gate `5W.1`!).
       - Compares (1) Random-init encoder (`seed=42`), (2) Gate `5W.1` Causal `80ms` `LeT vMF` (loaded
         from `phase5/results_5w/track5w1_summary.json`), and (3) Bidirectional `320ms` Masked-Span `LeT vMF`.
  4. Evaluates pre-registered verdict `H6C.2b`:
       - `PROMOTE_TO_FULL_GATE_6D` ONLY if Bidirectional `320ms` Masked-Span `LeT vMF` beats Gate `5W.1`
         causal `80ms` `LeT vMF` frozen linear CTC probe by `<= -10.0 pp` `val_clean` CTC WER with
         `bc_eRank >= 15.0` and `< 5%` blank collapse.
       - `DROP` otherwise.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from bemtevi.train.blocks import _length_mask
from bemtevi.v2.augment_v2 import make_disjoint_noisy_view
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, ctc_greedy_decode
from bemtevi.v2.phase5_5d_models import FastConformerV3ASR
from bemtevi.v2.phase5_5w_let_vmf import (
    VMFMixtureHead,
    compute_latentlab_diagnostics,
    extract_clean_40ms_targets,
    make_fixed_mel_patch_projector,
)
from bemtevi.v2.phase5_5w_track1 import build_v3_40ms_tdt_config
from bemtevi.v2.phase6_6a_normuon_pe import HybridNorMuonPE
from bemtevi.v2.run_gate41a import (
    DurationBucketBatchSampler,
    Gate41ADataset,
    collate_hybrid,
    cosine_lr_mult,
    read_wav_fast,
    seed_everything,
    verify_prereg_sha256,
)
from bemtevi.v2.tokenizer import SAMPLE_RATE, repo_root


def generate_contiguous_span_mask(
    enc_lens: torch.Tensor,
    max_T: int,
    mask_ratio: float = 0.50,
    span_len: int = 8,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate boolean mask `(B, max_T)` masking `~mask_ratio` of valid frames in contiguous `span_len`-frame spans.

    Guaranteed:
      - Padded positions (`t >= enc_lens[b]`) are ALWAYS `False`.
      - Every utterance with `L >= 2` has at least 1 masked frame and at least 1 unmasked context frame.
    """
    B = enc_lens.size(0)
    lens_cpu = enc_lens.detach().cpu().tolist()
    mask = torch.zeros((B, max_T), dtype=torch.bool)
    for b, L in enumerate(lens_cpu):
        if L < 2:
            continue
        target_m = max(1, min(L - 1, int(round(L * mask_ratio))))
        sl = min(span_len, max(1, L - 1))
        n_spans = max(1, int(math.ceil(target_m / float(sl))))
        max_start = max(1, L - sl + 1)
        # Draw span start indices deterministically on CPU
        starts = torch.randint(0, max_start, (n_spans * 2,), generator=gen).tolist()
        cur = 0
        for st in starts:
            if cur >= target_m:
                break
            en = min(L, st + sl)
            for t in range(st, en):
                if not mask[b, t]:
                    mask[b, t] = True
                    cur += 1
                    if cur >= target_m:
                        break
        # Guarantee at least one unmasked context frame
        if int(mask[b, :L].sum().item()) >= L:
            mask[b, 0] = False
    return mask.to(device=enc_lens.device)


def encode_blocks_bidirectional(
    model: FastConformerV3ASR,
    x_stem: torch.Tensor,
    enc_lens: torch.Tensor,
    use_grad_checkpoint: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run all 8 FastConformerV3ASR blocks + enc_norm bidirectionally from stem features."""
    valid_mask = _length_mask(enc_lens, x_stem.size(1))
    x = x_stem * valid_mask.unsqueeze(-1).to(x_stem.dtype)
    for blk in model.blocks:
        if use_grad_checkpoint and model.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            x = checkpoint(blk, x, valid_mask, use_reentrant=False)
        else:
            x = blk(x, valid_mask)
    x = model.enc_norm(x) * valid_mask.unsqueeze(-1).to(x.dtype)
    return x, valid_mask


class UnlabeledAudioOnlyDataset(Dataset):
    """Strictly audio-only dataset from `train_16a_40h.jsonl` (`transcripts_read = False`)."""

    def __init__(self, jsonl_path: Path, data_dir: Path, aug_prob: float = 0.4, seed: int = 42) -> None:
        self.items: list[Path] = []
        self.lengths: list[int] = []
        self.aug_prob = float(aug_prob)
        self.seed = int(seed)
        self.epoch = 0
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                # Intentionally NEVER read row["text"]!
                wav_p = data_dir / row["audio"]
                dur = float(row.get("duration", 0.0))
                self.items.append(wav_p)
                self.lengths.append(max(1600, int(round(dur * SAMPLE_RATE))))

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        w_clean = read_wav_fast(str(self.items[idx]))
        rng = np.random.default_rng(self.seed * 1_000_003 + self.epoch * 100_003 + idx)
        if self.aug_prob > 0.0 and rng.random() < self.aug_prob:
            w_noisy = make_disjoint_noisy_view(w_clean, sr=SAMPLE_RATE, rng=rng)
        else:
            w_noisy = w_clean
        return torch.from_numpy(np.ascontiguousarray(w_clean, dtype=np.float32)), torch.from_numpy(
            np.ascontiguousarray(w_noisy, dtype=np.float32)
        )


def collate_unlabeled_pair(batch):
    lens = torch.tensor([x[0].numel() for x in batch], dtype=torch.long)
    max_l = int(lens.max().item())
    w_c = torch.zeros((len(batch), max_l), dtype=torch.float32)
    w_n = torch.zeros((len(batch), max_l), dtype=torch.float32)
    for i, (c, n) in enumerate(batch):
        w_c[i, : c.numel()] = c
        w_n[i, : n.numel()] = n
    return w_c, w_n, lens


def run_frozen_linear_ctc_probe_6c(
    model: FastConformerV3ASR,
    train_ds: Gate41ADataset,
    val_clean_loader: DataLoader,
    val_spk_loader: DataLoader,
    sp: spm.SentencePieceProcessor,
    seed: int,
    lr: float,
    grad_clip: float,
    device: torch.device,
    eval_at_step_300: bool = True,
) -> dict:
    """Frozen linear CTC probe (`d -> V_ctc`) trained for 1 full epoch on `train_16a_40h.jsonl`,
    with exact intermediate evaluation at step 300 (apples-to-apples vs Gate 5W.1!) AND end of epoch 1.
    """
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
    loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=collate_hybrid,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    @torch.no_grad()
    def _eval_probe(ev_loader: DataLoader) -> dict:
        probe_head.eval()
        refs, hyps, losses, tlens = [], [], [], []
        blank_frames = 0
        total_frames = 0
        empty_hyps = 0
        for wav, wav_lens, _, ctc_tgt, tgt_lens, raw_texts in ev_loader:
            wav = wav.to(device, non_blocking=True)
            wl = wav_lens.to(device, non_blocking=True)
            ct = ctc_tgt.to(device, non_blocking=True)
            tl = tgt_lens.long().to(device, non_blocking=True)
            enc, enc_lens, _ = model.encode(wav, wl, apply_specaug=False)
            logits = probe_head(enc)
            preds = logits.argmax(dim=-1)
            for bi in range(preds.size(0)):
                L = int(enc_lens[bi].item())
                total_frames += L
                blank_frames += int((preds[bi, :L] == 0).sum().item())
            lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            lvec = F.ctc_loss(lp, ct, enc_lens, tl, blank=0, reduction="none", zero_infinity=True)
            per_tok = (lvec / tl.float().clamp_min(1.0)).cpu().tolist()
            dec = ctc_greedy_decode(logits, enc_lens, sp, blank_id=0)
            empty_hyps += sum(1 for d in dec if not d.strip())
            refs.extend(raw_texts)
            hyps.extend(dec)
            losses.extend(per_tok)
            tlens.extend(tgt_lens.tolist())
        st, _ = compute_v2_utterance_stats(refs, hyps, losses, tlens)
        probe_head.train()
        return {
            "ctc_loss_per_tok": st["ctc_loss"],
            "norm_wer_pct": st["norm_wer_pct"],
            "norm_cer_pct": st["norm_cer_pct"],
            "blank_frame_pct": round(100.0 * blank_frames / max(1, total_frames), 2),
            "empty_hyp_pct": round(100.0 * empty_hyps / max(1, len(hyps)), 2),
        }

    t0 = time.perf_counter()
    step = 0
    loss_hist: list[float] = []
    eval_step300: dict | None = None
    probe_head.train()

    for wav, wav_lens, _, ctc_tgt, tgt_lens, _ in loader:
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
            torch.nn.utils.clip_grad_norm_(probe_head.parameters(), float(grad_clip))
            opt.step()
            loss_hist.append(float(loss.item()))
        step += 1
        if eval_at_step_300 and step == 300:
            eval_step300 = {
                "step": 300,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "val_clean": _eval_probe(val_clean_loader),
                "val_spk": _eval_probe(val_spk_loader),
            }

    eval_ep1 = {
        "step": step,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "val_clean": _eval_probe(val_clean_loader),
        "val_spk": _eval_probe(val_spk_loader),
    }
    for p in model.parameters():
        p.requires_grad_(True)
    del probe_head, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "total_steps_ep1": step,
        "lr": float(lr),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "train_loss_first20": round(float(np.mean(loss_hist[:20])), 4) if loss_hist else None,
        "train_loss_last20": round(float(np.mean(loss_hist[-20])), 4) if loss_hist else None,
        "step_300": eval_step300,
        "epoch_1": eval_ep1,
    }


def main() -> None:
    root = repo_root()
    prereg, prereg_sha = verify_prereg_sha256(
        root / "phase6" / "gate6c_prereg.json",
        root / "phase6" / "gate6c_prereg.sha256",
    )
    print(f"[6C.2b PREREG LOCKED] SHA-256 = {prereg_sha}", flush=True)

    p2b = prereg["track_6c2b"]
    pt_cfg = p2b["pretrain_config"]
    pr_cfg = p2b["probe_config"]
    ds_cfg = p2b["datasets"]
    seed = int(pt_cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(prereg["hardware"]["cuda_memory_fraction"]), device=0)
        print(f"[CUDA] {torch.cuda.get_device_name(0)} | mem_frac={prereg['hardware']['cuda_memory_fraction']}", flush=True)

    out_dir = root / "phase6" / "results_6c"
    run_dir = root / "phase6" / "runs" / "gate6c" / "track6c2b_let_vmf_320ms"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    sp = spm.SentencePieceProcessor(model_file=str(root / p2b["tokenizer"]["path"]))
    data_dir = root / "data"

    # Load Gate 5W.1 causal 80ms LeT vMF reference directly from phase5/results_5w/track5w1_summary.json
    ref_5w1 = json.loads((root / p2b["baseline_5w1_loaded"]["source_file"]).read_text(encoding="utf-8"))
    ref_5w1_causal_s42 = ref_5w1["pre_ft_diagnostics"]["5w_v3_let_vmf_jepa_s42"]
    ref_5w1_causal_mean = ref_5w1["arm_means"]["5w_v3_let_vmf_jepa"]["pre_ft_diagnostics_mean"]
    ref_5w1_scratch_s42 = ref_5w1["pre_ft_diagnostics"]["5w_v3_scratch_s42"]

    val_clean_ds = Gate41ADataset(root / ds_cfg["val_clean_jsonl"], sp, data_dir, target_mode="truecase")
    val_spk_ds = Gate41ADataset(
        root / ds_cfg["val_spk_jsonl"], sp, data_dir, target_mode="truecase", speaker_eval_seed=int(ds_cfg["val_spk_seed"])
    )
    probe_train_ds = Gate41ADataset(root / ds_cfg["train_jsonl"], sp, data_dir, target_mode="truecase", aug_prob=0.0, seed=seed)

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

    # ------------------------------------------------------------------
    # 1. Baseline 1: Random-Init Encoder (`seed=42`) Diagnostics + 300-step & 1-epoch Probe
    # ------------------------------------------------------------------
    rand_diag_p = run_dir / "random_init_diag.json"
    if rand_diag_p.exists():
        rand_res = json.loads(rand_diag_p.read_text(encoding="utf-8"))
        print(f"[SKIP] Random-init probe already cached -> {rand_diag_p}", flush=True)
    else:
        cfg_r = build_v3_40ms_tdt_config(seed)
        cfg_r.dropout = 0.0
        seed_everything(seed)
        m_rand = FastConformerV3ASR(cfg_r).to(device).eval()
        ll_rand = compute_latentlab_diagnostics(m_rand, val_clean_loader, val_spk_loader, device)
        pr_rand = run_frozen_linear_ctc_probe_6c(
            m_rand,
            probe_train_ds,
            val_clean_loader,
            val_spk_loader,
            sp,
            seed=seed,
            lr=float(pr_cfg["lr"]),
            grad_clip=float(pr_cfg["grad_clip"]),
            device=device,
            eval_at_step_300=True,
        )
        rand_res = {"latentlab": ll_rand, "frozen_linear_ctc_probe": pr_rand}
        rand_diag_p.write_text(json.dumps(rand_res, indent=2, allow_nan=False), encoding="utf-8")
        print(
            f"[6C.2b Random-Init s42] bc_eRank={ll_rand['batch_centered_erank_clean']:.2f} | "
            f"step300 WER={pr_rand['step_300']['val_clean']['norm_wer_pct']:.2f}% (blank={pr_rand['step_300']['val_clean']['blank_frame_pct']:.1f}%) | "
            f"ep1 WER={pr_rand['epoch_1']['val_clean']['norm_wer_pct']:.2f}% (blank={pr_rand['epoch_1']['val_clean']['blank_frame_pct']:.1f}%)",
            flush=True,
        )
        del m_rand
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. Bidirectional 320ms (8-frame) Masked-Span LeT vMF Pretraining (2 epochs, unlabeled)
    # ------------------------------------------------------------------
    pt_ckpt = run_dir / "bidir_320ms_let_vmf.pt"
    pt_meta_p = run_dir / "pretrain_meta.json"
    if pt_ckpt.exists() and pt_meta_p.exists():
        pt_meta = json.loads(pt_meta_p.read_text(encoding="utf-8"))
        print(f"[SKIP] Bidirectional 320ms LeT vMF pretrain already complete -> {pt_ckpt}", flush=True)
    else:
        unlabeled_ds = UnlabeledAudioOnlyDataset(
            root / ds_cfg["train_jsonl"],
            data_dir,
            aug_prob=float(pt_cfg["aug_prob"]),
            seed=seed,
        )
        sampler = DurationBucketBatchSampler(
            unlabeled_ds.lengths,
            max_batch_sec=float(pt_cfg["max_batch_sec"]),
            max_batch_size=int(pt_cfg["max_batch_size"]),
            shuffle=True,
            seed=seed,
        )
        epochs = int(pt_cfg["epochs"])
        steps_est = 0
        for ep in range(epochs):
            sampler.set_epoch(ep)
            steps_est += len(sampler)
        total_steps = steps_est
        warmup_steps = max(1, int(total_steps * float(pt_cfg["warmup_frac"])))

        cfg_pt = build_v3_40ms_tdt_config(seed)
        cfg_pt.dropout = 0.0
        seed_everything(seed)
        model = FastConformerV3ASR(cfg_pt).to(device)
        mask_embed = nn.Parameter(torch.randn(cfg_pt.d_model, device=device) * 0.02)
        vmf_head = VMFMixtureHead(
            d_model=cfg_pt.d_model,
            num_codes=int(pt_cfg["vmf_num_codes"]),
            kappa_mult=float(pt_cfg["vmf_kappa_mult"]),
            gate_stopgrad=bool(pt_cfg["vmf_gate_stopgrad"]),
            chunk_size=1024,
        ).to(device)
        P_orth = make_fixed_mel_patch_projector(
            n_mels=cfg_pt.n_mels,
            patch_frames=int(pt_cfg["target_patch_frames"]),
            d_model=cfg_pt.d_model,
            seed=int(pt_cfg["target_proj_seed"]),
        ).to(device)

        for name, p in model.named_parameters():
            if not name.startswith(("stem.", "blocks.", "enc_norm.")):
                p.requires_grad_(False)
        muon_p, adamw_p, _ = model.split_optimizer_params()
        muon_p = [p for p in muon_p if p.requires_grad]
        adamw_p = [p for p in adamw_p if p.requires_grad] + [mask_embed] + list(vmf_head.parameters())
        all_tr_p = muon_p + adamw_p

        opt = HybridNorMuonPE(
            muon_params=muon_p,
            adamw_params=adamw_p,
            lr_muon=float(pt_cfg["lr_muon"]),
            lr_adamw=float(pt_cfg["lr_adamw"]),
            weight_decay=float(pt_cfg["wd"]),
        )

        start_ep = 0
        global_step = 0
        elapsed_prev = 0.0
        prev_vram = 0.0
        history = []

        resume_p = run_dir / "epoch_resume.pt"
        if resume_p.exists():
            ck = torch.load(resume_p, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            mask_embed.data.copy_(ck["mask_embed"].to(device))
            vmf_head.load_state_dict(ck["vmf_head"])
            opt.load_state_dict(ck["opt"])
            start_ep = int(ck["next_epoch"])
            global_step = int(ck["global_step"])
            elapsed_prev = float(ck["elapsed_sec"])
            prev_vram = float(ck["peak_vram_reserved_mib"])
            history = list(ck["history"])
            print(f"  [RESUME 6C.2b] ep {start_ep+1}/{epochs} (step={global_step})", flush=True)

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        mask_ratio = float(pt_cfg["mask_ratio"])
        span_frames = int(pt_cfg["mask_span_frames"])
        ctx_delta = int(pt_cfg["context_consistency_delta_frames"])
        ctx_w = float(pt_cfg["context_consistency_weight"])
        gclip = float(pt_cfg["grad_clip"])
        lr_m = float(pt_cfg["lr_muon"])
        lr_a = float(pt_cfg["lr_adamw"])

        print(
            f"\n=== 6C.2b BIDIR 320ms MASKED-SPAN LeT vMF PRETRAIN: {len(unlabeled_ds):,} clips x {epochs} ep "
            f"= {total_steps:,} steps | mask={mask_ratio:.0%} x {span_frames}f (320ms) | NO EMA, NO SIGReg ===",
            flush=True,
        )
        t0 = time.perf_counter()

        for ep in range(start_ep, epochs):
            unlabeled_ds.set_epoch(ep)
            sampler.set_epoch(ep)
            loader = DataLoader(
                unlabeled_ds,
                batch_sampler=sampler,
                collate_fn=collate_unlabeled_pair,
                num_workers=2,
                pin_memory=(device.type == "cuda"),
                persistent_workers=False,
            )
            model.train()
            vmf_head.train()
            ep_vmf = ep_ctx = ep_ent = ep_cos = ep_codes = 0.0
            ep_steps = 0
            t_ep = time.perf_counter()

            for w_clean, w_noisy, wlens in loader:
                w_clean = w_clean.to(device, non_blocking=True)
                w_noisy = w_noisy.to(device, non_blocking=True)
                wlens_d = wlens.to(device, non_blocking=True)

                gen = torch.Generator(device="cpu")
                gen.manual_seed(seed * 1_000_003 + global_step * 131 + 17)

                opt.zero_grad(set_to_none=True)

                # Unmasked target branch (strictly stop-grad, NO EMA, NO SIGReg)
                with torch.no_grad():
                    feats_clean, ml_c = model.frontend(w_clean, wlens_d, apply_specaug=False)
                    x_stem_clean, enc_lens_c = model.stem(feats_clean, ml_c)
                    e_clean_40ms = extract_clean_40ms_targets(
                        feats_clean, enc_lens_c, P_orth, patch_frames=int(pt_cfg["target_patch_frames"])
                    )
                    enc_unmasked, _ = encode_blocks_bidirectional(
                        model, x_stem_clean, enc_lens_c, use_grad_checkpoint=False
                    )
                    enc_unmasked = enc_unmasked.detach()

                # Masked context branch: 50% of 40ms frames masked in contiguous 8-frame (320ms) spans
                feats_noisy, ml_n = model.frontend(w_noisy, wlens_d, apply_specaug=True, specaug_gen=gen)
                x_stem_noisy, enc_lens = model.stem(feats_noisy, ml_n)
                B, T_enc, D = x_stem_noisy.shape
                span_mask = generate_contiguous_span_mask(
                    enc_lens, T_enc, mask_ratio=mask_ratio, span_len=span_frames, gen=gen
                )  # (B, T_enc) bool
                x_masked = torch.where(
                    span_mask.unsqueeze(-1),
                    mask_embed.view(1, 1, D).expand(B, T_enc, D),
                    x_stem_noisy,
                )
                h_masked, valid_mask = encode_blocks_bidirectional(
                    model, x_masked, enc_lens, use_grad_checkpoint=True
                )

                # 1. Primary LeT vMF loss strictly on masked 320ms span frames
                h_flat = h_masked[span_mask]
                e_flat = e_clean_40ms[span_mask]
                loss_vmf, st = vmf_head(h_flat, e_flat)

                # 2. + 0.05 t+4 (160ms) bidirectional context consistency against stop-grad unmasked encoder
                loss_ctx = torch.zeros((), device=device, dtype=torch.float32)
                if T_enc > ctx_delta and ctx_w > 0.0:
                    valid_pair = valid_mask[:, :-ctx_delta] & valid_mask[:, ctx_delta:]
                    if valid_pair.any():
                        h_a = F.normalize(h_masked[:, :-ctx_delta][valid_pair].float(), dim=-1)
                        e_b = F.normalize(enc_unmasked[:, ctx_delta:][valid_pair].float(), dim=-1)
                        loss_ctx = (1.0 - (h_a * e_b).sum(dim=-1)).mean()

                loss = loss_vmf + ctx_w * loss_ctx
                if torch.isfinite(loss):
                    loss.backward()
                    mult = cosine_lr_mult(
                        global_step, total_steps, warmup_steps, min_mult=float(pt_cfg["min_lr_mult"])
                    )
                    opt.param_groups[0]["lr"] = lr_m * mult
                    opt.param_groups[1]["lr"] = lr_a * mult
                    torch.nn.utils.clip_grad_norm_(all_tr_p, gclip)
                    opt.step()

                    ep_vmf += float(loss_vmf.detach().item())
                    ep_ctx += float(loss_ctx.detach().item())
                    ep_ent += float(st["gate_entropy"])
                    ep_cos += float(st["mean_max_cos"])
                    ep_codes += float(st["active_codes_in_batch"])
                    ep_steps += 1
                global_step += 1

                if global_step % 300 == 0 or global_step == 1:
                    vram = torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0
                    print(
                        f"  [6C.2b PT ep {ep+1}/{epochs} st {global_step:4d}/{total_steps}] "
                        f"vmf={ep_vmf/max(1,ep_steps):.3f} ctx={ep_ctx/max(1,ep_steps):.3f} "
                        f"H={ep_ent/max(1,ep_steps):.2f} cos={ep_cos/max(1,ep_steps):.3f} "
                        f"codes={ep_codes/max(1,ep_steps):.0f} | vram={vram:.0f}MiB",
                        flush=True,
                    )

            # End-of-epoch LatentLab bc_eRank logging
            ll_ep = compute_latentlab_diagnostics(model, val_clean_loader, val_spk_loader, device)
            cur_elapsed = round(elapsed_prev + (time.perf_counter() - t0), 1)
            rec = {
                "epoch": ep + 1,
                "step": global_step,
                "elapsed_sec": cur_elapsed,
                "epoch_sec": round(time.perf_counter() - t_ep, 1),
                "vmf_nll_mean": round(ep_vmf / max(1, ep_steps), 4),
                "ctx_cos_loss_mean": round(ep_ctx / max(1, ep_steps), 4),
                "gate_entropy_mean": round(ep_ent / max(1, ep_steps), 4),
                "mean_max_cos": round(ep_cos / max(1, ep_steps), 4),
                "mean_active_codes": round(ep_codes / max(1, ep_steps), 1),
                "bc_erank_clean": ll_ep["batch_centered_erank_clean"],
                "bc_erank_spk": ll_ep["batch_centered_erank_spk"],
                "ctrl_var_pct": ll_ep["ctrl_var_pct"],
            }
            history.append(rec)
            print(
                f"  ==> [6C.2b PT ep {ep+1}/{epochs} | {cur_elapsed:.0f}s] "
                f"vmf={rec['vmf_nll_mean']:.3f} ctx={rec['ctx_cos_loss_mean']:.3f} | "
                f"bc_eRank={rec['bc_erank_clean']:.2f}/{rec['bc_erank_spk']:.2f} CtrlVar={rec['ctrl_var_pct']:.1f}%",
                flush=True,
            )

            cur_vram = round(
                max(prev_vram, torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0), 1
            )
            if ep + 1 < epochs:
                tmp_r = run_dir / "epoch_resume.pt.tmp"
                torch.save(
                    {
                        "next_epoch": ep + 1,
                        "global_step": global_step,
                        "elapsed_sec": cur_elapsed,
                        "peak_vram_reserved_mib": cur_vram,
                        "history": history,
                        "model": model.state_dict(),
                        "mask_embed": mask_embed.detach().cpu(),
                        "vmf_head": vmf_head.state_dict(),
                        "opt": opt.state_dict(),
                    },
                    tmp_r,
                )
                tmp_r.replace(resume_p)

        peak_vram = round(
            max(prev_vram, torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0), 1
        )
        enc_sd = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if k.startswith(("stem.", "blocks.", "enc_norm."))
        }
        torch.save({"encoder_state_dict": enc_sd, "seed": seed, "epochs": epochs, "steps": global_step}, pt_ckpt)
        pt_meta = {
            "seed": seed,
            "epochs": epochs,
            "total_steps": global_step,
            "transcripts_read": False,
            "elapsed_sec": round(elapsed_prev + (time.perf_counter() - t0), 1),
            "peak_vram_reserved_mib": peak_vram,
            "history": history,
        }
        pt_meta_p.write_text(json.dumps(pt_meta, indent=2, allow_nan=False), encoding="utf-8")
        if resume_p.exists():
            resume_p.unlink()
        del model, mask_embed, vmf_head, opt, P_orth
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3. Evaluate Bidirectional 320ms Masked-Span LeT vMF on LatentLab + Frozen Linear CTC Probe
    # ------------------------------------------------------------------
    cfg_ev = build_v3_40ms_tdt_config(seed)
    cfg_ev.dropout = 0.0
    seed_everything(seed)
    m_pt = FastConformerV3ASR(cfg_ev).to(device).eval()
    ck = torch.load(str(pt_ckpt), map_location="cpu", weights_only=False)
    _, unexpected = m_pt.load_state_dict(ck["encoder_state_dict"], strict=False)
    assert not unexpected, f"Unexpected keys: {unexpected}"

    ll_pt = compute_latentlab_diagnostics(m_pt, val_clean_loader, val_spk_loader, device)
    pr_pt = run_frozen_linear_ctc_probe_6c(
        m_pt,
        probe_train_ds,
        val_clean_loader,
        val_spk_loader,
        sp,
        seed=seed,
        lr=float(pr_cfg["lr"]),
        grad_clip=float(pr_cfg["grad_clip"]),
        device=device,
        eval_at_step_300=True,
    )
    del m_pt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 4. Pre-Registered Verdict H6C.2b
    # ------------------------------------------------------------------
    h2b = p2b["hypothesis_H6C_2b"]
    ref_5w1_wer_s42 = float(ref_5w1_causal_s42["frozen_linear_ctc_probe"]["val_clean"]["norm_wer_pct"])
    ref_5w1_wer_mean = float(ref_5w1_causal_mean["probe_val_clean_wer"])
    bidir_wer_s300 = float(pr_pt["step_300"]["val_clean"]["norm_wer_pct"])
    bidir_wer_ep1 = float(pr_pt["epoch_1"]["val_clean"]["norm_wer_pct"])
    rand_wer_s300 = float(rand_res["frozen_linear_ctc_probe"]["step_300"]["val_clean"]["norm_wer_pct"])
    rand_wer_ep1 = float(rand_res["frozen_linear_ctc_probe"]["epoch_1"]["val_clean"]["norm_wer_pct"])

    bc_erank = float(ll_pt["batch_centered_erank_clean"])
    empty_pct_ep1 = float(pr_pt["epoch_1"]["val_clean"]["empty_hyp_pct"])
    blank_frame_pct_ep1 = float(pr_pt["epoch_1"]["val_clean"]["blank_frame_pct"])
    # Blank collapse check: < 5% empty decoded clips (and not > 95% blank frames)
    no_blank_collapse = (empty_pct_ep1 < float(h2b["max_blank_collapse_pct"])) and (blank_frame_pct_ep1 < 95.0)

    diff_ep1_vs_5w1 = round(bidir_wer_ep1 - ref_5w1_wer_s42, 2)
    diff_s300_vs_5w1 = round(bidir_wer_s300 - ref_5w1_wer_s42, 2)
    diff_ep1_vs_rand = round(bidir_wer_ep1 - rand_wer_ep1, 2)

    promote = bool(
        (diff_ep1_vs_5w1 <= float(h2b["min_wer_gain_vs_5w1_pp"]))
        and (bc_erank >= float(h2b["min_bc_erank_clean"]))
        and no_blank_collapse
    )

    summary = {
        "prereg_sha256": prereg_sha,
        "pretrain_summary": pt_meta,
        "comparisons": {
            "random_init_s42": rand_res,
            "gate5w1_causal_80ms_let_vmf_loaded": {
                "source": p2b["baseline_5w1_loaded"]["source_file"],
                "s42_bc_erank_clean": ref_5w1_causal_s42["latentlab"]["batch_centered_erank_clean"],
                "mean_bc_erank_clean": ref_5w1_causal_mean["batch_centered_erank_clean"],
                "s42_step300_val_clean": ref_5w1_causal_s42["frozen_linear_ctc_probe"]["val_clean"],
                "mean_step300_val_clean_wer_pct": ref_5w1_wer_mean,
                "scratch_s42_step300_val_clean": ref_5w1_scratch_s42["frozen_linear_ctc_probe"]["val_clean"],
            },
            "bidir_320ms_masked_span_let_vmf_s42": {
                "latentlab": ll_pt,
                "frozen_linear_ctc_probe": pr_pt,
            },
        },
        "peak_vram_max_mib": pt_meta["peak_vram_reserved_mib"],
        "verdict_H6C_2b": {
            "verdict": "PROMOTE_TO_FULL_GATE_6D" if promote else "DROP",
            "passed": promote,
            "bidir_320ms_ep1_val_clean_wer_pct": bidir_wer_ep1,
            "bidir_320ms_step300_val_clean_wer_pct": bidir_wer_s300,
            "gate5w1_causal_80ms_s42_step300_wer_pct": ref_5w1_wer_s42,
            "random_init_ep1_val_clean_wer_pct": rand_wer_ep1,
            "random_init_step300_val_clean_wer_pct": rand_wer_s300,
            "diff_ep1_vs_5w1_pp": diff_ep1_vs_5w1,
            "diff_step300_vs_5w1_pp": diff_s300_vs_5w1,
            "diff_ep1_vs_random_init_pp": diff_ep1_vs_rand,
            "bc_erank_clean": bc_erank,
            "empty_hyp_pct_ep1": empty_pct_ep1,
            "blank_frame_pct_ep1": blank_frame_pct_ep1,
            "no_blank_collapse": no_blank_collapse,
        },
    }
    out_p = out_dir / "track6c2b_let_vmf_probe_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\n[6C.2b COMPLETE] Saved -> {out_p}", flush=True)
    print("H6C.2b Verdict:", json.dumps(summary["verdict_H6C_2b"], indent=2), flush=True)


if __name__ == "__main__":
    main()
