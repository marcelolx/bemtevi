"""Phase 6 — Gate 6B Track 6B.2: Audio-Conditioned Cross-Attention Deliberation Rescorer (`Delib-K8`)
vs Exact-Capacity Text-Only Control (`Delib-TextOnly`) on Production `bemtevi v2.0.1` (`stage3_rl.pt`).

Strict Zero-Leakage Protocol:
  1. Verifies SHA-256 of `phase6/gate6b_prereg.json` vs `phase6/gate6b_prereg.sha256` FIRST.
  2. Programmatically asserts ZERO audio-path or normalized-text overlap between `train_16a_40h.jsonl`
     (`18,299` clips) and `val.jsonl`, `fleurs_test.jsonl`, `cv_test.jsonl`.
  3. Stage A (Teacher-Forced CE on ALL `18,299` clips of `train_16a_40h.jsonl`, 6 epochs, `seed=42`):
       - Frozen `stage3_rl.pt` encoder (no grad) produces `H_enc` `(B, T_enc, 512)` on GPU with
         exact `bemtevi` training augmentation (`aug_prob=0.4`) so `Delib-Audio` generalizes cleanly
         across BOTH clean and noisy/speaker-sim audio (`val_clean/spk`, `fleurs_test_clean/spk`, `cv_test_clean/spk`).
       - Trains BOTH `6b_delib_audio` (`2.56M`, `1.82 MiB` W4A8) and `6b_delib_textonly` (`1.90M`, `1.49 MiB` W4A8)
         on the EXACT same batches with `HybridNorMuonPE`, `0.05` label smoothing, cosine decay, EMA `0.995`,
         saving atomic `epoch_resume.pt` per epoch.
  4. Stage B (Discriminative Listwise MWER Fine-Tuning on `2,500` stratified `train_16a_40h.jsonl` clips):
       - Deterministic proportional stratification by `source` (`seed=42`).
       - Encodes `H_enc` & `enc_proj` via frozen `stage3_rl.pt` on GPU, extracts `K=8` beams with exact
         `(ac, lm4g, ilm)` via `TorchCPUBeamDecoder` (multi-process CPU workers for speed!).
       - Fine-tunes both `6b_delib_audio` and `6b_delib_textonly` for 3 epochs with Listwise MWER (`tau=1.0`)
         + `0.25` CE anchor (`AdamW`, `lr=2e-4`), directly optimizing `K=8` beam ranking!
  5. Strict Validation Lock (`val_clean` 385 + `val_spk` 385 = `770` clips):
       - Extracts `K=8` beams + `H_enc`, scores all beams with BOTH models in BOTH FP32 and W4A8.
       - Grid-searches `(alpha_4g, alpha_delib, beta_ilm)` strictly on pooled `770` val clips for:
         `4gram_only`, `delib_textonly_only` (FP32/W4A8), `delib_audio_only` (FP32/W4A8),
         `4gram + delib_textonly` (FP32/W4A8), `4gram + delib_audio` (FP32/W4A8).
       - Writes locked weights to `phase6/results_6b/track6b2_val_lock.json` BEFORE opening blind test manifests!
  6. Single Locked Blind Evaluation (`2,418` clips: `fleurs_test_clean` 909, `fleurs_test_spk` 909,
     `cv_test_clean` 300, `cv_test_spk` 300):
       - Norm WER, FLEURS Spoken Keep-Parens WER, Norm CER, True-Case WER, Punct F1, `K=8` Oracle WER,
         CPU B=1 rescore latency (`ms/clip`, 4 threads), W4A8 size (`MiB`), and 10,000-resample paired
         cluster bootstraps (`seed=2026`, BOTH 4-split macro mean AND pooled `2,418`-clip).
       - Evaluates exact pre-registered verdict `H6B.2`.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import jiwer
import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bemtevi.lm import SubwordNgramLM
from bemtevi.runtime import SAMPLE_RATE, split_audio_at_pauses
from bemtevi.v2.error_autopsy import align_words
from bemtevi.v2.eval_blind_v2 import load_split_waveforms
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, paired_cluster_bootstrap_v2
from bemtevi.v2.model_v2 import FastConformerV2ASR, V2Config
from bemtevi.v2.phase5_5c_tta import encode_with_checkpoint
from bemtevi.v2.phase6_6a_normuon_pe import HybridNorMuonPE
from bemtevi.v2.phase6_6a_track2_sutalm import TorchCPUBeamDecoder, _combine_chunk_beams
from bemtevi.v2.phase6_6b_delib import (
    DelibConfig,
    DeliberationRescorer,
    benchmark_cpu_rescore_latency,
)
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
from bemtevi.v2.text_norm import normalize_ptbr_eval, normalize_ptbr_truecase
from bemtevi.v2.tokenizer import repo_root


def write_json_gz(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
    with gzip.open(path, "wb", compresslevel=9) as f:
        f.write(raw)


def load_json_gz(path: Path):
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def verify_zero_overlap(train_jsonl: Path, heldout_jsonls: list[Path]) -> dict:
    """Programmatically verify ZERO audio-path or normalized-text overlap with val or blind test."""
    def _load(p: Path):
        rows = [json.loads(line) for line in p.open("r", encoding="utf-8") if line.strip()]
        audios = {r["audio"] for r in rows}
        texts = {normalize_ptbr_eval(r["text"]) for r in rows if normalize_ptbr_eval(r["text"])}
        return audios, texts, len(rows)

    tr_a, tr_t, tr_n = _load(train_jsonl)
    report = {"train_clips": tr_n, "checks": {}}
    for hp in heldout_jsonls:
        ha, ht, hn = _load(hp)
        ov_a = len(tr_a & ha)
        ov_t = len(tr_t & ht)
        assert ov_a == 0 and ov_t == 0, f"Leakage detected vs {hp}: audio={ov_a}, text={ov_t}"
        report["checks"][hp.name] = {"clips": hn, "audio_overlap": ov_a, "text_overlap": ov_t}
    return report


def load_frozen_stage3_rl(ckpt_path: Path, device: torch.device) -> FastConformerV2ASR:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = V2Config(**ck["cfg"])
    model = FastConformerV2ASR(cfg).to(device).eval()
    model.load_state_dict(ck["state_dict"], strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _build_ce_tensors(
    raw_texts: list[str],
    sp: spm.SentencePieceProcessor,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Encode true-case reference strings into causal `(tok_in, tok_tgt)` tensors for teacher-forced CE."""
    seqs = [sp.encode(normalize_ptbr_truecase(t), out_type=int) for t in raw_texts]
    B = len(seqs)
    max_len = max(len(s) + 1 for s in seqs)
    tok_in = torch.full((B, max_len), pad_id, dtype=torch.long)
    tok_tgt = torch.full((B, max_len), -100, dtype=torch.long)
    n_tok = 0
    for i, s in enumerate(seqs):
        L = len(s)
        tok_in[i, 0] = bos_id
        if L > 0:
            t = torch.tensor(s, dtype=torch.long)
            tok_in[i, 1 : L + 1] = t
            tok_tgt[i, :L] = t
        tok_tgt[i, L] = eos_id
        n_tok += L + 1
    return tok_in.to(device, non_blocking=True), tok_tgt.to(device, non_blocking=True), n_tok


def _worker_decode_beam_shard(payload: dict) -> list[list[dict]]:
    """CPU worker decoding K=8 beams from precomputed FP32 `enc_proj` chunk arrays."""
    torch.set_num_threads(int(payload["worker_threads"]))
    ck = torch.load(payload["ckpt_path"], map_location="cpu", weights_only=False)
    cfg = V2Config(**ck["cfg"])
    full_m = FastConformerV2ASR(cfg).eval()
    full_m.load_state_dict(ck["state_dict"], strict=True)
    sp = spm.SentencePieceProcessor(model_file=payload["tok_path"])
    lm = SubwordNgramLM.load(Path(payload["lm_path"]))
    dec = TorchCPUBeamDecoder(full_m.pred_net, full_m.joint_net, sp, lm)
    del full_m, ck

    beam_size = int(payload["beam_size"])
    prop_lm = float(payload["proposal_lm_weight"])
    prop_ilm = float(payload["proposal_ilm_weight"])
    max_sym = int(payload["max_sym_per_frame"])
    fbt = float(payload["fast_blank_thresh"])
    pm = float(payload["prune_margin"])

    out: list[list[dict]] = []
    for chunk_eps in payload["clip_enc_projs"]:
        chunk_nbs = []
        for ep_np in chunk_eps:
            ep_t = torch.from_numpy(ep_np)
            nb = dec.decode_beam_nbest(
                ep_t,
                beam_size=beam_size,
                proposal_lm_weight=prop_lm,
                proposal_ilm_weight=prop_ilm,
                max_sym_per_frame=max_sym,
                fast_blank_thresh=fbt,
                prune_margin=pm,
            )
            chunk_nbs.append(nb)
        out.append(_combine_chunk_beams(chunk_nbs, beam_size=beam_size))
    return out


@torch.no_grad()
def encode_split_and_extract_k8(
    asr_model: FastConformerV2ASR,
    wavs: list[np.ndarray],
    ckpt_path: Path,
    tok_path: Path,
    lm_path: Path,
    beam_cfg: dict,
    device: torch.device,
    cache_beams_path: Path,
    cache_henc_path: Path,
    split_name: str,
    workers: int = 4,
) -> tuple[list[list[dict]], list[torch.Tensor], float]:
    """Encode all clips on GPU with frozen `stage3_rl.pt` (caching FP16 `H_enc` on disk) and extract K=8 beams."""
    if cache_beams_path.exists() and cache_henc_path.exists():
        b_obj = load_json_gz(cache_beams_path)
        h_list_f16 = torch.load(cache_henc_path, map_location="cpu", weights_only=False)
        print(f"  [CACHE HIT] {split_name}: {len(b_obj['nbests'])} clips", flush=True)
        return b_obj["nbests"], h_list_f16, float(b_obj.get("peak_vram_reserved_mib", 0.0))

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    min_c = float(beam_cfg["min_chunk_sec"])
    max_c = float(beam_cfg["max_chunk_sec"])

    h_encs_f16: list[torch.Tensor] = []
    clip_enc_projs: list[list[np.ndarray]] = []

    for idx, wav in enumerate(wavs):
        chunks = split_audio_at_pauses(wav, SAMPLE_RATE, min_chunk_sec=min_c, max_chunk_sec=max_c)
        c_h_parts: list[torch.Tensor] = []
        c_ep_parts: list[np.ndarray] = []
        for _, _, seg in chunks:
            if len(seg) < 400:
                seg = np.pad(seg, (0, 400 - len(seg)))
            wav_t = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0).to(device)
            wav_len_t = torch.tensor([len(seg)], dtype=torch.long, device=device)
            feats, mel_lens = asr_model.frontend(wav_t, wav_len_t, apply_specaug=False)
            enc, el, _ = encode_with_checkpoint(asr_model, feats, mel_lens, use_ckpt=False)
            T_b = int(el[0].item())
            h_seg = enc[0, :T_b].detach().cpu()  # (T_b, 512) FP32
            ep_seg = asr_model.joint_net.enc_proj(enc[0, :T_b]).detach().cpu().numpy()  # (T_b, 384) FP32
            c_h_parts.append(h_seg.to(torch.float16))
            c_ep_parts.append(ep_seg)
        h_encs_f16.append(torch.cat(c_h_parts, dim=0).contiguous())
        clip_enc_projs.append(c_ep_parts)

    t_enc = time.perf_counter() - t0
    peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if device.type == "cuda" else 0.0
    print(f"  [6B.2 {split_name}] GPU encoded {len(wavs)} clips in {t_enc:.1f}s (peakVRAM={peak_vram:.0f}MiB); running K=8 CPU beam search ({workers} workers)...", flush=True)

    t_b0 = time.perf_counter()
    k = min(workers, max(1, len(wavs)))
    shards = [clip_enc_projs[i::k] for i in range(k)]
    payloads = [
        {
            "ckpt_path": str(ckpt_path),
            "tok_path": str(tok_path),
            "lm_path": str(lm_path),
            "worker_threads": 1,
            "beam_size": int(beam_cfg["beam_size"]),
            "proposal_lm_weight": float(beam_cfg["proposal_lm_weight"]),
            "proposal_ilm_weight": float(beam_cfg["proposal_ilm_weight"]),
            "max_sym_per_frame": int(beam_cfg["max_sym_per_frame"]),
            "fast_blank_thresh": float(beam_cfg["fast_blank_thresh"]),
            "prune_margin": float(beam_cfg["prune_margin"]),
            "clip_enc_projs": sh,
        }
        for sh in shards
    ]
    with ProcessPoolExecutor(max_workers=k) as ex:
        parts = list(ex.map(_worker_decode_beam_shard, payloads))
    nbests: list[list[dict]] = [[] for _ in range(len(wavs))]
    for i, part in enumerate(parts):
        nbests[i::k] = part
    t_beam = time.perf_counter() - t_b0
    print(f"  [6B.2 {split_name}] CPU K=8 beam search finished in {t_beam:.1f}s", flush=True)

    cache_beams_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_gz(
        cache_beams_path,
        {
            "split": split_name,
            "n_clips": len(wavs),
            "gpu_enc_sec": round(t_enc, 2),
            "cpu_beam_sec": round(t_beam, 2),
            "peak_vram_reserved_mib": peak_vram,
            "nbests": nbests,
        },
    )
    torch.save(h_encs_f16, cache_henc_path)
    return nbests, h_encs_f16, peak_vram


def train_stage_a_ce(
    asr_model: FastConformerV2ASR,
    prereg_6b2: dict,
    root: Path,
    run_dir: Path,
    device: torch.device,
) -> tuple[DeliberationRescorer, DeliberationRescorer, dict]:
    """Stage A: 6-epoch teacher-forced CE on ALL 18,299 clips of train_16a_40h.jsonl for BOTH models."""
    done_audio = run_dir / "stage_a_audio_ema.pt"
    done_txt = run_dir / "stage_a_textonly_ema.pt"
    meta_path = run_dir / "stage_a_meta.json"

    m_cfg = prereg_6b2["model_config"]
    pa = prereg_6b2["production_assets"]
    tr = prereg_6b2["training"]
    sa = tr["stage_a_ce"]
    seed = int(tr["seed"])

    cfg_audio = DelibConfig(
        vocab_size=int(pa["vocab_size"]),
        enc_dim=int(pa["enc_dim"]),
        d_model=int(m_cfg["d_model"]),
        n_layers=int(m_cfg["n_layers"]),
        n_heads=int(m_cfg["n_heads"]),
        ffn_hidden=int(m_cfg["ffn_hidden"]),
        dropout=float(m_cfg["dropout"]),
        use_audio=True,
        bos_id=int(pa["bos_id"]),
        eos_id=int(pa["eos_id"]),
        pad_id=int(pa["pad_id"]),
        init_seed=seed,
    )
    cfg_txt = copy.deepcopy(cfg_audio)
    cfg_txt.use_audio = False

    seed_everything(seed)
    m_audio = DeliberationRescorer(cfg_audio).to(device)
    m_txt = DeliberationRescorer(cfg_txt).to(device)

    if done_audio.exists() and done_txt.exists() and meta_path.exists():
        m_audio.load_state_dict(torch.load(done_audio, map_location=device, weights_only=False)["state_dict"])
        m_txt.load_state_dict(torch.load(done_txt, map_location=device, weights_only=False)["state_dict"])
        print(f"[SKIP] Stage A already complete -> {meta_path}", flush=True)
        return m_audio, m_txt, json.loads(meta_path.read_text(encoding="utf-8"))

    sp = spm.SentencePieceProcessor(model_file=str(root / pa["tokenizer"]))
    train_ds = Gate41ADataset(
        root / tr["train_jsonl"],
        sp,
        root / "data",
        target_mode="truecase",
        aug_prob=float(sa["aug_prob"]),
        seed=seed,
    )
    sampler = DurationBucketBatchSampler(
        train_ds.lengths,
        max_batch_sec=float(sa["max_batch_sec"]),
        max_batch_size=int(sa["max_batch_size"]),
        shuffle=True,
        seed=seed,
    )

    epochs = int(sa["epochs"])
    grad_accum = int(sa["grad_accum"])
    steps_est = 0
    for ep in range(epochs):
        sampler.set_epoch(ep)
        steps_est += math.ceil(len(sampler) / grad_accum)
    total_steps = steps_est
    warmup_steps = max(1, int(total_steps * float(sa["warmup_frac"])))

    lr_m = float(sa["lr_muon"])
    lr_a = float(sa["lr_adamw"])
    wd = float(sa["weight_decay"])
    ls = float(sa["label_smoothing"])
    gclip = float(sa["grad_clip"])

    ma_m, ma_a = m_audio.split_optimizer_params()
    mt_m, mt_a = m_txt.split_optimizer_params()
    opt_audio = HybridNorMuonPE(ma_m, ma_a, lr_muon=lr_m, lr_adamw=lr_a, weight_decay=wd)
    opt_txt = HybridNorMuonPE(mt_m, mt_a, lr_muon=lr_m, lr_adamw=lr_a, weight_decay=wd)
    ema_audio = CPUEma(m_audio, decay=float(sa["ema_decay"]))
    ema_txt = CPUEma(m_txt, decay=float(sa["ema_decay"]))

    start_ep = 0
    global_step = 0
    elapsed_prev = 0.0
    prev_vram = 0.0
    history = []

    resume_p = run_dir / "stage_a_epoch_resume.pt"
    if resume_p.exists():
        ck = torch.load(resume_p, map_location="cpu", weights_only=False)
        m_audio.load_state_dict(ck["m_audio"])
        m_txt.load_state_dict(ck["m_txt"])
        opt_audio.load_state_dict(ck["opt_audio"])
        opt_txt.load_state_dict(ck["opt_txt"])
        ema_audio.shadow = {k: v.clone() for k, v in ck["ema_audio"].items()}
        ema_txt.shadow = {k: v.clone() for k, v in ck["ema_txt"].items()}
        start_ep = int(ck["next_epoch"])
        global_step = int(ck["global_step"])
        elapsed_prev = float(ck["elapsed_sec"])
        prev_vram = float(ck["peak_vram_reserved_mib"])
        history = list(ck["history"])
        print(f"  [RESUME Stage A] ep {start_ep+1}/{epochs} (step={global_step})", flush=True)

    print(
        f"\n=== 6B.2 STAGE A (CE): {len(train_ds):,} clips x {epochs} ep = {total_steps:,} steps ===\n"
        f"  Delib-Audio: {m_audio.count_params_and_bytes()} | Delib-TextOnly: {m_txt.count_params_and_bytes()}",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    bos_id, eos_id, pad_id = int(pa["bos_id"]), int(pa["eos_id"]), int(pa["pad_id"])

    for ep in range(start_ep, epochs):
        train_ds.set_epoch(ep)
        sampler.set_epoch(ep)
        loader = DataLoader(
            train_ds,
            batch_sampler=sampler,
            collate_fn=collate_hybrid,
            num_workers=2,
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
        )
        m_audio.train()
        m_txt.train()
        opt_audio.zero_grad(set_to_none=True)
        opt_txt.zero_grad(set_to_none=True)

        micro = 0
        tok_acc = 0
        la_acc = lt_acc = 0.0
        ep_la = ep_lt = 0.0
        ep_steps = 0
        batches_in_ep = len(sampler)
        t_ep = time.perf_counter()

        for b_idx, (wav, wav_lens, _, _, _, raw_texts) in enumerate(loader):
            wav = wav.to(device, non_blocking=True)
            wav_lens_d = wav_lens.to(device, non_blocking=True)
            tok_in, tok_tgt, n_tok = _build_ce_tensors(raw_texts, sp, bos_id, eos_id, pad_id, device)

            # Single frozen stage3_rl encoder forward shared for audio conditioning
            with torch.no_grad():
                feats, mel_lens = asr_model.frontend(wav, wav_lens_d, apply_specaug=False)
                h_enc, enc_lens, _ = encode_with_checkpoint(asr_model, feats, mel_lens, use_ckpt=False)

            logits_a = m_audio(tok_in, h_enc=h_enc, enc_lens=enc_lens)
            loss_a_sum = F.cross_entropy(
                logits_a.reshape(-1, logits_a.size(-1)),
                tok_tgt.reshape(-1),
                ignore_index=-100,
                label_smoothing=ls,
                reduction="sum",
            )
            loss_a_sum.backward()

            logits_t = m_txt(tok_in)
            loss_t_sum = F.cross_entropy(
                logits_t.reshape(-1, logits_t.size(-1)),
                tok_tgt.reshape(-1),
                ignore_index=-100,
                label_smoothing=ls,
                reduction="sum",
            )
            loss_t_sum.backward()

            la_acc += float(loss_a_sum.detach().item())
            lt_acc += float(loss_t_sum.detach().item())
            tok_acc += n_tok
            del wav, wav_lens_d, feats, mel_lens, h_enc, enc_lens, logits_a, logits_t, loss_a_sum, loss_t_sum

            step_start_b = (b_idx // grad_accum) * grad_accum
            micro_in_step = min(grad_accum, batches_in_ep - step_start_b)
            micro += 1
            if micro == micro_in_step:
                inv_tok = 1.0 / float(max(1, tok_acc))
                for p in m_audio.parameters():
                    if p.grad is not None:
                        p.grad.mul_(inv_tok)
                for p in m_txt.parameters():
                    if p.grad is not None:
                        p.grad.mul_(inv_tok)
                mult = cosine_lr_mult(global_step, total_steps, warmup_steps, min_mult=float(sa["min_lr_mult"]))
                for opt in (opt_audio, opt_txt):
                    opt.param_groups[0]["lr"] = lr_m * mult
                    opt.param_groups[1]["lr"] = lr_a * mult
                torch.nn.utils.clip_grad_norm_(m_audio.parameters(), gclip)
                torch.nn.utils.clip_grad_norm_(m_txt.parameters(), gclip)
                opt_audio.step()
                opt_txt.step()
                opt_audio.zero_grad(set_to_none=True)
                opt_txt.zero_grad(set_to_none=True)
                global_step += 1
                ema_audio.update(m_audio, global_step)
                ema_txt.update(m_txt, global_step)

                ep_la += la_acc * inv_tok
                ep_lt += lt_acc * inv_tok
                ep_steps += 1
                micro = 0
                tok_acc = 0
                la_acc = lt_acc = 0.0

        cur_el = round(elapsed_prev + (time.perf_counter() - t0), 1)
        cur_vram = round(
            max(prev_vram, torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0), 1
        )
        ep_row = {
            "epoch": ep + 1,
            "step": global_step,
            "elapsed_sec": cur_el,
            "epoch_sec": round(time.perf_counter() - t_ep, 1),
            "ce_audio": round(ep_la / max(1, ep_steps), 4),
            "ce_textonly": round(ep_lt / max(1, ep_steps), 4),
            "peak_vram_mib": cur_vram,
        }
        history.append(ep_row)
        print(
            f"  [Stage A ep {ep+1}/{epochs} | {ep_row['epoch_sec']:.1f}s] "
            f"CE_audio={ep_row['ce_audio']:.4f} | CE_textonly={ep_row['ce_textonly']:.4f} | vram={cur_vram:.0f}MiB",
            flush=True,
        )
        if ep + 1 < epochs:
            tmp = run_dir / "stage_a_epoch_resume.pt.tmp"
            torch.save(
                {
                    "next_epoch": ep + 1,
                    "global_step": global_step,
                    "elapsed_sec": cur_el,
                    "peak_vram_reserved_mib": cur_vram,
                    "history": history,
                    "m_audio": m_audio.state_dict(),
                    "m_txt": m_txt.state_dict(),
                    "opt_audio": opt_audio.state_dict(),
                    "opt_txt": opt_txt.state_dict(),
                    "ema_audio": ema_audio.shadow,
                    "ema_txt": ema_txt.shadow,
                },
                tmp,
            )
            tmp.replace(resume_p)

    # Swap EMA weights permanently into m_audio and m_txt for Stage B
    ema_audio.swap_into(m_audio)
    ema_txt.swap_into(m_txt)
    torch.save({"cfg": asdict(cfg_audio), "state_dict": m_audio.state_dict()}, done_audio)
    torch.save({"cfg": asdict(cfg_txt), "state_dict": m_txt.state_dict()}, done_txt)
    if resume_p.exists():
        resume_p.unlink()

    meta = {
        "total_steps": global_step,
        "elapsed_sec": round(elapsed_prev + (time.perf_counter() - t0), 1),
        "peak_vram_reserved_mib": round(
            max(prev_vram, torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0), 1
        ),
        "history": history,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return m_audio, m_txt, meta


def select_stratified_stage_b_indices(train_jsonl: Path, n_select: int, seed: int) -> list[dict]:
    """Deterministic proportional stratification across `source` domains in `train_16a_40h.jsonl`."""
    rows = [json.loads(line) for line in train_jsonl.open("r", encoding="utf-8") if line.strip()]
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_src[str(r.get("source", "unknown"))].append(r)

    rng = random.Random(seed)
    total = len(rows)
    selected: list[dict] = []
    sources = sorted(by_src.keys())
    allocs: dict[str, int] = {}
    for s in sources:
        allocs[s] = int(round(n_select * len(by_src[s]) / total))
    # Fix rounding delta on largest source
    diff = n_select - sum(allocs.values())
    largest = max(sources, key=lambda s: len(by_src[s]))
    allocs[largest] += diff

    for s in sources:
        pool = list(by_src[s])
        rng.shuffle(pool)
        selected.extend(pool[: allocs[s]])
    rng.shuffle(selected)
    assert len(selected) == n_select
    return selected


def _word_edits_norm(ref: str, hyp: str) -> int:
    rw = normalize_ptbr_eval(ref).split()
    hw = normalize_ptbr_eval(hyp).split()
    return sum(1 for op, _, _ in align_words(rw, hw) if op != "eq")


def train_stage_b_mwer(
    m_audio: DeliberationRescorer,
    m_txt: DeliberationRescorer,
    asr_model: FastConformerV2ASR,
    prereg_6b2: dict,
    root: Path,
    run_dir: Path,
    device: torch.device,
) -> tuple[DeliberationRescorer, DeliberationRescorer, dict]:
    """Stage B: Discriminative Listwise MWER (tau=1.0) + 0.25 CE anchor on 2,500 stratified train clips."""
    done_audio = run_dir / "stage_b_audio_final.pt"
    done_txt = run_dir / "stage_b_textonly_final.pt"
    meta_path = run_dir / "stage_b_meta.json"

    if done_audio.exists() and done_txt.exists() and meta_path.exists():
        m_audio.load_state_dict(torch.load(done_audio, map_location=device, weights_only=False)["state_dict"])
        m_txt.load_state_dict(torch.load(done_txt, map_location=device, weights_only=False)["state_dict"])
        print(f"[SKIP] Stage B already complete -> {meta_path}", flush=True)
        return m_audio, m_txt, json.loads(meta_path.read_text(encoding="utf-8"))

    pa = prereg_6b2["production_assets"]
    tr = prereg_6b2["training"]
    sb = tr["stage_b_mwer"]
    bcfg = prereg_6b2["beam_config"]
    sp = spm.SentencePieceProcessor(model_file=str(root / pa["tokenizer"]))
    data_dir = root / "data"

    sel_rows = select_stratified_stage_b_indices(
        root / tr["train_jsonl"],
        n_select=int(sb["n_stratified_clips"]),
        seed=int(sb["stratify_seed"]),
    )
    refs = [r["text"] for r in sel_rows]
    cache_beams = run_dir / "stage_b_2500_beams.json.gz"
    cache_henc = run_dir / "stage_b_2500_henc_fp16.pt"
    if not (cache_beams.exists() and cache_henc.exists()):
        wavs = [read_wav_fast(str(data_dir / r["audio"])) for r in sel_rows]
    else:
        wavs = []

    nbests, h_encs_f16, enc_vram = encode_split_and_extract_k8(
        asr_model=asr_model,
        wavs=wavs,
        ckpt_path=root / pa["fp32_stage3_rl_ckpt"],
        tok_path=root / pa["tokenizer"],
        lm_path=root / pa["lm_4gram"],
        beam_cfg=bcfg,
        device=device,
        cache_beams_path=cache_beams,
        cache_henc_path=cache_henc,
        split_name="train_stage_b_2500",
        workers=4,
    )

    # Precompute beam token IDs, reference token IDs, anchor scores, and normalized word edits
    prop_lm = float(sb["mwer_proposal_lm_weight"])
    prop_ilm = float(sb["mwer_proposal_ilm_weight"])
    samples = []
    n_with_spread = 0
    for idx, (ref, nb) in enumerate(zip(refs, nbests)):
        if not nb:
            continue
        beam_toks = [sp.encode(normalize_ptbr_truecase(h["text"]), out_type=int) for h in nb]
        ref_toks = sp.encode(normalize_ptbr_truecase(ref), out_type=int)
        base_scores = [float(h["ac"]) + prop_lm * float(h["lm4g"]) - prop_ilm * float(h["ilm"]) for h in nb]
        edits = [float(_word_edits_norm(ref, h["text"])) for h in nb]
        if max(edits) > min(edits):
            n_with_spread += 1
        samples.append(
            {
                "idx": idx,
                "beam_toks": beam_toks,
                "ref_toks": ref_toks,
                "base_scores": base_scores,
                "edits": edits,
            }
        )

    print(
        f"\n=== 6B.2 STAGE B (Listwise MWER + 0.25 CE): {len(samples)} clips ({n_with_spread} with beam WER spread) ===",
        flush=True,
    )

    epochs = int(sb["epochs"])
    bs_clips = int(sb["batch_size_clips"])
    grad_accum = int(sb["grad_accum"])
    lr = float(sb["lr"])
    wd = float(sb["weight_decay"])
    tau = float(sb["mwer_tau"])
    alpha_scale = float(sb["mwer_alpha_delib_scale"])
    ce_w = float(sb["ce_anchor_weight"])
    gclip = float(sb["grad_clip"])
    bos_id, eos_id, pad_id = int(pa["bos_id"]), int(pa["eos_id"]), int(pa["pad_id"])

    opt_a = torch.optim.AdamW(m_audio.parameters(), lr=lr, weight_decay=wd)
    opt_t = torch.optim.AdamW(m_txt.parameters(), lr=lr, weight_decay=wd)

    steps_per_ep = math.ceil(len(samples) / (bs_clips * grad_accum))
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, int(total_steps * float(sb["warmup_frac"])))

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    global_step = 0
    history = []
    rng = random.Random(int(tr["seed"]) + 100)

    def _mwer_ce_loss_single(model: DeliberationRescorer, samp: dict, he_gpu: torch.Tensor | None) -> tuple[torch.Tensor, float, float]:
        # 1. Listwise MWER over K beams
        delib_sc = model.score_beam_token_lists(samp["beam_toks"], h_enc_single=he_gpu)  # (K,)
        base_t = torch.tensor(samp["base_scores"], dtype=torch.float32, device=device)
        edits_t = torch.tensor(samp["edits"], dtype=torch.float32, device=device)
        comb = (base_t + alpha_scale * delib_sc) / tau
        probs = F.softmax(comb, dim=0)
        centered_e = edits_t - edits_t.mean()
        l_mwer = (probs * centered_e).sum()

        # 2. CE anchor on reference text
        rt = samp["ref_toks"]
        ti = torch.tensor([[bos_id] + rt], dtype=torch.long, device=device)
        tt = torch.tensor([rt + [eos_id]], dtype=torch.long, device=device)
        he_in = he_gpu.unsqueeze(0) if (model.use_audio and he_gpu is not None) else None
        logits = model(ti, h_enc=he_in)
        l_ce = F.cross_entropy(logits.view(-1, logits.size(-1)), tt.view(-1), reduction="mean")
        return l_mwer + ce_w * l_ce, float(l_mwer.detach().item()), float(l_ce.detach().item())

    for ep in range(epochs):
        order = list(range(len(samples)))
        rng.shuffle(order)
        m_audio.train()
        m_txt.train()
        opt_a.zero_grad(set_to_none=True)
        opt_t.zero_grad(set_to_none=True)

        ep_ma = ep_mt = ep_ca = ep_ct = 0.0
        n_done = 0
        t_ep = time.perf_counter()

        step_clips = bs_clips * grad_accum
        for start in range(0, len(order), step_clips):
            chunk_idxs = order[start : start + step_clips]
            denom = float(len(chunk_idxs))
            for s_i in chunk_idxs:
                samp = samples[s_i]
                he_gpu = h_encs_f16[samp["idx"]].to(device=device, dtype=torch.float32)

                la, ma_v, ca_v = _mwer_ce_loss_single(m_audio, samp, he_gpu)
                (la / denom).backward()

                lt, mt_v, ct_v = _mwer_ce_loss_single(m_txt, samp, None)
                (lt / denom).backward()

                ep_ma += ma_v
                ep_mt += mt_v
                ep_ca += ca_v
                ep_ct += ct_v
                n_done += 1

            mult = cosine_lr_mult(global_step, total_steps, warmup_steps, min_mult=float(sb["min_lr_mult"]))
            opt_a.param_groups[0]["lr"] = lr * mult
            opt_t.param_groups[0]["lr"] = lr * mult
            torch.nn.utils.clip_grad_norm_(m_audio.parameters(), gclip)
            torch.nn.utils.clip_grad_norm_(m_txt.parameters(), gclip)
            opt_a.step()
            opt_t.step()
            opt_a.zero_grad(set_to_none=True)
            opt_t.zero_grad(set_to_none=True)
            global_step += 1

        row = {
            "epoch": ep + 1,
            "step": global_step,
            "epoch_sec": round(time.perf_counter() - t_ep, 1),
            "mwer_audio": round(ep_ma / max(1, n_done), 4),
            "ce_audio": round(ep_ca / max(1, n_done), 4),
            "mwer_textonly": round(ep_mt / max(1, n_done), 4),
            "ce_textonly": round(ep_ct / max(1, n_done), 4),
        }
        history.append(row)
        print(
            f"  [Stage B ep {ep+1}/{epochs} | {row['epoch_sec']:.1f}s] "
            f"Audio(mwer={row['mwer_audio']:+.4f}, ce={row['ce_audio']:.4f}) | "
            f"TextOnly(mwer={row['mwer_textonly']:+.4f}, ce={row['ce_textonly']:.4f})",
            flush=True,
        )

    peak_vram = round(
        max(enc_vram, torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0), 1
    )
    torch.save({"cfg": asdict(m_audio.cfg), "state_dict": m_audio.state_dict()}, done_audio)
    torch.save({"cfg": asdict(m_txt.cfg), "state_dict": m_txt.state_dict()}, done_txt)
    meta = {
        "n_clips": len(samples),
        "n_with_beam_wer_spread": n_with_spread,
        "total_steps": global_step,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "peak_vram_reserved_mib": peak_vram,
        "history": history,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return m_audio, m_txt, meta


@torch.no_grad()
def score_split_with_delib(
    model: DeliberationRescorer,
    nbests: list[list[dict]],
    h_encs_f16: list[torch.Tensor] | None,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    w4a8: bool,
) -> list[list[float]]:
    """Compute exact Delib log-prob (incl. EOS) for every beam of every clip in FP32 or W4A8."""
    model.eval()
    model.set_qat(w4a8, default_bits=4)
    scores_all: list[list[float]] = []
    for idx, nb in enumerate(nbests):
        if not nb:
            scores_all.append([])
            continue
        tok_lists = [sp.encode(normalize_ptbr_truecase(h["text"]), out_type=int) for h in nb]
        he = (
            h_encs_f16[idx].to(device=device, dtype=torch.float32)
            if (model.use_audio and h_encs_f16 is not None)
            else None
        )
        sc = model.score_beam_token_lists(tok_lists, h_enc_single=he).cpu().tolist()
        scores_all.append([round(float(x), 4) for x in sc])
    model.set_qat(False)
    return scores_all


def select_best_hyps(
    nbests: list[list[dict]],
    delib_scores: list[list[float]] | None,
    alpha_4g: float,
    alpha_delib: float,
    beta_ilm: float,
) -> list[str]:
    hyps: list[str] = []
    for i, nb in enumerate(nbests):
        if not nb:
            hyps.append("")
            continue
        dsc = delib_scores[i] if delib_scores is not None else [0.0] * len(nb)
        best_j = max(
            range(len(nb)),
            key=lambda j: float(nb[j]["ac"])
            + alpha_4g * float(nb[j]["lm4g"])
            + alpha_delib * float(dsc[j])
            - beta_ilm * float(nb[j]["ilm"]),
        )
        hyps.append(str(nb[best_j]["text"]))
    return hyps


def compute_keep_parens_wer_stats(refs: list[str], hyps: list[str]) -> tuple[float, list[tuple[int, int]]]:
    """Compute exact FLEURS Spoken Keep-Parens WER (matching `nbest_oracle.py`)."""
    tot_e = 0
    tot_w = 0
    per_utt: list[tuple[int, int]] = []
    for r, h in zip(refs, hyps):
        rn = normalize_ptbr_eval(r.replace("(", " ").replace(")", " "))
        hn = normalize_ptbr_eval(h.replace("(", " ").replace(")", " "))
        if rn:
            mw = jiwer.process_words(rn, hn)
            e = int(mw.substitutions + mw.deletions + mw.insertions)
            w = int(mw.hits + mw.substitutions + mw.deletions)
        else:
            e, w = len(hn.split()), 0
        tot_e += e
        tot_w += w
        per_utt.append((e, w))
    return round(100.0 * tot_e / max(1, tot_w), 2), per_utt


def compute_oracle_wer_both(refs: list[str], nbests: list[list[dict]]) -> tuple[float, float]:
    tot_e = tot_w = 0
    tot_ek = tot_wk = 0
    for ref, nb in zip(refs, nbests):
        cands = [x["text"] for x in nb] if nb else [""]
        rw = normalize_ptbr_eval(ref).split()
        tot_w += len(rw)
        tot_e += min(sum(1 for op, _, _ in align_words(rw, normalize_ptbr_eval(c).split()) if op != "eq") for c in cands)

        rwk = normalize_ptbr_eval(ref.replace("(", " ").replace(")", " ")).split()
        tot_wk += len(rwk)
        tot_ek += min(
            sum(1 for op, _, _ in align_words(rwk, normalize_ptbr_eval(c.replace("(", " ").replace(")", " ")).split()) if op != "eq")
            for c in cands
        )
    return round(100.0 * tot_e / max(1, tot_w), 2), round(100.0 * tot_ek / max(1, tot_wk), 2)


def paired_cluster_bootstrap_4split_macro(
    utts_a_by_split: dict[str, list[dict]],
    utts_b_by_split: dict[str, list[dict]],
    split_order: tuple[str, ...],
    metric: str = "wer",
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict:
    """Exact stratified 10,000-resample paired cluster bootstrap for 4-split macro mean (B - A)."""
    key_map = {
        "wer": ("w_edits", "words", 100.0),
        "cer": ("c_edits", "chars", 100.0),
        "tc_wer": ("tc_w_edits", "tc_words", 100.0),
    }
    num_k, den_k, scale = key_map[metric]
    rng = np.random.default_rng(seed)

    split_val_a = []
    split_val_b = []
    boot_diffs_sum = np.zeros(n_boot, dtype=np.float64)
    total_clusters = 0

    for sp_name in split_order:
        ua = utts_a_by_split[sp_name]
        ub = utts_b_by_split[sp_name]
        assert len(ua) == len(ub)
        clusters: dict[str, list[int]] = {}
        for i, u in enumerate(ua):
            assert u["ref_norm"] == ub[i]["ref_norm"]
            clusters.setdefault(u["ref_norm"], []).append(i)
        c_na = np.array([sum(ua[i][num_k] for i in idxs) for idxs in clusters.values()], dtype=np.float64)
        c_nb = np.array([sum(ub[i][num_k] for i in idxs) for idxs in clusters.values()], dtype=np.float64)
        c_d = np.array([sum(ua[i][den_k] for i in idxs) for idxs in clusters.values()], dtype=np.float64)
        n_c = len(c_d)
        total_clusters += n_c

        split_val_a.append(scale * c_na.sum() / max(1.0, c_d.sum()))
        split_val_b.append(scale * c_nb.sum() / max(1.0, c_d.sum()))

        idx = rng.integers(0, n_c, size=(n_boot, n_c))
        sum_d = np.maximum(1.0, c_d[idx].sum(axis=1))
        boot_diffs_sum += scale * (c_nb[idx].sum(axis=1) - c_na[idx].sum(axis=1)) / sum_d

    n_sp = float(len(split_order))
    val_a = float(np.mean(split_val_a))
    val_b = float(np.mean(split_val_b))
    obs_diff = val_b - val_a
    macro_diffs = boot_diffs_sum / n_sp

    ci_lo, ci_hi = np.percentile(macro_diffs, [2.5, 97.5])
    p_pos = float(np.mean(macro_diffs >= 0.0))
    p_neg = float(np.mean(macro_diffs <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "metric": f"4split_macro_{metric}",
        "n_splits": len(split_order),
        "total_clusters": total_clusters,
        "val_a": round(val_a, 3),
        "val_b": round(val_b, 3),
        "diff_b_minus_a": round(obs_diff, 3),
        "ci95_lo": round(float(ci_lo), 3),
        "ci95_hi": round(float(ci_hi), 3),
        "p_value_two_sided": round(float(p_two), 4),
        "significant_at_0.05": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }


def _grid_search_val_point(
    refs: list[str],
    nbests: list[list[dict]],
    delib_scores: list[list[float]] | None,
    alpha_4g_grid: list[float],
    alpha_delib_grid: list[float],
    beta_ilm_grid: list[float],
) -> tuple[dict, list[dict]]:
    """Fast vectorized-like grid search strictly on pooled val_clean + val_spk (770 clips)."""
    # Precompute per-clip per-beam exact normalized word edits & true-case word edits ONCE!
    clip_we: list[list[int]] = []
    clip_tc_we: list[list[int]] = []
    tot_w = 0
    tot_tc_w = 0
    for r, nb in zip(refs, nbests):
        rn = normalize_ptbr_eval(r)
        rtc = normalize_ptbr_truecase(r)
        rw = rn.split()
        rtcw = rtc.split()
        tot_w += len(rw)
        tot_tc_w += len(rtcw)
        if not nb:
            clip_we.append([len(rw)])
            clip_tc_we.append([len(rtcw)])
            continue
        we_row = []
        tc_row = []
        for h in nb:
            hn = normalize_ptbr_eval(h["text"])
            htc = normalize_ptbr_truecase(h["text"])
            mw = jiwer.process_words(rn, hn) if rn else None
            mtc = jiwer.process_words(rtc, htc) if rtc else None
            we_row.append(int(mw.substitutions + mw.deletions + mw.insertions) if mw else len(hn.split()))
            tc_row.append(int(mtc.substitutions + mtc.deletions + mtc.insertions) if mtc else len(htc.split()))
        clip_we.append(we_row)
        clip_tc_we.append(tc_row)

    rows = []
    for a4 in alpha_4g_grid:
        for ad in alpha_delib_grid:
            for bi in beta_ilm_grid:
                if bi > a4 + ad + 1e-9:
                    continue
                e_sum = 0
                tce_sum = 0
                for i, nb in enumerate(nbests):
                    if not nb:
                        e_sum += clip_we[i][0]
                        tce_sum += clip_tc_we[i][0]
                        continue
                    dsc = delib_scores[i] if delib_scores is not None else None
                    best_j = 0
                    best_s = -1e30
                    for j, h in enumerate(nb):
                        sc = float(h["ac"]) + a4 * float(h["lm4g"]) - bi * float(h["ilm"])
                        if dsc is not None:
                            sc += ad * float(dsc[j])
                        if sc > best_s:
                            best_s = sc
                            best_j = j
                    e_sum += clip_we[i][best_j]
                    tce_sum += clip_tc_we[i][best_j]
                wer = round(100.0 * e_sum / max(1, tot_w), 3)
                tc_wer = round(100.0 * tce_sum / max(1, tot_tc_w), 3)
                rows.append(
                    {
                        "alpha_4g": float(a4),
                        "alpha_delib": float(ad),
                        "beta_ilm": float(bi),
                        "val_pooled_norm_wer_pct": wer,
                        "val_pooled_tc_wer_pct": tc_wer,
                    }
                )

    # Pre-registered tie-break rule
    best = min(
        rows,
        key=lambda r: (
            r["val_pooled_norm_wer_pct"],
            r["val_pooled_tc_wer_pct"],
            round(r["alpha_delib"] + r["alpha_4g"], 6),
            r["beta_ilm"],
        ),
    )
    return best, rows


def main() -> None:
    root = repo_root()
    ap = argparse.ArgumentParser(description="Gate 6B Track 6B.2: Audio-Conditioned Delib-K8 vs Text-Only Control")
    ap.add_argument("--skip-blind", action="store_true")
    args = ap.parse_args()

    prereg, prereg_sha = verify_prereg_sha256(
        root / "phase6" / "gate6b_prereg.json",
        root / "phase6" / "gate6b_prereg.sha256",
    )
    print(f"[6B.2 PREREG LOCKED] SHA-256 = {prereg_sha}", flush=True)
    p2 = prereg["track_6b2"]
    pa = p2["production_assets"]
    bcfg = p2["beam_config"]

    # 0. Programmatic zero-overlap check BEFORE any training
    overlap_rep = verify_zero_overlap(
        root / p2["training"]["train_jsonl"],
        [root / p for p in p2["training"]["zero_overlap_verified_against"]],
    )
    print(f"[6B.2 ZERO-LEAKAGE VERIFIED] {json.dumps(overlap_rep)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(prereg["hardware"]["cuda_memory_fraction"]), device=0)
        print(f"[CUDA] {torch.cuda.get_device_name(0)} | mem_frac={prereg['hardware']['cuda_memory_fraction']}", flush=True)

    out_dir = root / "phase6" / "results_6b"
    utts_out = out_dir / "utts"
    run_dir = root / "phase6" / "runs" / "gate6b" / "track6b2_delib"
    out_dir.mkdir(parents=True, exist_ok=True)
    utts_out.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    sp = spm.SentencePieceProcessor(model_file=str(root / pa["tokenizer"]))
    asr_model = load_frozen_stage3_rl(root / pa["fp32_stage3_rl_ckpt"], device=device)

    # 1. Stage A (6-epoch CE on all 18,299 clips of train_16a_40h)
    m_audio, m_txt, stage_a_meta = train_stage_a_ce(asr_model, p2, root, run_dir, device)

    # 2. Stage B (3-epoch Listwise MWER + 0.25 CE on 2,500 stratified clips)
    m_audio, m_txt, stage_b_meta = train_stage_b_mwer(m_audio, m_txt, asr_model, p2, root, run_dir, device)

    # 3. Strict Validation Lock on val_clean (385) + val_spk (385) = 770 clips (ZERO BLIND ACCESS!)
    print("\n=== 6B.2 STEP 3: STRICT VALIDATION LOCK ON val_clean + val_spk (770 clips) ===", flush=True)
    val_refs_all: list[str] = []
    val_nb_all: list[list[dict]] = []
    val_he_all: list[torch.Tensor] = []
    val_clean_nb: list[list[dict]] = []
    val_clean_he: list[torch.Tensor] = []
    val_vram_max = 0.0

    for sp_cfg in p2["val_lock"]["splits"]:
        sname = sp_cfg["name"]
        wavs, refs, _ = load_split_waveforms(
            root / sp_cfg["jsonl"], root / "data", speaker_seed=sp_cfg["speaker_eval_seed"]
        )
        nb, he, pv = encode_split_and_extract_k8(
            asr_model=asr_model,
            wavs=wavs,
            ckpt_path=root / pa["fp32_stage3_rl_ckpt"],
            tok_path=root / pa["tokenizer"],
            lm_path=root / pa["lm_4gram"],
            beam_cfg=bcfg,
            device=device,
            cache_beams_path=run_dir / f"{sname}_beams.json.gz",
            cache_henc_path=run_dir / f"{sname}_henc_fp16.pt",
            split_name=sname,
            workers=4,
        )
        val_vram_max = max(val_vram_max, pv)
        val_refs_all.extend(refs)
        val_nb_all.extend(nb)
        val_he_all.extend(he)
        if sname == "val_clean":
            val_clean_nb = nb
            val_clean_he = he

    # Score val_clean + val_spk with all 4 model/precision combos
    val_sc = {
        "textonly_fp32": score_split_with_delib(m_txt, val_nb_all, None, sp, device, w4a8=False),
        "textonly_w4a8": score_split_with_delib(m_txt, val_nb_all, None, sp, device, w4a8=True),
        "audio_fp32": score_split_with_delib(m_audio, val_nb_all, val_he_all, sp, device, w4a8=False),
        "audio_w4a8": score_split_with_delib(m_audio, val_nb_all, val_he_all, sp, device, w4a8=True),
    }

    grids = p2["val_lock"]["grids"]
    locked: dict[str, dict] = {}
    locked["4gram_only"], _ = _grid_search_val_point(
        val_refs_all, val_nb_all, None,
        grids["4gram_only"]["alpha_4g"], [0.0], grids["4gram_only"]["beta_ilm"]
    )
    for k_name, sc_key in [
        ("delib_textonly_only_fp32", "textonly_fp32"),
        ("delib_textonly_only_w4a8", "textonly_w4a8"),
        ("delib_audio_only_fp32", "audio_fp32"),
        ("delib_audio_only_w4a8", "audio_w4a8"),
    ]:
        locked[k_name], _ = _grid_search_val_point(
            val_refs_all, val_nb_all, val_sc[sc_key],
            [0.0], grids["delib_only"]["alpha_delib"], grids["delib_only"]["beta_ilm"]
        )
    for k_name, sc_key in [
        ("4gram_plus_delib_textonly_fp32", "textonly_fp32"),
        ("4gram_plus_delib_textonly_w4a8", "textonly_w4a8"),
        ("4gram_plus_delib_audio_fp32", "audio_fp32"),
        ("4gram_plus_delib_audio_w4a8", "audio_w4a8"),
    ]:
        locked[k_name], _ = _grid_search_val_point(
            val_refs_all, val_nb_all, val_sc[sc_key],
            grids["4gram_plus_delib"]["alpha_4g"],
            grids["4gram_plus_delib"]["alpha_delib"],
            grids["4gram_plus_delib"]["beta_ilm"],
        )

    val_oracle_std, val_oracle_kp = compute_oracle_wer_both(val_refs_all, val_nb_all)

    # Benchmark CPU B=1 rescore latency on val_clean (50 clips, 4 threads)
    lat_cfg = p2["cpu_rescore_latency_bench"]
    n_lat = int(lat_cfg["n_clips"])
    val_clean_tok_lists = [
        [sp.encode(normalize_ptbr_truecase(h["text"]), out_type=int) for h in nb]
        for nb in val_clean_nb[:n_lat]
    ]
    val_clean_he_fp32 = [h.float() for h in val_clean_he[:n_lat]]

    m_audio_cpu = copy.deepcopy(m_audio).to("cpu").eval()
    m_audio_cpu.set_qat(False)
    m_txt_cpu = copy.deepcopy(m_txt).to("cpu").eval()
    m_txt_cpu.set_qat(False)

    cpu_lat_audio = benchmark_cpu_rescore_latency(
        m_audio_cpu,
        val_clean_tok_lists,
        val_clean_he_fp32,
        n_clips=n_lat,
        warmup_clips=int(lat_cfg["warmup_clips"]),
        num_threads=int(lat_cfg["num_threads"]),
    )
    cpu_lat_txt = benchmark_cpu_rescore_latency(
        m_txt_cpu,
        val_clean_tok_lists,
        None,
        n_clips=n_lat,
        warmup_clips=int(lat_cfg["warmup_clips"]),
        num_threads=int(lat_cfg["num_threads"]),
    )
    del m_audio_cpu, m_txt_cpu

    val_lock_obj = {
        "prereg_sha256": prereg_sha,
        "zero_overlap_verification": overlap_rep,
        "n_val_clips": len(val_refs_all),
        "val_k8_oracle_norm_wer_pct": val_oracle_std,
        "val_k8_oracle_keep_parens_wer_pct": val_oracle_kp,
        "selection_rule": p2["val_lock"]["selection_rule"],
        "locked_operating_points": locked,
        "model_footprints": {
            "6b_delib_audio": m_audio.count_params_and_bytes(),
            "6b_delib_textonly": m_txt.count_params_and_bytes(),
        },
        "cpu_rescore_latency_val_clean": {
            "6b_delib_audio": cpu_lat_audio,
            "6b_delib_textonly": cpu_lat_txt,
        },
        "stage_a_training": stage_a_meta,
        "stage_b_training": stage_b_meta,
    }
    val_lock_path = out_dir / "track6b2_val_lock.json"
    val_lock_path.write_text(json.dumps(val_lock_obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\n[6B.2 VAL LOCKED -> {val_lock_path}]", flush=True)
    for k_name, row in locked.items():
        print(
            f"  {k_name:32s}: a4g={row['alpha_4g']:.2f} ad={row['alpha_delib']:.2f} bi={row['beta_ilm']:.2f} "
            f"-> val_pooled WER={row['val_pooled_norm_wer_pct']:.3f}% (TC={row['val_pooled_tc_wer_pct']:.3f}%)",
            flush=True,
        )
    print(
        f"  CPU B=1 rescore (4T): Audio={cpu_lat_audio['mean_ms_per_clip']:.2f} ms/clip "
        f"(med={cpu_lat_audio['median_ms_per_clip']:.2f} ms) | TextOnly={cpu_lat_txt['mean_ms_per_clip']:.2f} ms/clip",
        flush=True,
    )

    if args.skip_blind:
        return

    # 4. SINGLE LOCKED BLIND EVALUATION ON 2,418 CLIPS (4 SPLITS)
    print("\n=== 6B.2 STEP 4: SINGLE LOCKED BLIND EVALUATION (2,418 CLIPS) ===", flush=True)
    systems = [
        ("4gram_only", None),
        ("delib_textonly_only_fp32", "textonly_fp32"),
        ("delib_textonly_only_w4a8", "textonly_w4a8"),
        ("delib_audio_only_fp32", "audio_fp32"),
        ("delib_audio_only_w4a8", "audio_w4a8"),
        ("4gram_plus_delib_textonly_fp32", "textonly_fp32"),
        ("4gram_plus_delib_textonly_w4a8", "textonly_w4a8"),
        ("4gram_plus_delib_audio_fp32", "audio_fp32"),
        ("4gram_plus_delib_audio_w4a8", "audio_w4a8"),
    ]
    split_order = tuple(x["name"] for x in p2["blind_splits"])
    blind_splits_out: dict = {}
    utts_by_sys_split: dict[str, dict[str, list[dict]]] = {s_name: {} for s_name, _ in systems}
    pooled_refs: list[str] = []
    pooled_nb: list[list[dict]] = []
    blind_vram_max = val_vram_max

    for sp_cfg in p2["blind_splits"]:
        sname = sp_cfg["name"]
        wavs, refs, tot_sec = load_split_waveforms(
            root / sp_cfg["jsonl"], root / "data", speaker_seed=sp_cfg["speaker_eval_seed"]
        )
        nb, he, pv = encode_split_and_extract_k8(
            asr_model=asr_model,
            wavs=wavs,
            ckpt_path=root / pa["fp32_stage3_rl_ckpt"],
            tok_path=root / pa["tokenizer"],
            lm_path=root / pa["lm_4gram"],
            beam_cfg=bcfg,
            device=device,
            cache_beams_path=run_dir / f"{sname}_beams.json.gz",
            cache_henc_path=run_dir / f"{sname}_henc_fp16.pt",
            split_name=sname,
            workers=4,
        )
        blind_vram_max = max(blind_vram_max, pv)
        pooled_refs.extend(refs)
        pooled_nb.extend(nb)

        sc_map = {
            "textonly_fp32": score_split_with_delib(m_txt, nb, None, sp, device, w4a8=False),
            "textonly_w4a8": score_split_with_delib(m_txt, nb, None, sp, device, w4a8=True),
            "audio_fp32": score_split_with_delib(m_audio, nb, he, sp, device, w4a8=False),
            "audio_w4a8": score_split_with_delib(m_audio, nb, he, sp, device, w4a8=True),
        }

        or_std, or_kp = compute_oracle_wer_both(refs, nb)
        sp_res = {
            "n_clips": len(refs),
            "audio_sec": round(tot_sec, 2),
            "k8_oracle_norm_wer_pct": or_std,
            "k8_oracle_keep_parens_wer_pct": or_kp,
            "systems": {},
        }
        sp_utts_bundle: dict[str, list[dict]] = {}

        for sys_name, sc_key in systems:
            lp = locked[sys_name]
            hyps = select_best_hyps(
                nb,
                sc_map[sc_key] if sc_key is not None else None,
                alpha_4g=float(lp["alpha_4g"]),
                alpha_delib=float(lp["alpha_delib"]),
                beta_ilm=float(lp["beta_ilm"]),
            )
            s_stat, u_list = compute_v2_utterance_stats(refs, hyps)
            kp_wer, kp_per_utt = compute_keep_parens_wer_stats(refs, hyps)
            s_stat["keep_parens_wer_pct"] = kp_wer
            for u, (kpe, kpw) in zip(u_list, kp_per_utt):
                u["kp_w_edits"] = kpe
                u["kp_words"] = kpw
            sp_res["systems"][sys_name] = s_stat
            utts_by_sys_split[sys_name][sname] = u_list
            sp_utts_bundle[sys_name] = u_list

        write_json_gz(utts_out / f"6b2_delib_{sname}_utts.json.gz", sp_utts_bundle)
        blind_splits_out[sname] = sp_res

        print(
            f"  [{sname:18s} ({len(refs):3d})] Oracle={or_std:.2f}% (KP={or_kp:.2f}%) | "
            f"4g={sp_res['systems']['4gram_only']['norm_wer_pct']:.2f}% | "
            f"4g+TxtW4={sp_res['systems']['4gram_plus_delib_textonly_w4a8']['norm_wer_pct']:.2f}% | "
            f"4g+AudFP32={sp_res['systems']['4gram_plus_delib_audio_fp32']['norm_wer_pct']:.2f}% | "
            f"4g+AudW4={sp_res['systems']['4gram_plus_delib_audio_w4a8']['norm_wer_pct']:.2f}% "
            f"(KP={sp_res['systems']['4gram_plus_delib_audio_w4a8']['keep_parens_wer_pct']:.2f}%)",
            flush=True,
        )

    # 4-split macro means & pooled 2,418-clip aggregates
    four_split_macro: dict = {}
    pooled_2418_stats: dict = {}
    for sys_name, _ in systems:
        ms = [blind_splits_out[sn]["systems"][sys_name] for sn in split_order]
        four_split_macro[sys_name] = {
            "norm_wer_pct": round(float(np.mean([x["norm_wer_pct"] for x in ms])), 3),
            "keep_parens_wer_pct": round(float(np.mean([x["keep_parens_wer_pct"] for x in ms])), 3),
            "fleurs_mean_keep_parens_wer_pct": round(
                float(np.mean([blind_splits_out[sn]["systems"][sys_name]["keep_parens_wer_pct"] for sn in ("fleurs_test_clean", "fleurs_test_spk")])),
                3,
            ),
            "norm_cer_pct": round(float(np.mean([x["norm_cer_pct"] for x in ms])), 3),
            "tc_wer_pct": round(float(np.mean([x["tc_wer_pct"] for x in ms])), 3),
            "punct_f1_pct": round(float(np.mean([x["punct_f1_pct"] for x in ms])), 3),
            "case_acc_pct": round(float(np.mean([x["case_acc_pct"] for x in ms])), 3),
        }
        p_utts = [u for sn in split_order for u in utts_by_sys_split[sys_name][sn]]
        pooled_2418_stats[sys_name] = {
            "norm_wer_pct": round(100.0 * sum(u["w_edits"] for u in p_utts) / max(1, sum(u["words"] for u in p_utts)), 3),
            "keep_parens_wer_pct": round(100.0 * sum(u["kp_w_edits"] for u in p_utts) / max(1, sum(u["kp_words"] for u in p_utts)), 3),
            "norm_cer_pct": round(100.0 * sum(u["c_edits"] for u in p_utts) / max(1, sum(u["chars"] for u in p_utts)), 3),
            "tc_wer_pct": round(100.0 * sum(u["tc_w_edits"] for u in p_utts) / max(1, sum(u["tc_words"] for u in p_utts)), 3),
        }

    # 10,000-resample paired cluster bootstraps (seed=2026) — BOTH 4-split macro AND pooled 2,418-clip!
    n_boot = int(p2["bootstrap_resamples"])
    b_seed = int(p2["bootstrap_seed"])
    boot_pairs = [
        ("4g_audio_w4a8_vs_4gram_only", "4gram_only", "4gram_plus_delib_audio_w4a8"),
        ("4g_audio_w4a8_vs_4g_textonly_w4a8", "4gram_plus_delib_textonly_w4a8", "4gram_plus_delib_audio_w4a8"),
        ("4g_audio_fp32_vs_4gram_only", "4gram_only", "4gram_plus_delib_audio_fp32"),
        ("4g_audio_fp32_vs_4g_textonly_fp32", "4gram_plus_delib_textonly_fp32", "4gram_plus_delib_audio_fp32"),
        ("4g_textonly_w4a8_vs_4gram_only", "4gram_only", "4gram_plus_delib_textonly_w4a8"),
        ("audio_only_w4a8_vs_textonly_only_w4a8", "delib_textonly_only_w4a8", "delib_audio_only_w4a8"),
        ("audio_only_w4a8_vs_4gram_only", "4gram_only", "delib_audio_only_w4a8"),
        ("4g_audio_w4a8_vs_4g_audio_fp32", "4gram_plus_delib_audio_fp32", "4gram_plus_delib_audio_w4a8"),
    ]
    bootstraps: dict = {}
    for pname, sys_a, sys_b in boot_pairs:
        pa_u = [u for sn in split_order for u in utts_by_sys_split[sys_a][sn]]
        pb_u = [u for sn in split_order for u in utts_by_sys_split[sys_b][sn]]
        per_sp = {}
        for sn in split_order:
            per_sp[sn] = paired_cluster_bootstrap_v2(
                utts_by_sys_split[sys_a][sn], utts_by_sys_split[sys_b][sn], metric="wer", n_boot=n_boot, seed=b_seed
            )
        bootstraps[pname] = {
            "four_split_macro_wer": paired_cluster_bootstrap_4split_macro(
                utts_by_sys_split[sys_a], utts_by_sys_split[sys_b], split_order, metric="wer", n_boot=n_boot, seed=b_seed
            ),
            "four_split_macro_tc_wer": paired_cluster_bootstrap_4split_macro(
                utts_by_sys_split[sys_a], utts_by_sys_split[sys_b], split_order, metric="tc_wer", n_boot=n_boot, seed=b_seed
            ),
            "pooled_2418_wer": paired_cluster_bootstrap_v2(pa_u, pb_u, metric="wer", n_boot=n_boot, seed=b_seed),
            "pooled_2418_cer": paired_cluster_bootstrap_v2(pa_u, pb_u, metric="cer", n_boot=n_boot, seed=b_seed),
            "pooled_2418_tc_wer": paired_cluster_bootstrap_v2(pa_u, pb_u, metric="tc_wer", n_boot=n_boot, seed=b_seed),
            "per_split_wer": per_sp,
        }

    # Evaluate pre-registered verdict H6B.2
    h2 = p2["hypothesis_H6B_2"]
    b_vs_4g_mac = bootstraps["4g_audio_w4a8_vs_4gram_only"]["four_split_macro_wer"]
    b_vs_4g_pool = bootstraps["4g_audio_w4a8_vs_4gram_only"]["pooled_2418_wer"]
    b_vs_txt_mac = bootstraps["4g_audio_w4a8_vs_4g_textonly_w4a8"]["four_split_macro_wer"]
    b_vs_txt_pool = bootstraps["4g_audio_w4a8_vs_4g_textonly_w4a8"]["pooled_2418_wer"]
    b_only_vs_txt_mac = bootstraps["audio_only_w4a8_vs_textonly_only_w4a8"]["four_split_macro_wer"]
    b_only_vs_txt_pool = bootstraps["audio_only_w4a8_vs_textonly_only_w4a8"]["pooled_2418_wer"]

    aud_lat_ms = float(cpu_lat_audio["mean_ms_per_clip"])
    aud_w4_mib = float(val_lock_obj["model_footprints"]["6b_delib_audio"]["deployed_w4a8_mib"])

    beats_4g = (
        (b_vs_4g_mac["diff_b_minus_a"] <= h2["min_gain_vs_4gram_pp"] and b_vs_4g_mac["p_value_two_sided"] < h2["max_p_vs_4gram"])
        or (b_vs_4g_pool["diff_b_minus_a"] <= h2["min_gain_vs_4gram_pp"] and b_vs_4g_pool["p_value_two_sided"] < h2["max_p_vs_4gram"])
    )
    beats_txt_4g = (
        (b_vs_txt_mac["diff_b_minus_a"] <= h2["min_gain_vs_textonly_pp"] and b_vs_txt_mac["p_value_two_sided"] < h2["max_p_vs_textonly"])
        or (b_vs_txt_pool["diff_b_minus_a"] <= h2["min_gain_vs_textonly_pp"] and b_vs_txt_pool["p_value_two_sided"] < h2["max_p_vs_textonly"])
    )
    beats_txt_any = beats_txt_4g or (
        (b_only_vs_txt_mac["diff_b_minus_a"] <= h2["min_gain_vs_textonly_pp"] and b_only_vs_txt_mac["p_value_two_sided"] < h2["max_p_vs_textonly"])
        or (b_only_vs_txt_pool["diff_b_minus_a"] <= h2["min_gain_vs_textonly_pp"] and b_only_vs_txt_pool["p_value_two_sided"] < h2["max_p_vs_textonly"])
    )
    footprint_ok = (aud_lat_ms <= h2["max_cpu_rescore_ms_per_clip"]) and (aud_w4_mib <= h2["max_w4a8_mib"])

    h2_promote = bool(beats_4g and beats_txt_4g and footprint_ok)
    h2_cond = bool((not h2_promote) and beats_txt_any)

    pooled_oracle_std, pooled_oracle_kp = compute_oracle_wer_both(pooled_refs, pooled_nb)
    macro_oracle_std = round(float(np.mean([blind_splits_out[sn]["k8_oracle_norm_wer_pct"] for sn in split_order])), 3)
    macro_oracle_kp = round(float(np.mean([blind_splits_out[sn]["k8_oracle_keep_parens_wer_pct"] for sn in split_order])), 3)

    peak_vram_all = round(
        max(
            float(stage_a_meta["peak_vram_reserved_mib"]),
            float(stage_b_meta["peak_vram_reserved_mib"]),
            float(blind_vram_max),
        ),
        1,
    )

    summary = {
        "prereg_sha256": prereg_sha,
        "zero_overlap_verification": overlap_rep,
        "val_lock": val_lock_obj,
        "blind_splits": blind_splits_out,
        "four_split_macro_2418": {
            "k8_oracle_norm_wer_pct": macro_oracle_std,
            "k8_oracle_keep_parens_wer_pct": macro_oracle_kp,
            "systems": four_split_macro,
        },
        "pooled_2418": {
            "n_clips": len(pooled_refs),
            "k8_oracle_norm_wer_pct": pooled_oracle_std,
            "k8_oracle_keep_parens_wer_pct": pooled_oracle_kp,
            "systems": pooled_2418_stats,
        },
        "bootstraps_10k": bootstraps,
        "peak_vram_max_mib": peak_vram_all,
        "verdict_H6B_2": {
            "passed": h2_promote,
            "verdict": "PROMOTE" if h2_promote else ("CONDITIONAL" if h2_cond else "DROP"),
            "beats_4gram_bar": bool(beats_4g),
            "beats_textonly_4g_bar": bool(beats_txt_4g),
            "beats_textonly_any_bar": bool(beats_txt_any),
            "footprint_ok": bool(footprint_ok),
            "4g_audio_w4a8_vs_4gram_macro_pp": b_vs_4g_mac["diff_b_minus_a"],
            "4g_audio_w4a8_vs_4gram_macro_p": b_vs_4g_mac["p_value_two_sided"],
            "4g_audio_w4a8_vs_4gram_pooled_pp": b_vs_4g_pool["diff_b_minus_a"],
            "4g_audio_w4a8_vs_4gram_pooled_p": b_vs_4g_pool["p_value_two_sided"],
            "4g_audio_w4a8_vs_4g_textonly_w4a8_macro_pp": b_vs_txt_mac["diff_b_minus_a"],
            "4g_audio_w4a8_vs_4g_textonly_w4a8_macro_p": b_vs_txt_mac["p_value_two_sided"],
            "4g_audio_w4a8_vs_4g_textonly_w4a8_pooled_pp": b_vs_txt_pool["diff_b_minus_a"],
            "4g_audio_w4a8_vs_4g_textonly_w4a8_pooled_p": b_vs_txt_pool["p_value_two_sided"],
            "audio_only_w4a8_vs_textonly_only_w4a8_macro_pp": b_only_vs_txt_mac["diff_b_minus_a"],
            "audio_only_w4a8_vs_textonly_only_w4a8_macro_p": b_only_vs_txt_mac["p_value_two_sided"],
            "cpu_rescore_mean_ms_per_clip": aud_lat_ms,
            "delib_audio_w4a8_mib": aud_w4_mib,
        },
    }
    out_path = out_dir / "track6b2_delib_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\n[6B.2 COMPLETE] Saved summary -> {out_path}", flush=True)
    print("H6B.2 Verdict:", json.dumps(summary["verdict_H6B_2"], indent=2), flush=True)


if __name__ == "__main__":
    main()
