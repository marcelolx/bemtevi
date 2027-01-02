"""Phase 6 — Gate 6C Track 6C.2a: Entity-Weighted GRPO (`6c_grpo_entity`) vs Matched Uniform-WER
GRPO Control (`6c_grpo_uniform`) on Production `bemtevi v2.0.1` (`stage3_rl.pt`).

Strict Zero-Leakage Protocol:
  1. Verifies SHA-256 of `phase6/gate6c_prereg.json` vs `phase6/gate6c_prereg.sha256` FIRST.
  2. Programmatically asserts ZERO audio-path or normalized-text overlap between `train_16a_40h.jsonl`
     and `val.jsonl`, `fleurs_test.jsonl`, `cv_test.jsonl`.
  3. Builds deterministic locked PT-BR Entity Word Detector from `train_16a_40h.jsonl` (`top_1000`
     frequency table + non-sentence-initial capitalized proper nouns + acronyms + hyphenated compounds
     + digits).
  4. Selects `2,000` entity-rich clips strictly from `train_16a_40h.jsonl` (`seed=42`, `[2.0s, 15.0s]`).
  5. Pre-extracts `K=8` RNN-T beam hypotheses via `TorchCPUBeamDecoder` on `stage3_rl.pt`, exact
     frozen `h_11` (`blocks[0..11]` output, bit-exact FP32), and exact frozen reference RNN-T
     log-probabilities `log pi_ref(y_k | x)`.
  6. Trains TWO matched arms (`seed=42`, `lr=5e-5`, 3 epochs, atomic per-epoch checkpoints, updating
     `blocks[12..15] + enc_norm + pred_net + joint_net`) with exact clipped importance-sampled GRPO
     (`eps=0.20`, `beta_kl=0.02`, `0.20` RNN-T CE anchor):
       - `6c_grpo_uniform`: `R_i = -WER_norm(hyp_i, ref)`
       - `6c_grpo_entity` : `R_i = -(WER_norm(hyp_i, ref) + 2.0 * WER_entity(hyp_i, ref))`
  7. Strict Validation Lock (`val_clean` 385 + `val_spk` 385 = `770` clips): evaluates `stage3_rl.pt`
     and all 3 epochs of both arms (greedy + `beam4 + 5.13 MiB 4-gram LM + ILM`), locks ONE checkpoint
     per arm to `phase6/results_6c/track6c2a_val_lock.json` BEFORE opening blind test sets!
  8. Single Locked Blind Evaluation (`2,418` clips: `fleurs_test_clean`, `fleurs_test_spk`,
     `cv_test_clean`, `cv_test_spk`, greedy + `beam4 + 4-gram LM + ILM`): reports 4-split macro WER,
     FLEURS Keep-Parens WER, Blind Entity/Proper-Noun WER, Strict Proper-Noun WER, True-Case WER,
     Punct F1, and 10,000-resample paired cluster bootstraps (`seed=2026`) with verdict `H6C.2a`.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import random
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import jiwer
import numpy as np
import sentencepiece as spm
import torch
import torchaudio

from bemtevi.lm import SubwordNgramLM
from bemtevi.runtime import SAMPLE_RATE, split_audio_at_pauses
from bemtevi.train.blocks import _length_mask
from bemtevi.v2.error_autopsy import align_words
from bemtevi.v2.eval_blind_v2 import load_split_waveforms
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, paired_cluster_bootstrap_v2
from bemtevi.v2.model_v2 import FastConformerV2ASR, V2Config
from bemtevi.v2.phase6_6a_track2_sutalm import TorchCPUBeamDecoder, _combine_chunk_beams
from bemtevi.v2.phase6_6b_track2_delib import (
    compute_keep_parens_wer_stats,
    paired_cluster_bootstrap_4split_macro,
    verify_zero_overlap,
)
from bemtevi.v2.run_gate41a import cosine_lr_mult, read_wav_fast, seed_everything, verify_prereg_sha256
from bemtevi.v2.text_norm import normalize_ptbr_eval, normalize_ptbr_truecase
from bemtevi.v2.tokenizer import repo_root


def write_json_gz(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
    with gzip.open(path, "wb", compresslevel=9) as f:
        f.write(raw)


def load_json_gz(path: Path):
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Deterministic PT-BR Entity Word Detector (Locked in gate6c_prereg.json)
# ---------------------------------------------------------------------------

class PTBREntityDetector:
    """Deterministic PT-BR Entity / Proper-Noun / Rare Word Detector.

    Builds `top_k` common-word table strictly from `train_16a_40h.jsonl` (descending count,
    lexicographic tie-break). For any raw true-case reference `ref_raw`:
      - Strict proper/compound/number words:
          * non-sentence-initial capitalized words in `normalize_ptbr_truecase(ref_raw)`
          * all-caps acronyms/abbreviations (`len >= 2`)
          * hyphenated compounds (`'-' in tok` and `len >= 3`)
          * numeric tokens containing any digit `0-9`
      - Full Entity word mask (aligned 1-to-1 with `normalize_ptbr_eval(ref_raw).split()`):
          `is_strict_proper(w) OR (w not in top_1000_train_16a_40h)`
    """

    def __init__(self, train_jsonl: Path, top_k: int = 1000) -> None:
        self.top_k = int(top_k)
        vc: Counter = Counter()
        with train_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                for w in normalize_ptbr_eval(row.get("text", "")).split():
                    vc[w] += 1
        ranked = sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))
        self.top_common: frozenset[str] = frozenset(w for w, _ in ranked[: self.top_k])
        self.min_top_freq = int(ranked[self.top_k - 1][1]) if len(ranked) >= self.top_k else 0
        self.vocab_size = len(vc)

    def tag_ref_words(self, ref_raw: str) -> tuple[list[str], list[bool], list[bool]]:
        """Return `(ref_norm_words, is_entity_mask, is_strict_proper_mask)` of identical length."""
        tc = normalize_ptbr_truecase(ref_raw)
        proper_words: set[str] = set()
        hyphen_words: set[str] = set()
        num_words: set[str] = set()

        prev_sent_end = True
        for tok in tc.split():
            clean = re.sub(r"^[^A-Za-zÀ-ÖØ-öø-ÿ0-9]+|[^A-Za-zÀ-ÖØ-öø-ÿ0-9]+$", "", tok)
            if clean:
                is_prop = ((not prev_sent_end) and clean[0].isupper()) or (
                    len(clean) >= 2 and clean.isupper() and any(ch.isalpha() for ch in clean)
                )
                is_hyph = ("-" in clean) and (len(clean) >= 3)
                is_num = bool(re.search(r"\d", clean))
                for sw in normalize_ptbr_eval(clean).split():
                    if is_prop:
                        proper_words.add(sw)
                    if is_hyph:
                        hyphen_words.add(sw)
                    if is_num:
                        num_words.add(sw)
            prev_sent_end = tok.endswith((".", "?", "!", ":"))

        rw = normalize_ptbr_eval(ref_raw).split()
        strict_mask: list[bool] = []
        entity_mask: list[bool] = []
        for w in rw:
            is_sp = (w in proper_words) or (w in hyphen_words) or (w in num_words) or bool(re.search(r"\d", w))
            is_ent = is_sp or (w not in self.top_common)
            strict_mask.append(is_sp)
            entity_mask.append(is_ent)
        return rw, entity_mask, strict_mask

    def score_hypothesis(self, ref_raw: str, hyp_raw: str) -> dict:
        """Compute exact `(wer_norm, wer_entity, ent_errors, ent_words, prop_errors, prop_words)`."""
        rw, ent_m, prop_m = self.tag_ref_words(ref_raw)
        hw = normalize_ptbr_eval(hyp_raw).split()
        if not rw:
            return {
                "wer_norm": 0.0 if not hw else 1.0,
                "wer_entity": 0.0,
                "ent_errors": 0,
                "ent_words": 0,
                "prop_errors": 0,
                "prop_words": 0,
            }

        ops = align_words(rw, hw)
        tot_edits = 0
        ent_err = ent_w = 0
        prop_err = prop_w = 0
        r_idx = 0
        for op, _, _ in ops:
            if op == "ins":
                tot_edits += 1
            elif op == "eq":
                if ent_m[r_idx]:
                    ent_w += 1
                if prop_m[r_idx]:
                    prop_w += 1
                r_idx += 1
            else:  # sub or del
                tot_edits += 1
                if ent_m[r_idx]:
                    ent_w += 1
                    ent_err += 1
                if prop_m[r_idx]:
                    prop_w += 1
                    prop_err += 1
                r_idx += 1

        wer_norm = float(tot_edits) / float(len(rw))
        wer_ent = float(ent_err) / float(ent_w) if ent_w > 0 else 0.0
        return {
            "wer_norm": wer_norm,
            "wer_entity": wer_ent,
            "ent_errors": ent_err,
            "ent_words": ent_w,
            "prop_errors": prop_err,
            "prop_words": prop_w,
        }


def paired_cluster_bootstrap_custom(
    utts_a: list[dict],
    utts_b: list[dict],
    num_key: str,
    den_key: str,
    metric_name: str,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict:
    """Exact 10k paired cluster bootstrap on arbitrary `(num_key, den_key)` (e.g. `ent_errors/ent_words`)."""
    assert len(utts_a) == len(utts_b)
    clusters: dict[str, list[int]] = {}
    for i, u in enumerate(utts_a):
        assert u["ref_norm"] == utts_b[i]["ref_norm"], f"Misaligned ref at idx {i}"
        clusters.setdefault(u["ref_norm"], []).append(i)

    c_na = np.array([sum(utts_a[i][num_key] for i in idxs) for idxs in clusters.values()], dtype=np.float64)
    c_nb = np.array([sum(utts_b[i][num_key] for i in idxs) for idxs in clusters.values()], dtype=np.float64)
    c_d = np.array([sum(utts_a[i][den_key] for i in idxs) for idxs in clusters.values()], dtype=np.float64)
    n_c = len(c_d)

    val_a = 100.0 * c_na.sum() / max(1.0, c_d.sum())
    val_b = 100.0 * c_nb.sum() / max(1.0, c_d.sum())
    obs_diff = val_b - val_a

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    sum_d = np.maximum(1.0, c_d[idx].sum(axis=1))
    boot_diffs = 100.0 * (c_nb[idx].sum(axis=1) - c_na[idx].sum(axis=1)) / sum_d

    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    p_pos = float(np.mean(boot_diffs >= 0.0))
    p_neg = float(np.mean(boot_diffs <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "metric": metric_name,
        "n_clusters": n_c,
        "val_a": round(float(val_a), 3),
        "val_b": round(float(val_b), 3),
        "diff_b_minus_a": round(float(obs_diff), 3),
        "ci95_lo": round(float(ci_lo), 3),
        "ci95_hi": round(float(ci_hi), 3),
        "p_value_two_sided": round(float(p_two), 4),
        "significant_at_0.05": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }


def paired_cluster_bootstrap_4split_macro_custom(
    utts_a_by_split: dict[str, list[dict]],
    utts_b_by_split: dict[str, list[dict]],
    split_order: tuple[str, ...],
    num_key: str,
    den_key: str,
    metric_name: str,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict:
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
        c_na = np.array([sum(ua[i][num_key] for i in idxs) for idxs in clusters.values()], dtype=np.float64)
        c_nb = np.array([sum(ub[i][num_key] for i in idxs) for idxs in clusters.values()], dtype=np.float64)
        c_d = np.array([sum(ua[i][den_key] for i in idxs) for idxs in clusters.values()], dtype=np.float64)
        n_c = len(c_d)
        total_clusters += n_c

        split_val_a.append(100.0 * c_na.sum() / max(1.0, c_d.sum()))
        split_val_b.append(100.0 * c_nb.sum() / max(1.0, c_d.sum()))

        idx = rng.integers(0, n_c, size=(n_boot, n_c))
        sum_d = np.maximum(1.0, c_d[idx].sum(axis=1))
        boot_diffs_sum += 100.0 * (c_nb[idx].sum(axis=1) - c_na[idx].sum(axis=1)) / sum_d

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
        "metric": f"4split_macro_{metric_name}",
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


# ---------------------------------------------------------------------------
# 2. Frozen-Lower / Trainable-Upper Split & Exact RNN-T GRPO Loss
# ---------------------------------------------------------------------------

def encode_lower_blocks(
    model: FastConformerV2ASR,
    wav: torch.Tensor,
    wav_lens: torch.Tensor,
    split_block: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run frozen `frontend + stem + blocks[0:split_block]` returning `(h_lower, enc_lens, valid_mask)`."""
    feats, mel_lens = model.frontend(wav, wav_lens, apply_specaug=False)
    x, enc_lens = model.stem(feats, mel_lens)
    valid_mask = _length_mask(enc_lens, x.size(1))
    for blk in model.blocks[:split_block]:
        x = blk(x, valid_mask)
    return x, enc_lens, valid_mask


def encode_upper_blocks(
    model: FastConformerV2ASR,
    h_lower: torch.Tensor,
    valid_mask: torch.Tensor,
    split_block: int = 12,
) -> torch.Tensor:
    """Run trainable `blocks[split_block:] + enc_norm` returning `enc`."""
    x = h_lower
    for blk in model.blocks[split_block:]:
        x = blk(x, valid_mask)
    return model.enc_norm(x) * valid_mask.unsqueeze(-1).to(x.dtype)


def rnnt_seq_logprob(
    model: FastConformerV2ASR,
    enc: torch.Tensor,
    enc_len: torch.Tensor,
    tok_ids: list[int],
) -> torch.Tensor:
    """Compute exact RNN-T marginal log-likelihood `log P(y | enc)` via `-torchaudio.functional.rnnt_loss`."""
    device = enc.device
    U = len(tok_ids)
    assert U >= 1, "tok_ids must be non-empty for rnnt_loss"
    tgt = torch.tensor([tok_ids], dtype=torch.int32, device=device)
    sos = torch.zeros((1, 1), dtype=torch.long, device=device)
    pred_in = torch.cat([sos, tgt.long()], dim=1)
    pred_out, _ = model.pred_net(pred_in)
    joint = model.joint_net(enc, pred_out).float()
    nll = torchaudio.functional.rnnt_loss(
        joint,
        tgt,
        enc_len.to(torch.int32),
        torch.tensor([U], dtype=torch.int32, device=device),
        blank=0,
        reduction="sum",
    )
    return -nll


def set_grpo_train_mode(model: FastConformerV2ASR) -> None:
    """Keep all Dropout layers deterministic (eval) for exact GRPO ratio=1.0 while enabling cuDNN LSTM backward."""
    model.eval()
    model.pred_net.lstm.train()


def grpo_clip_step_single_clip(
    model: FastConformerV2ASR,
    h_lower_cpu: torch.Tensor,
    hyp_toks: list[list[int]],
    ref_logps: list[float],
    advantages: list[float],
    gt_toks: list[int],
    clip_eps: float = 0.20,
    beta_kl: float = 0.02,
    ce_weight: float = 0.20,
    loss_scale: float = 1.0,
    split_block: int = 12,
) -> dict:
    """Exact detached-`enc_det` clipped importance-sampled GRPO + Schulman k3 KL + RNN-T CE backward
    for ONE clip (VRAM < 1.2 GB, bit-exact gradients vs naive full-graph backward!).
    """
    device = next(model.parameters()).device
    h_l = h_lower_cpu.unsqueeze(0).to(device=device, dtype=torch.float32)  # (1, T, 512)
    T_len = h_l.size(1)
    valid_mask = torch.ones((1, T_len), dtype=torch.bool, device=device)
    enc_len = torch.tensor([T_len], dtype=torch.long, device=device)

    enc = encode_upper_blocks(model, h_l, valid_mask, split_block=split_block)
    enc_det = enc.detach().requires_grad_(True)

    K = len(hyp_toks)
    pg_val = 0.0
    kl_val = 0.0
    ce_val = 0.0
    mean_ratio = 0.0
    clipped_cnt = 0

    if K > 0:
        inv_k = 1.0 / float(K)
        for k_i in range(K):
            toks = hyp_toks[k_i]
            L_k = float(max(1, len(toks)))
            logp_theta = rnnt_seq_logprob(model, enc_det, enc_len, toks)
            logp_old = float(ref_logps[k_i])
            adv = float(advantages[k_i])

            # Length-normalized log-ratio for numerical stability on variable-length utterances
            log_ratio = (logp_theta - logp_old) / L_k
            ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
            ratio_clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            surr = torch.minimum(ratio * adv, ratio_clipped * adv)
            loss_pg_k = -surr

            # Schulman k3 unbiased non-negative reverse-KL penalty
            log_ref_minus_theta = (logp_old - logp_theta) / L_k
            kl_k = torch.exp(torch.clamp(log_ref_minus_theta, -10.0, 10.0)) - log_ref_minus_theta - 1.0

            loss_k = inv_k * (loss_pg_k + beta_kl * kl_k)
            if torch.isfinite(loss_k):
                (loss_scale * loss_k).backward()
                pg_val += float(loss_pg_k.detach().item()) * inv_k
                kl_val += float(kl_k.detach().item()) * inv_k
                r_f = float(ratio.detach().item())
                mean_ratio += r_f * inv_k
                if r_f > 1.0 + clip_eps or r_f < 1.0 - clip_eps:
                    clipped_cnt += 1

    if ce_weight > 0.0 and len(gt_toks) >= 1:
        logp_gt = rnnt_seq_logprob(model, enc_det, enc_len, gt_toks)
        loss_ce = (-logp_gt) / float(len(gt_toks))
        if torch.isfinite(loss_ce):
            (loss_scale * ce_weight * loss_ce).backward()
            ce_val = float(loss_ce.detach().item())

    if enc_det.grad is not None and torch.isfinite(enc_det.grad).all():
        enc.backward(enc_det.grad)
        ok = True
    else:
        ok = False

    return {
        "ok": ok,
        "pg_loss": pg_val,
        "kl_loss": kl_val,
        "ce_loss": ce_val,
        "mean_ratio": mean_ratio if K > 0 else 1.0,
        "clip_frac": clipped_cnt / max(1, K),
    }


def compute_group_advantages(rewards: list[float]) -> list[float]:
    arr = np.asarray(rewards, dtype=np.float64)
    if len(arr) <= 1 or float(np.std(arr)) < 1e-8:
        return [0.0] * len(arr)
    adv = (arr - float(np.mean(arr))) / (float(np.std(arr)) + 1e-6)
    return [float(x) for x in adv]


# ---------------------------------------------------------------------------
# 3. Fast GPU Encode + Multi-Worker CPU Greedy & Beam4+LM+ILM Evaluation
# ---------------------------------------------------------------------------

def _worker_decode_eval_shard(payload: dict) -> list[dict]:
    """CPU worker returning BOTH exact greedy AND beam4+4gram+ILM top-1 text from precomputed `enc_proj`."""
    torch.set_num_threads(1)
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
    alpha_4g = float(payload["alpha_4g"])
    beta_ilm = float(payload["beta_ilm"])
    max_sym = int(payload["max_sym_per_frame"])
    fbt = float(payload["fast_blank_thresh"])
    pm = float(payload["prune_margin"])

    out = []
    for chunk_eps in payload["clip_enc_projs"]:
        g_parts = []
        chunk_nbs = []
        for ep_np in chunk_eps:
            ep_t = torch.from_numpy(ep_np)
            g_parts.append(dec.decode_greedy(ep_t, max_sym_per_frame=5))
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
        comb = _combine_chunk_beams(chunk_nbs, beam_size=beam_size)
        if comb:
            best_b = max(
                comb,
                key=lambda h: float(h["ac"]) + alpha_4g * float(h["lm4g"]) - beta_ilm * float(h["ilm"]),
            )
            b_txt = str(best_b["text"])
        else:
            b_txt = ""
        out.append({"greedy": " ".join(x for x in g_parts if x).strip(), "beam4_lm": b_txt})
    return out


def _worker_extract_k8_train_shard(payload: dict) -> list[list[dict]]:
    torch.set_num_threads(1)
    ck = torch.load(payload["ckpt_path"], map_location="cpu", weights_only=False)
    cfg = V2Config(**ck["cfg"])
    full_m = FastConformerV2ASR(cfg).eval()
    full_m.load_state_dict(ck["state_dict"], strict=True)
    sp = spm.SentencePieceProcessor(model_file=payload["tok_path"])
    lm = SubwordNgramLM.load(Path(payload["lm_path"]))
    dec = TorchCPUBeamDecoder(full_m.pred_net, full_m.joint_net, sp, lm)
    del full_m, ck

    out = []
    for ep_np in payload["enc_projs"]:
        nb = dec.decode_beam_nbest(
            torch.from_numpy(ep_np),
            beam_size=int(payload["beam_size"]),
            proposal_lm_weight=float(payload["proposal_lm_weight"]),
            proposal_ilm_weight=float(payload["proposal_ilm_weight"]),
            max_sym_per_frame=int(payload["max_sym_per_frame"]),
            fast_blank_thresh=float(payload["fast_blank_thresh"]),
            prune_margin=float(payload["prune_margin"]),
        )
        out.append(nb)
    return out


@torch.no_grad()
def evaluate_checkpoint_on_split(
    ckpt_path: Path,
    wavs: list[np.ndarray],
    refs: list[str],
    entity_detector: PTBREntityDetector,
    tok_path: Path,
    lm_path: Path,
    eval_cfg: dict,
    device: torch.device,
    workers: int = 4,
) -> tuple[dict, dict, float]:
    """Evaluate a checkpoint on a split returning `(summary_dict, utts_dict, peak_vram_mib)` for
    BOTH `greedy` and `beam4_lm` modes (incl. Entity WER, Strict Proper WER, Keep-Parens WER).
    """
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = V2Config(**ck["cfg"])
    model = FastConformerV2ASR(cfg).to(device).eval()
    model.load_state_dict(ck["state_dict"], strict=True)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    min_c = float(eval_cfg["min_chunk_sec"])
    max_c = float(eval_cfg["max_chunk_sec"])
    clip_enc_projs: list[list[np.ndarray]] = []
    for wav in wavs:
        chunks = split_audio_at_pauses(wav, SAMPLE_RATE, min_chunk_sec=min_c, max_chunk_sec=max_c)
        c_eps = []
        for _, _, seg in chunks:
            if len(seg) < 400:
                seg = np.pad(seg, (0, 400 - len(seg)))
            wt = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0).to(device)
            wl = torch.tensor([len(seg)], dtype=torch.long, device=device)
            enc, el, _ = model.encode(wt, wl, apply_specaug=False)
            T_b = int(el[0].item())
            ep = model.joint_net.enc_proj(enc[0, :T_b]).detach().cpu().numpy()
            c_eps.append(ep)
        clip_enc_projs.append(c_eps)

    peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if device.type == "cuda" else 0.0
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    k = min(workers, max(1, len(wavs)))
    shards = [clip_enc_projs[i::k] for i in range(k)]
    payloads = [
        {
            "ckpt_path": str(ckpt_path),
            "tok_path": str(tok_path),
            "lm_path": str(lm_path),
            "beam_size": int(eval_cfg["beam_size"]),
            "proposal_lm_weight": float(eval_cfg["proposal_lm_weight"]),
            "proposal_ilm_weight": float(eval_cfg["proposal_ilm_weight"]),
            "alpha_4g": float(eval_cfg["alpha_4g"]),
            "beta_ilm": float(eval_cfg["beta_ilm"]),
            "max_sym_per_frame": int(eval_cfg["max_sym_per_frame"]),
            "fast_blank_thresh": float(eval_cfg["fast_blank_thresh"]),
            "prune_margin": float(eval_cfg["prune_margin"]),
            "clip_enc_projs": sh,
        }
        for sh in shards
    ]
    with ProcessPoolExecutor(max_workers=k) as ex:
        parts = list(ex.map(_worker_decode_eval_shard, payloads))
    decoded: list[dict] = [{} for _ in range(len(wavs))]
    for i, part in enumerate(parts):
        decoded[i::k] = part

    summaries = {}
    utts_out = {}
    for mode in ("greedy", "beam4_lm"):
        hyps = [d[mode] for d in decoded]
        st, u_list = compute_v2_utterance_stats(refs, hyps)
        kp_wer, kp_per_utt = compute_keep_parens_wer_stats(refs, hyps)
        st["keep_parens_wer_pct"] = kp_wer
        tot_ee = tot_ew = tot_pe = tot_pw = 0
        for u, r_raw, h_raw, (kpe, kpw) in zip(u_list, refs, hyps, kp_per_utt):
            es = entity_detector.score_hypothesis(r_raw, h_raw)
            u["kp_w_edits"] = kpe
            u["kp_words"] = kpw
            u["ent_errors"] = es["ent_errors"]
            u["ent_words"] = es["ent_words"]
            u["prop_errors"] = es["prop_errors"]
            u["prop_words"] = es["prop_words"]
            tot_ee += es["ent_errors"]
            tot_ew += es["ent_words"]
            tot_pe += es["prop_errors"]
            tot_pw += es["prop_words"]
        st["entity_wer_pct"] = round(100.0 * tot_ee / max(1, tot_ew), 2)
        st["entity_words"] = tot_ew
        st["strict_proper_wer_pct"] = round(100.0 * tot_pe / max(1, tot_pw), 2)
        st["strict_proper_words"] = tot_pw
        summaries[mode] = st
        utts_out[mode] = u_list

    return summaries, utts_out, peak_vram


# ---------------------------------------------------------------------------
# 4. Select 2,000 Entity-Rich Clips & Pre-Extract K=8 Beams + Frozen h_11 + Ref Logps
# ---------------------------------------------------------------------------

def select_entity_rich_train_clips(
    train_jsonl: Path,
    entity_detector: PTBREntityDetector,
    n_select: int = 2000,
    min_dur: float = 2.0,
    max_dur: float = 15.0,
    seed: int = 42,
) -> list[dict]:
    """Deterministic `seed=42` selection of `2,000` entity-rich clips strictly from `train_16a_40h.jsonl`."""
    tier1 = []  # has >= 1 strict proper noun/acronym/compound/number
    tier2 = []  # has >= 2 entity words
    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "nframes" in r:
                dur = float(r["nframes"]) / float(SAMPLE_RATE)
            else:
                dur = float(r.get("duration", 0.0))
            if dur < min_dur or dur > max_dur:
                continue
            rw, ent_m, prop_m = entity_detector.tag_ref_words(r["text"])
            if len(rw) < 2:
                continue
            n_prop = sum(prop_m)
            n_ent = sum(ent_m)
            rec = {
                "audio": r["audio"],
                "text": r["text"],
                "duration": dur,
                "source": r.get("source", "unknown"),
                "n_prop": n_prop,
                "n_ent": n_ent,
            }
            if n_prop >= 1:
                tier1.append(rec)
            elif n_ent >= 2:
                tier2.append(rec)

    rng = random.Random(seed)
    rng.shuffle(tier1)
    rng.shuffle(tier2)
    chosen = tier1[:n_select]
    if len(chosen) < n_select:
        chosen.extend(tier2[: n_select - len(chosen)])
    assert len(chosen) == n_select, f"Only found {len(chosen)} eligible clips < {n_select}"
    return chosen


@torch.no_grad()
def prepare_grpo_dataset_cache(
    selected_clips: list[dict],
    stage3_ckpt: Path,
    tok_path: Path,
    lm_path: Path,
    data_dir: Path,
    rollout_cfg: dict,
    run_dir: Path,
    device: torch.device,
    workers: int = 4,
) -> tuple[list[dict], list[torch.Tensor], float]:
    """Pre-extract `K=8` beams, exact FP32 `h_11`, and exact frozen `stage3_rl.pt` RNN-T log-probs."""
    meta_p = run_dir / "train2k_grpo_cache.json.gz"
    h11_p = run_dir / "train2k_h11_fp32.pt"
    if meta_p.exists() and h11_p.exists():
        meta = load_json_gz(meta_p)
        h11_list = torch.load(h11_p, map_location="cpu", weights_only=False)
        print(f"  [CACHE HIT] train2k GRPO cache: {len(meta['samples'])} clips", flush=True)
        return meta["samples"], h11_list, float(meta.get("peak_vram_reserved_mib", 0.0))

    sp = spm.SentencePieceProcessor(model_file=str(tok_path))
    ck = torch.load(str(stage3_ckpt), map_location="cpu", weights_only=False)
    cfg = V2Config(**ck["cfg"])
    model = FastConformerV2ASR(cfg).to(device).eval()
    model.load_state_dict(ck["state_dict"], strict=True)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    h11_list: list[torch.Tensor] = []
    enc_projs: list[np.ndarray] = []

    for clip in selected_clips:
        w = read_wav_fast(str(data_dir / clip["audio"]))
        if len(w) < 400:
            w = np.pad(w, (0, 400 - len(w)))
        wt = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).unsqueeze(0).to(device)
        wl = torch.tensor([len(w)], dtype=torch.long, device=device)
        h_low, el, vm = encode_lower_blocks(model, wt, wl, split_block=12)
        enc = encode_upper_blocks(model, h_low, vm, split_block=12)
        T_b = int(el[0].item())
        h11_list.append(h_low[0, :T_b].detach().cpu().contiguous())  # exact FP32 (T_b, 512)
        enc_projs.append(model.joint_net.enc_proj(enc[0, :T_b]).detach().cpu().numpy())

    t_enc = time.perf_counter() - t0
    print(f"  [6C.2a Cache] Encoded {len(selected_clips)} clips in {t_enc:.1f}s; running K=8 CPU beam rollouts ({workers} workers)...", flush=True)

    t_b0 = time.perf_counter()
    k = min(workers, max(1, len(selected_clips)))
    shards = [enc_projs[i::k] for i in range(k)]
    payloads = [
        {
            "ckpt_path": str(stage3_ckpt),
            "tok_path": str(tok_path),
            "lm_path": str(lm_path),
            "beam_size": int(rollout_cfg["beam_size"]),
            "proposal_lm_weight": float(rollout_cfg["proposal_lm_weight"]),
            "proposal_ilm_weight": float(rollout_cfg["proposal_ilm_weight"]),
            "max_sym_per_frame": int(rollout_cfg["max_sym_per_frame"]),
            "fast_blank_thresh": float(rollout_cfg["fast_blank_thresh"]),
            "prune_margin": float(rollout_cfg["prune_margin"]),
            "enc_projs": sh,
        }
        for sh in shards
    ]
    with ProcessPoolExecutor(max_workers=k) as ex:
        parts = list(ex.map(_worker_extract_k8_train_shard, payloads))
    nbests: list[list[dict]] = [[] for _ in range(len(selected_clips))]
    for i, part in enumerate(parts):
        nbests[i::k] = part
    t_beam = time.perf_counter() - t_b0
    print(f"  [6C.2a Cache] CPU K=8 beam rollouts done in {t_beam:.1f}s; computing exact frozen RNN-T ref log-probs on GPU...", flush=True)

    t_r0 = time.perf_counter()
    samples: list[dict] = []
    for idx, (clip, nb, h_low_cpu) in enumerate(zip(selected_clips, nbests, h11_list)):
        h_l = h_low_cpu.unsqueeze(0).to(device=device, dtype=torch.float32)
        T_b = h_l.size(1)
        vm = torch.ones((1, T_b), dtype=torch.bool, device=device)
        enc = encode_upper_blocks(model, h_l, vm, split_block=12)
        enc_len = torch.tensor([T_b], dtype=torch.long, device=device)

        gt_toks = [t for t in sp.encode(normalize_ptbr_truecase(clip["text"]), out_type=int) if t > 0]
        hyp_texts: list[str] = []
        hyp_toks: list[list[int]] = []
        ref_logps: list[float] = []
        seen_toks: set[tuple[int, ...]] = set()
        for h in nb:
            toks = [t for t in sp.encode(normalize_ptbr_truecase(h["text"]), out_type=int) if t > 0]
            if not toks:
                continue
            key = tuple(toks)
            if key in seen_toks:
                continue
            seen_toks.add(key)
            lp = float(rnnt_seq_logprob(model, enc, enc_len, toks).item())
            if math.isfinite(lp):
                hyp_texts.append(str(h["text"]))
                hyp_toks.append(toks)
                ref_logps.append(round(lp, 5))
        samples.append(
            {
                "idx": idx,
                "audio": clip["audio"],
                "ref_text": clip["text"],
                "gt_toks": gt_toks,
                "hyp_texts": hyp_texts,
                "hyp_toks": hyp_toks,
                "ref_logps": ref_logps,
                "n_prop": clip["n_prop"],
                "n_ent": clip["n_ent"],
            }
        )

    peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if device.type == "cuda" else 0.0
    print(f"  [6C.2a Cache] Ref log-probs computed in {time.perf_counter()-t_r0:.1f}s (peakVRAM={peak_vram:.0f}MiB)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    run_dir.mkdir(parents=True, exist_ok=True)
    write_json_gz(
        meta_p,
        {
            "n_clips": len(samples),
            "gpu_enc_sec": round(t_enc, 1),
            "cpu_beam_sec": round(t_beam, 1),
            "peak_vram_reserved_mib": peak_vram,
            "samples": samples,
        },
    )
    torch.save(h11_list, h11_p)
    return samples, h11_list, peak_vram


# ---------------------------------------------------------------------------
# 5. Train Matched GRPO Arm (Uniform vs Entity-Weighted)
# ---------------------------------------------------------------------------

def train_grpo_arm(
    arm_name: str,
    entity_weight: float,
    samples: list[dict],
    h11_list: list[torch.Tensor],
    entity_detector: PTBREntityDetector,
    stage3_ckpt: Path,
    tr_cfg: dict,
    run_dir: Path,
    device: torch.device,
) -> tuple[list[Path], dict]:
    """Train 3 epochs of clipped importance-sampled GRPO saving `ep1.pt`, `ep2.pt`, `ep3.pt`."""
    arm_dir = run_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(tr_cfg["epochs"])
    ep_ckpts = [arm_dir / f"ep{e}.pt" for e in range(1, epochs + 1)]
    meta_p = arm_dir / "train_meta.json"
    if all(p.exists() for p in ep_ckpts) and meta_p.exists():
        print(f"[SKIP] {arm_name} already finished -> {meta_p}", flush=True)
        return ep_ckpts, json.loads(meta_p.read_text(encoding="utf-8"))

    # Precompute deterministic per-clip group rewards & advantages under this arm's reward function
    arm_advs: list[list[float]] = []
    n_spread = 0
    for s in samples:
        rews = []
        for h_txt in s["hyp_texts"]:
            sc = entity_detector.score_hypothesis(s["ref_text"], h_txt)
            r_val = -(sc["wer_norm"] + float(entity_weight) * sc["wer_entity"])
            rews.append(r_val)
        advs = compute_group_advantages(rews)
        if any(abs(a) > 1e-6 for a in advs):
            n_spread += 1
        arm_advs.append(advs)

    seed = int(tr_cfg["seed"])
    seed_everything(seed)
    ck = torch.load(str(stage3_ckpt), map_location="cpu", weights_only=False)
    cfg = V2Config(**ck["cfg"])
    model = FastConformerV2ASR(cfg).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)

    # Freeze lower encoder (stem + blocks[0..11]); train blocks[12..15] + enc_norm + pred_net + joint_net
    trainable_prefixes = tuple(f"{m}." for m in tr_cfg["trainable_modules"])
    trainable_params = []
    for name, p in model.named_parameters():
        if name.startswith(trainable_prefixes):
            p.requires_grad_(True)
            trainable_params.append(p)
        else:
            p.requires_grad_(False)

    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())

    lr = float(tr_cfg["lr"])
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=float(tr_cfg["weight_decay"]))
    bsz = int(tr_cfg["batch_size_clips"])
    total_steps = epochs * math.ceil(len(samples) / bsz)
    warmup_steps = max(1, int(total_steps * float(tr_cfg["warmup_frac"])))
    clip_eps = float(tr_cfg["grpo_clip_eps"])
    beta_kl = float(tr_cfg["grpo_beta_kl"])
    ce_w = float(tr_cfg["rnnt_ce_anchor_weight"])
    gclip = float(tr_cfg["grad_clip"])

    start_ep = 0
    global_step = 0
    elapsed_prev = 0.0
    prev_vram = 0.0
    history = []

    resume_p = arm_dir / "epoch_resume.pt"
    if resume_p.exists():
        rck = torch.load(resume_p, map_location="cpu", weights_only=False)
        model.load_state_dict(rck["model"])
        opt.load_state_dict(rck["opt"])
        start_ep = int(rck["next_epoch"])
        global_step = int(rck["global_step"])
        elapsed_prev = float(rck["elapsed_sec"])
        prev_vram = float(rck["peak_vram_reserved_mib"])
        history = list(rck["history"])
        print(f"  [RESUME {arm_name}] ep {start_ep+1}/{epochs} (step={global_step})", flush=True)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"\n=== 6C.2a GRPO TRAIN: {arm_name} (entity_w={entity_weight}) | "
        f"trainable={n_trainable/1e6:.2f}M / {n_total/1e6:.2f}M | clips={len(samples)} ({n_spread} w/ spread) | "
        f"{epochs} ep = {total_steps} steps ===",
        flush=True,
    )
    t0 = time.perf_counter()

    for ep in range(start_ep, epochs):
        # Keep Dropout layers deterministic (eval) for exact ratio=1.0, while enabling cuDNN LSTM backward
        set_grpo_train_mode(model)
        rng = random.Random(seed * 1000 + ep)
        order = list(range(len(samples)))
        rng.shuffle(order)

        ep_pg = ep_kl = ep_ce = ep_rat = ep_clip = 0.0
        n_ok = 0
        t_ep = time.perf_counter()

        for b0 in range(0, len(order), bsz):
            batch_idxs = order[b0 : b0 + bsz]
            denom = float(len(batch_idxs))
            opt.zero_grad(set_to_none=True)

            for s_idx in batch_idxs:
                s = samples[s_idx]
                st = grpo_clip_step_single_clip(
                    model=model,
                    h_lower_cpu=h11_list[s_idx],
                    hyp_toks=s["hyp_toks"],
                    ref_logps=s["ref_logps"],
                    advantages=arm_advs[s_idx],
                    gt_toks=s["gt_toks"],
                    clip_eps=clip_eps,
                    beta_kl=beta_kl,
                    ce_weight=ce_w,
                    loss_scale=1.0 / denom,
                    split_block=12,
                )
                if st["ok"]:
                    ep_pg += st["pg_loss"]
                    ep_kl += st["kl_loss"]
                    ep_ce += st["ce_loss"]
                    ep_rat += st["mean_ratio"]
                    ep_clip += st["clip_frac"]
                    n_ok += 1

            mult = cosine_lr_mult(global_step, total_steps, warmup_steps, min_mult=float(tr_cfg["min_lr_mult"]))
            opt.param_groups[0]["lr"] = lr * mult
            torch.nn.utils.clip_grad_norm_(trainable_params, gclip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1

        cur_elapsed = round(elapsed_prev + (time.perf_counter() - t0), 1)
        cur_vram = round(
            max(prev_vram, torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0), 1
        )
        row = {
            "epoch": ep + 1,
            "step": global_step,
            "epoch_sec": round(time.perf_counter() - t_ep, 1),
            "elapsed_sec": cur_elapsed,
            "pg_loss_mean": round(ep_pg / max(1, n_ok), 5),
            "kl_loss_mean": round(ep_kl / max(1, n_ok), 5),
            "ce_loss_mean": round(ep_ce / max(1, n_ok), 5),
            "mean_ratio": round(ep_rat / max(1, n_ok), 4),
            "clip_frac": round(ep_clip / max(1, n_ok), 4),
            "peak_vram_reserved_mib": cur_vram,
        }
        history.append(row)
        print(
            f"  [{arm_name} ep {ep+1}/{epochs} | {row['epoch_sec']:.1f}s] "
            f"pg={row['pg_loss_mean']:+.4f} kl={row['kl_loss_mean']:.4f} ce={row['ce_loss_mean']:.4f} "
            f"ratio={row['mean_ratio']:.3f} clip={row['clip_frac']:.3f} vram={cur_vram:.0f}MiB",
            flush=True,
        )

        # Save atomic epoch checkpoint for val selection
        tmp_ep = ep_ckpts[ep].with_suffix(".pt.tmp")
        torch.save({"cfg": asdict(cfg), "arm": arm_name, "epoch": ep + 1, "state_dict": model.state_dict()}, tmp_ep)
        tmp_ep.replace(ep_ckpts[ep])

        if ep + 1 < epochs:
            tmp_r = arm_dir / "epoch_resume.pt.tmp"
            torch.save(
                {
                    "next_epoch": ep + 1,
                    "global_step": global_step,
                    "elapsed_sec": cur_elapsed,
                    "peak_vram_reserved_mib": cur_vram,
                    "history": history,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                },
                tmp_r,
            )
            tmp_r.replace(resume_p)

    if resume_p.exists():
        resume_p.unlink()
    meta = {
        "arm": arm_name,
        "entity_weight": entity_weight,
        "n_clips": len(samples),
        "n_clips_with_reward_spread": n_spread,
        "trainable_params": n_trainable,
        "total_params": n_total,
        "total_steps": global_step,
        "elapsed_sec": round(elapsed_prev + (time.perf_counter() - t0), 1),
        "peak_vram_reserved_mib": history[-1]["peak_vram_reserved_mib"] if history else 0.0,
        "history": history,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ep_ckpts, meta


# ---------------------------------------------------------------------------
# 6. Main Orchestration (Zero Leakage -> Val Lock -> Single Locked Blind Eval)
# ---------------------------------------------------------------------------

def _pool_val_metrics(split_stats: dict[str, dict], mode: str) -> dict:
    """Compute exact pooled val_clean + val_spk metrics from per-split utterance lists."""
    u_all = split_stats["val_clean"][mode] + split_stats["val_spk"][mode]
    norm_wer = round(100.0 * sum(u["w_edits"] for u in u_all) / max(1, sum(u["words"] for u in u_all)), 3)
    ent_wer = round(100.0 * sum(u["ent_errors"] for u in u_all) / max(1, sum(u["ent_words"] for u in u_all)), 3)
    prop_wer = round(100.0 * sum(u["prop_errors"] for u in u_all) / max(1, sum(u["prop_words"] for u in u_all)), 3)
    tc_wer = round(100.0 * sum(u["tc_w_edits"] for u in u_all) / max(1, sum(u["tc_words"] for u in u_all)), 3)
    return {
        "pooled_norm_wer_pct": norm_wer,
        "pooled_entity_wer_pct": ent_wer,
        "pooled_strict_proper_wer_pct": prop_wer,
        "pooled_tc_wer_pct": tc_wer,
        "composite_entity_score": round(norm_wer + 2.0 * ent_wer, 3),
    }


def main() -> None:
    root = repo_root()
    ap = argparse.ArgumentParser(description="Gate 6C Track 6C.2a: Entity-Weighted GRPO on Production bemtevi v2.0.1")
    ap.add_argument("--skip-blind", action="store_true")
    args = ap.parse_args()

    prereg, prereg_sha = verify_prereg_sha256(
        root / "phase6" / "gate6c_prereg.json",
        root / "phase6" / "gate6c_prereg.sha256",
    )
    print(f"[6C.2a PREREG LOCKED] SHA-256 = {prereg_sha}", flush=True)

    p2a = prereg["track_6c2a"]
    pa = p2a["production_assets"]
    tr = p2a["training"]
    ev_cfg = p2a["eval_decode_config"]

    # 0. Programmatic zero-overlap check BEFORE any training
    overlap_rep = verify_zero_overlap(
        root / tr["train_jsonl"],
        [root / p for p in tr["zero_overlap_verified_against"]],
    )
    print(f"[6C.2a ZERO-LEAKAGE VERIFIED] {json.dumps(overlap_rep)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(prereg["hardware"]["cuda_memory_fraction"]), device=0)
        print(f"[CUDA] {torch.cuda.get_device_name(0)} | mem_frac={prereg['hardware']['cuda_memory_fraction']}", flush=True)

    out_dir = root / "phase6" / "results_6c"
    utts_out = out_dir / "utts"
    run_dir = root / "phase6" / "runs" / "gate6c" / "track6c2a_grpo"
    out_dir.mkdir(parents=True, exist_ok=True)
    utts_out.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    stage3_ckpt = root / pa["fp32_stage3_rl_ckpt"]
    tok_path = root / pa["tokenizer"]
    lm_path = root / pa["lm_4gram"]
    data_dir = root / "data"

    # 1. Build locked deterministic PT-BR Entity Detector
    entity_det = PTBREntityDetector(
        root / p2a["entity_detector_locked"]["freq_table_source"],
        top_k=int(p2a["entity_detector_locked"]["top_k_common_words"]),
    )
    print(
        f"[6C.2a Entity Detector] vocab={entity_det.vocab_size:,} top_k={entity_det.top_k} "
        f"(min_top_freq={entity_det.min_top_freq})",
        flush=True,
    )

    # 2. Select 2,000 entity-rich clips & prepare K=8 beam + FP32 h_11 + frozen ref logp cache
    selected = select_entity_rich_train_clips(
        root / tr["train_jsonl"],
        entity_det,
        n_select=int(tr["n_selected_clips"]),
        min_dur=float(tr["clip_duration_range_sec"][0]),
        max_dur=float(tr["clip_duration_range_sec"][1]),
        seed=int(tr["seed"]),
    )
    samples, h11_list, cache_vram = prepare_grpo_dataset_cache(
        selected,
        stage3_ckpt=stage3_ckpt,
        tok_path=tok_path,
        lm_path=lm_path,
        data_dir=data_dir,
        rollout_cfg=tr["beam_rollout_config"],
        run_dir=run_dir,
        device=device,
        workers=4,
    )

    # 3. Train TWO matched arms (3 epochs each)
    ckpts_uniform, meta_uniform = train_grpo_arm(
        arm_name="6c_grpo_uniform",
        entity_weight=0.0,
        samples=samples,
        h11_list=h11_list,
        entity_detector=entity_det,
        stage3_ckpt=stage3_ckpt,
        tr_cfg=tr,
        run_dir=run_dir,
        device=device,
    )
    ckpts_entity, meta_entity = train_grpo_arm(
        arm_name="6c_grpo_entity",
        entity_weight=2.0,
        samples=samples,
        h11_list=h11_list,
        entity_detector=entity_det,
        stage3_ckpt=stage3_ckpt,
        tr_cfg=tr,
        run_dir=run_dir,
        device=device,
    )
    del h11_list

    # 4. Strict Validation Selection on val_clean + val_spk (770 clips) BEFORE opening blind sets!
    val_lock_path = out_dir / "track6c2a_val_lock.json"
    print("\n=== 6C.2a STEP 4: STRICT VALIDATION LOCK ON val_clean + val_spk (770 clips) ===", flush=True)
    val_data = {}
    for sp_cfg in p2a["val_lock"]["splits"]:
        wavs, refs, _ = load_split_waveforms(
            root / sp_cfg["jsonl"], data_dir, speaker_seed=sp_cfg["speaker_eval_seed"]
        )
        val_data[sp_cfg["name"]] = (wavs, refs)

    val_candidates: list[tuple[str, Path]] = [
        ("stage3_rl", stage3_ckpt),
        ("6c_grpo_uniform_ep1", ckpts_uniform[0]),
        ("6c_grpo_uniform_ep2", ckpts_uniform[1]),
        ("6c_grpo_uniform_ep3", ckpts_uniform[2]),
        ("6c_grpo_entity_ep1", ckpts_entity[0]),
        ("6c_grpo_entity_ep2", ckpts_entity[1]),
        ("6c_grpo_entity_ep3", ckpts_entity[2]),
    ]
    val_results: dict = {}
    val_vram_max = 0.0
    for cname, cpath in val_candidates:
        sp_summaries = {}
        sp_utts = {}
        for sname, (wavs, refs) in val_data.items():
            ss, uu, pv = evaluate_checkpoint_on_split(
                cpath, wavs, refs, entity_det, tok_path, lm_path, ev_cfg, device, workers=4
            )
            sp_summaries[sname] = ss
            sp_utts[sname] = uu
            val_vram_max = max(val_vram_max, pv)
        pooled_g = _pool_val_metrics(sp_utts, "greedy")
        pooled_b = _pool_val_metrics(sp_utts, "beam4_lm")
        val_results[cname] = {
            "ckpt_path": str(cpath),
            "splits": sp_summaries,
            "pooled_770": {"greedy": pooled_g, "beam4_lm": pooled_b},
        }
        print(
            f"  [VAL {cname:22s}] beam4+LM: WER={pooled_b['pooled_norm_wer_pct']:.3f}% "
            f"EntWER={pooled_b['pooled_entity_wer_pct']:.3f}% PropWER={pooled_b['pooled_strict_proper_wer_pct']:.3f}% | "
            f"greedy: WER={pooled_g['pooled_norm_wer_pct']:.3f}% EntWER={pooled_g['pooled_entity_wer_pct']:.3f}%",
            flush=True,
        )

    # Apply pre-registered selection rules strictly on val_clean + val_spk
    base_val_wer = val_results["stage3_rl"]["pooled_770"]["beam4_lm"]["pooled_norm_wer_pct"]

    best_uniform_ep = min(
        [1, 2, 3],
        key=lambda e: (
            val_results[f"6c_grpo_uniform_ep{e}"]["pooled_770"]["beam4_lm"]["pooled_norm_wer_pct"],
            val_results[f"6c_grpo_uniform_ep{e}"]["pooled_770"]["greedy"]["pooled_norm_wer_pct"],
            e,
        ),
    )

    eligible_ent = [
        e
        for e in (1, 2, 3)
        if val_results[f"6c_grpo_entity_ep{e}"]["pooled_770"]["beam4_lm"]["pooled_norm_wer_pct"]
        <= base_val_wer + 0.20
    ]
    if eligible_ent:
        best_entity_ep = min(
            eligible_ent,
            key=lambda e: (
                val_results[f"6c_grpo_entity_ep{e}"]["pooled_770"]["beam4_lm"]["composite_entity_score"],
                val_results[f"6c_grpo_entity_ep{e}"]["pooled_770"]["beam4_lm"]["pooled_norm_wer_pct"],
                e,
            ),
        )
    else:
        best_entity_ep = min(
            [1, 2, 3],
            key=lambda e: (
                val_results[f"6c_grpo_entity_ep{e}"]["pooled_770"]["beam4_lm"]["pooled_norm_wer_pct"],
                e,
            ),
        )

    val_lock_obj = {
        "prereg_sha256": prereg_sha,
        "zero_overlap_verification": overlap_rep,
        "entity_detector_stats": {
            "train_vocab_size": entity_det.vocab_size,
            "top_k": entity_det.top_k,
            "min_top_freq": entity_det.min_top_freq,
        },
        "locked_checkpoints": {
            "stage3_rl": {"epoch": 0, "ckpt": str(stage3_ckpt)},
            "6c_grpo_uniform": {"epoch": best_uniform_ep, "ckpt": str(ckpts_uniform[best_uniform_ep - 1])},
            "6c_grpo_entity": {"epoch": best_entity_ep, "ckpt": str(ckpts_entity[best_entity_ep - 1])},
        },
        "val_candidates": val_results,
        "training_meta": {
            "6c_grpo_uniform": meta_uniform,
            "6c_grpo_entity": meta_entity,
        },
    }
    val_lock_path.write_text(json.dumps(val_lock_obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(
        f"\n[6C.2a VAL LOCKED -> {val_lock_path}] "
        f"uniform=ep{best_uniform_ep}, entity=ep{best_entity_ep}",
        flush=True,
    )

    if args.skip_blind:
        return

    # 5. SINGLE LOCKED BLIND EVALUATION ON 2,418 CLIPS (4 SPLITS)
    print("\n=== 6C.2a STEP 5: SINGLE LOCKED BLIND EVALUATION (2,418 CLIPS) ===", flush=True)
    locked_arms = [
        ("stage3_rl", stage3_ckpt),
        ("6c_grpo_uniform", ckpts_uniform[best_uniform_ep - 1]),
        ("6c_grpo_entity", ckpts_entity[best_entity_ep - 1]),
    ]
    split_order = tuple(x["name"] for x in p2a["blind_splits"])
    blind_splits_out: dict = {}
    utts_by_sys_split: dict[str, dict[str, list[dict]]] = {}
    blind_vram_max = val_vram_max

    for sp_cfg in p2a["blind_splits"]:
        sname = sp_cfg["name"]
        wavs, refs, tot_sec = load_split_waveforms(
            root / sp_cfg["jsonl"], data_dir, speaker_seed=sp_cfg["speaker_eval_seed"]
        )
        sp_out = {"n_clips": len(refs), "audio_sec": round(tot_sec, 2), "systems": {}}
        sp_utts_bundle: dict[str, list[dict]] = {}

        for arm_name, cpath in locked_arms:
            ss, uu, pv = evaluate_checkpoint_on_split(
                cpath, wavs, refs, entity_det, tok_path, lm_path, ev_cfg, device, workers=4
            )
            blind_vram_max = max(blind_vram_max, pv)
            for mode in ("greedy", "beam4_lm"):
                sys_key = f"{arm_name}_{mode}"
                sp_out["systems"][sys_key] = ss[mode]
                utts_by_sys_split.setdefault(sys_key, {})[sname] = uu[mode]
                sp_utts_bundle[sys_key] = uu[mode]

        write_json_gz(utts_out / f"6c2a_grpo_{sname}_utts.json.gz", sp_utts_bundle)
        blind_splits_out[sname] = sp_out
        print(
            f"  [{sname:18s} ({len(refs):3d})] beam4+LM WER/EntWER: "
            f"stage3={sp_out['systems']['stage3_rl_beam4_lm']['norm_wer_pct']:.2f}/{sp_out['systems']['stage3_rl_beam4_lm']['entity_wer_pct']:.2f}% | "
            f"unif={sp_out['systems']['6c_grpo_uniform_beam4_lm']['norm_wer_pct']:.2f}/{sp_out['systems']['6c_grpo_uniform_beam4_lm']['entity_wer_pct']:.2f}% | "
            f"ent={sp_out['systems']['6c_grpo_entity_beam4_lm']['norm_wer_pct']:.2f}/{sp_out['systems']['6c_grpo_entity_beam4_lm']['entity_wer_pct']:.2f}%",
            flush=True,
        )

    # 4-split macro means & pooled 2,418-clip aggregates
    all_sys_keys = [f"{a}_{m}" for a, _ in locked_arms for m in ("greedy", "beam4_lm")]
    four_split_macro: dict = {}
    pooled_2418: dict = {}
    for sk in all_sys_keys:
        ms = [blind_splits_out[sn]["systems"][sk] for sn in split_order]
        four_split_macro[sk] = {
            "norm_wer_pct": round(float(np.mean([x["norm_wer_pct"] for x in ms])), 3),
            "keep_parens_wer_pct": round(float(np.mean([x["keep_parens_wer_pct"] for x in ms])), 3),
            "fleurs_mean_keep_parens_wer_pct": round(
                float(
                    np.mean(
                        [
                            blind_splits_out[sn]["systems"][sk]["keep_parens_wer_pct"]
                            for sn in ("fleurs_test_clean", "fleurs_test_spk")
                        ]
                    )
                ),
                3,
            ),
            "entity_wer_pct": round(float(np.mean([x["entity_wer_pct"] for x in ms])), 3),
            "strict_proper_wer_pct": round(float(np.mean([x["strict_proper_wer_pct"] for x in ms])), 3),
            "norm_cer_pct": round(float(np.mean([x["norm_cer_pct"] for x in ms])), 3),
            "tc_wer_pct": round(float(np.mean([x["tc_wer_pct"] for x in ms])), 3),
            "punct_f1_pct": round(float(np.mean([x["punct_f1_pct"] for x in ms])), 3),
            "case_acc_pct": round(float(np.mean([x["case_acc_pct"] for x in ms])), 3),
        }
        pu = [u for sn in split_order for u in utts_by_sys_split[sk][sn]]
        pooled_2418[sk] = {
            "norm_wer_pct": round(100.0 * sum(u["w_edits"] for u in pu) / max(1, sum(u["words"] for u in pu)), 3),
            "keep_parens_wer_pct": round(100.0 * sum(u["kp_w_edits"] for u in pu) / max(1, sum(u["kp_words"] for u in pu)), 3),
            "entity_wer_pct": round(100.0 * sum(u["ent_errors"] for u in pu) / max(1, sum(u["ent_words"] for u in pu)), 3),
            "strict_proper_wer_pct": round(100.0 * sum(u["prop_errors"] for u in pu) / max(1, sum(u["prop_words"] for u in pu)), 3),
            "norm_cer_pct": round(100.0 * sum(u["c_edits"] for u in pu) / max(1, sum(u["chars"] for u in pu)), 3),
            "tc_wer_pct": round(100.0 * sum(u["tc_w_edits"] for u in pu) / max(1, sum(u["tc_words"] for u in pu)), 3),
        }

    # 10,000-resample paired cluster bootstraps (seed=2026)
    n_boot = int(p2a["bootstrap_resamples"])
    b_seed = int(p2a["bootstrap_seed"])
    boot_pairs = [
        ("entity_vs_stage3_beam4_lm", "stage3_rl_beam4_lm", "6c_grpo_entity_beam4_lm"),
        ("uniform_vs_stage3_beam4_lm", "stage3_rl_beam4_lm", "6c_grpo_uniform_beam4_lm"),
        ("entity_vs_uniform_beam4_lm", "6c_grpo_uniform_beam4_lm", "6c_grpo_entity_beam4_lm"),
        ("entity_vs_stage3_greedy", "stage3_rl_greedy", "6c_grpo_entity_greedy"),
        ("uniform_vs_stage3_greedy", "stage3_rl_greedy", "6c_grpo_uniform_greedy"),
        ("entity_vs_uniform_greedy", "6c_grpo_uniform_greedy", "6c_grpo_entity_greedy"),
    ]
    bootstraps: dict = {}
    for pname, sys_a, sys_b in boot_pairs:
        pa_u = [u for sn in split_order for u in utts_by_sys_split[sys_a][sn]]
        pb_u = [u for sn in split_order for u in utts_by_sys_split[sys_b][sn]]
        per_sp = {}
        for sn in split_order:
            per_sp[sn] = {
                "norm_wer": paired_cluster_bootstrap_v2(
                    utts_by_sys_split[sys_a][sn], utts_by_sys_split[sys_b][sn], metric="wer", n_boot=n_boot, seed=b_seed
                ),
                "entity_wer": paired_cluster_bootstrap_custom(
                    utts_by_sys_split[sys_a][sn],
                    utts_by_sys_split[sys_b][sn],
                    "ent_errors",
                    "ent_words",
                    "entity_wer",
                    n_boot=n_boot,
                    seed=b_seed,
                ),
            }
        bootstraps[pname] = {
            "four_split_macro_wer": paired_cluster_bootstrap_4split_macro(
                utts_by_sys_split[sys_a], utts_by_sys_split[sys_b], split_order, metric="wer", n_boot=n_boot, seed=b_seed
            ),
            "four_split_macro_entity_wer": paired_cluster_bootstrap_4split_macro_custom(
                utts_by_sys_split[sys_a],
                utts_by_sys_split[sys_b],
                split_order,
                "ent_errors",
                "ent_words",
                "entity_wer",
                n_boot=n_boot,
                seed=b_seed,
            ),
            "four_split_macro_strict_proper_wer": paired_cluster_bootstrap_4split_macro_custom(
                utts_by_sys_split[sys_a],
                utts_by_sys_split[sys_b],
                split_order,
                "prop_errors",
                "prop_words",
                "strict_proper_wer",
                n_boot=n_boot,
                seed=b_seed,
            ),
            "four_split_macro_tc_wer": paired_cluster_bootstrap_4split_macro(
                utts_by_sys_split[sys_a], utts_by_sys_split[sys_b], split_order, metric="tc_wer", n_boot=n_boot, seed=b_seed
            ),
            "pooled_2418_wer": paired_cluster_bootstrap_v2(pa_u, pb_u, metric="wer", n_boot=n_boot, seed=b_seed),
            "pooled_2418_entity_wer": paired_cluster_bootstrap_custom(
                pa_u, pb_u, "ent_errors", "ent_words", "entity_wer", n_boot=n_boot, seed=b_seed
            ),
            "pooled_2418_strict_proper_wer": paired_cluster_bootstrap_custom(
                pa_u, pb_u, "prop_errors", "prop_words", "strict_proper_wer", n_boot=n_boot, seed=b_seed
            ),
            "pooled_2418_tc_wer": paired_cluster_bootstrap_v2(pa_u, pb_u, metric="tc_wer", n_boot=n_boot, seed=b_seed),
            "per_split": per_sp,
        }

    # Evaluate pre-registered verdict H6C.2a (primary: beam4+LM+ILM)
    h2a = p2a["hypothesis_H6C_2a"]
    b_ent_mac = bootstraps["entity_vs_stage3_beam4_lm"]["four_split_macro_entity_wer"]
    b_ent_pool = bootstraps["entity_vs_stage3_beam4_lm"]["pooled_2418_entity_wer"]
    b_wer_mac = bootstraps["entity_vs_stage3_beam4_lm"]["four_split_macro_wer"]
    b_wer_pool = bootstraps["entity_vs_stage3_beam4_lm"]["pooled_2418_wer"]

    ent_win = (
        (
            (b_ent_mac["diff_b_minus_a"] <= h2a["entity_wer_promote_pp"] and b_ent_mac["p_value_two_sided"] < h2a["max_p_value"])
            or (b_ent_pool["diff_b_minus_a"] <= h2a["entity_wer_promote_pp"] and b_ent_pool["p_value_two_sided"] < h2a["max_p_value"])
        )
        and b_wer_mac["diff_b_minus_a"] <= h2a["max_macro_wer_drift_pp"]
    )
    overall_win = b_wer_mac["diff_b_minus_a"] <= h2a["overall_macro_wer_promote_pp"] and b_wer_mac["p_value_two_sided"] < h2a["max_p_value"]
    promote = bool(ent_win or overall_win)
    cond = bool(
        (not promote)
        and (
            b_ent_mac["diff_b_minus_a"] <= h2a["entity_wer_conditional_hi_pp"]
            or b_ent_pool["diff_b_minus_a"] <= h2a["entity_wer_conditional_hi_pp"]
        )
        and b_wer_mac["diff_b_minus_a"] <= h2a["conditional_max_macro_drift_pp"]
    )

    peak_vram_all = round(
        max(
            cache_vram,
            float(meta_uniform["peak_vram_reserved_mib"]),
            float(meta_entity["peak_vram_reserved_mib"]),
            blind_vram_max,
        ),
        1,
    )

    summary = {
        "prereg_sha256": prereg_sha,
        "zero_overlap_verification": overlap_rep,
        "val_lock": val_lock_obj,
        "blind_splits": blind_splits_out,
        "four_split_macro_2418": four_split_macro,
        "pooled_2418": pooled_2418,
        "bootstraps_10k": bootstraps,
        "peak_vram_max_mib": peak_vram_all,
        "verdict_H6C_2a": {
            "passed": promote,
            "verdict": "PROMOTE" if promote else ("CONDITIONAL" if cond else "DROP"),
            "entity_win": bool(ent_win),
            "overall_win": bool(overall_win),
            "entity_vs_stage3_beam4_macro_wer_pp": b_wer_mac["diff_b_minus_a"],
            "entity_vs_stage3_beam4_macro_wer_p": b_wer_mac["p_value_two_sided"],
            "entity_vs_stage3_beam4_macro_entity_wer_pp": b_ent_mac["diff_b_minus_a"],
            "entity_vs_stage3_beam4_macro_entity_wer_p": b_ent_mac["p_value_two_sided"],
            "entity_vs_stage3_beam4_pooled_entity_wer_pp": b_ent_pool["diff_b_minus_a"],
            "entity_vs_stage3_beam4_pooled_entity_wer_p": b_ent_pool["p_value_two_sided"],
            "entity_vs_uniform_beam4_macro_entity_wer_pp": bootstraps["entity_vs_uniform_beam4_lm"]["four_split_macro_entity_wer"]["diff_b_minus_a"],
            "entity_vs_uniform_beam4_macro_entity_wer_p": bootstraps["entity_vs_uniform_beam4_lm"]["four_split_macro_entity_wer"]["p_value_two_sided"],
        },
    }
    out_p = out_dir / "track6c2a_grpo_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\n[6C.2a COMPLETE] Saved -> {out_p}", flush=True)
    print("H6C.2a Verdict:", json.dumps(summary["verdict_H6C_2a"], indent=2), flush=True)


if __name__ == "__main__":
    main()
