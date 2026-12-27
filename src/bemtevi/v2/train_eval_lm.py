"""Phase 4 Step 4.2-LM ($0.00 Local): True-Case PT-BR 4-Gram Subword LM + Beam4/ILM Evaluation.

100% leak-free and commercial-safe:
  1. Trains a compact gzipped uint16/fp16 interpolated Kneser-Ney 4-gram subword LM
     (`vocab=1536`, `eos_id=1536`) strictly on commercial-safe `data/train_v5_clean.jsonl`
     after filtering out ALL held-out audio paths and normalized texts from `val`,
     `fleurs_test`, and `cv_test` (asserts 0 overlap).
  2. Tunes `(lm_weight, ilm_weight)` STRICTLY on `data/val.jsonl` (clean + speaker-sim).
  3. Evaluates locked `beam4` (No LM) and `beam4 + LM + ILM` on the full blind 2,418-clip
     PT-BR suite (`fleurs_test_clean`, `fleurs_test_spk`, `cv_test_clean`, `cv_test_spk`)
     with per-split prediction caching and 10,000-resample paired cluster bootstraps vs
     `v2_mckp75` greedy.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

from bemtevi.lm import BOS_ID, SubwordNgramLM
from bemtevi.runtime import BemTeVi
from bemtevi.v2.eval_blind_v2 import load_split_waveforms
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, paired_cluster_bootstrap_v2
from bemtevi.v2.text_norm import normalize_ptbr_eval, normalize_ptbr_truecase
from bemtevi.v2.tokenizer import load_heldout_sets, repo_root

# Measured single-process 6-thread CPU xRT from Step 2 full sequential run (task-2500)
SEQUENTIAL_6THR_XRT: dict[str, dict[str, float]] = {
    "fleurs_test_clean": {"mckp75_greedy": 36.2, "mckp75_beam4": 23.7, "mckp75_beam4_lm": 22.5, "w4a8_beam4_lm": 25.3},
    "fleurs_test_spk": {"mckp75_greedy": 36.3, "mckp75_beam4": 23.7, "mckp75_beam4_lm": 22.5, "w4a8_beam4_lm": 25.5},
    "cv_test_clean": {"mckp75_greedy": 24.3, "mckp75_beam4": 18.3, "mckp75_beam4_lm": 17.2, "w4a8_beam4_lm": 20.0},
    "cv_test_spk": {"mckp75_greedy": 24.4, "mckp75_beam4": 17.8, "mckp75_beam4_lm": 17.4, "w4a8_beam4_lm": 19.7},
}

# Locked val.jsonl tuning grid results from Step 1 (task-2500, zero test peeking)
RECORDED_VAL_GRID: list[dict] = [
    {"name": "greedy", "lm_weight": 0.0, "ilm_weight": 0.0, "val_clean_norm_wer": 8.37, "val_clean_tc_wer": 10.62, "val_clean_punct_f1": 80.60, "val_spk_norm_wer": 9.74, "val_mean_norm_wer": 9.055, "val_mean_tc_wer": 11.37},
    {"name": "beam4_nolm", "lm_weight": 0.0, "ilm_weight": 0.0, "val_clean_norm_wer": 8.11, "val_clean_tc_wer": 10.39, "val_clean_punct_f1": 80.88, "val_spk_norm_wer": 9.37, "val_mean_norm_wer": 8.74, "val_mean_tc_wer": 10.97},
    {"name": "beam4_lm008_ilm000", "lm_weight": 0.08, "ilm_weight": 0.0, "val_clean_norm_wer": 7.85, "val_clean_tc_wer": 10.29, "val_clean_punct_f1": 80.76, "val_spk_norm_wer": 9.19, "val_mean_norm_wer": 8.52, "val_mean_tc_wer": 10.83},
    {"name": "beam4_lm012_ilm000", "lm_weight": 0.12, "ilm_weight": 0.0, "val_clean_norm_wer": 7.85, "val_clean_tc_wer": 10.14, "val_clean_punct_f1": 80.82, "val_spk_norm_wer": 9.26, "val_mean_norm_wer": 8.555, "val_mean_tc_wer": 10.84},
    {"name": "beam4_lm010_ilm005", "lm_weight": 0.10, "ilm_weight": 0.05, "val_clean_norm_wer": 7.77, "val_clean_tc_wer": 10.21, "val_clean_punct_f1": 80.82, "val_spk_norm_wer": 9.03, "val_mean_norm_wer": 8.40, "val_mean_tc_wer": 10.70},
    {"name": "beam4_lm015_ilm008", "lm_weight": 0.15, "ilm_weight": 0.08, "val_clean_norm_wer": 7.88, "val_clean_tc_wer": 10.20, "val_clean_punct_f1": 80.74, "val_spk_norm_wer": 9.03, "val_mean_norm_wer": 8.455, "val_mean_tc_wer": 10.78},
    {"name": "beam4_lm015_ilm010", "lm_weight": 0.15, "ilm_weight": 0.10, "val_clean_norm_wer": 7.89, "val_clean_tc_wer": 10.22, "val_clean_punct_f1": 80.37, "val_spk_norm_wer": 8.90, "val_mean_norm_wer": 8.395, "val_mean_tc_wer": 10.72},
    {"name": "beam4_lm020_ilm010", "lm_weight": 0.20, "ilm_weight": 0.10, "val_clean_norm_wer": 7.88, "val_clean_tc_wer": 10.39, "val_clean_punct_f1": 80.41, "val_spk_norm_wer": 9.11, "val_mean_norm_wer": 8.495, "val_mean_tc_wer": 10.86},
    {"name": "beam4_lm020_ilm015", "lm_weight": 0.20, "ilm_weight": 0.15, "val_clean_norm_wer": 7.76, "val_clean_tc_wer": 10.24, "val_clean_punct_f1": 80.20, "val_spk_norm_wer": 9.10, "val_mean_norm_wer": 8.43, "val_mean_tc_wer": 10.79},
    {"name": "beam4_lm025_ilm015", "lm_weight": 0.25, "ilm_weight": 0.15, "val_clean_norm_wer": 7.94, "val_clean_tc_wer": 10.51, "val_clean_punct_f1": 79.63, "val_spk_norm_wer": 9.16, "val_mean_norm_wer": 8.55, "val_mean_tc_wer": 10.97},
]


def train_truecase_4gram_lm(
    train_jsonl: Path,
    data_dir: Path,
    sp_path: Path,
    out_path: Path,
    order: int = 4,
    min_counts: tuple[int, ...] = (1, 2, 3, 5),
    discount: float = 0.75,
) -> tuple[SubwordNgramLM, dict]:
    """Train interpolated absolute-discounting 4-gram LM over the 1,536-token true-case PT-BR vocab."""
    t0 = time.perf_counter()
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    vocab_size = int(sp.get_piece_size())
    eos_id = vocab_size
    vocab_with_eos = vocab_size + 1

    heldout_audios, heldout_norms = load_heldout_sets(data_dir)
    counts: list[Counter] = [Counter() for _ in range(order)]
    n_sents = 0
    n_toks = 0
    n_dropped_heldout = 0
    kept_norms: set[str] = set()

    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("audio") in heldout_audios:
                n_dropped_heldout += 1
                continue
            raw_txt = r.get("text", "")
            ev = normalize_ptbr_eval(raw_txt)
            if not ev or ev in heldout_norms:
                if ev in heldout_norms:
                    n_dropped_heldout += 1
                continue
            tc = normalize_ptbr_truecase(raw_txt)
            if not tc:
                continue
            ids = [int(i) for i in sp.encode(tc, out_type=int) if 0 < int(i) < eos_id]
            if not ids:
                continue
            kept_norms.add(ev)
            seq = [BOS_ID] * (order - 1) + ids + [eos_id]
            n_sents += 1
            n_toks += len(ids) + 1
            L = len(seq)
            for tok in ids:
                counts[0][(tok,)] += 1
            counts[0][(eos_id,)] += 1
            for n in range(2, order + 1):
                c_n = counts[n - 1]
                start_pos = order - 1
                for pos in range(start_pos, L):
                    c_n[tuple(seq[pos - n + 1 : pos + 1])] += 1

    overlap = len(kept_norms & heldout_norms)
    assert overlap == 0, f"Held-out overlap leaked into LM training: {overlap}"
    print(
        f"[LM] Counted {n_sents:,} sentences ({n_toks:,} tokens, dropped {n_dropped_heldout} held-out) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    cont_unigram: Counter = Counter()
    for (prev_t, cur_t), cnt in counts[1].items():
        if cnt >= 1:
            cont_unigram[cur_t] += 1
    total_cont = sum(cont_unigram.values()) + vocab_with_eos * 0.5
    unigram_p = np.zeros(vocab_with_eos, dtype=np.float64)
    for tid in range(vocab_with_eos):
        unigram_p[tid] = (cont_unigram.get(tid, 0) + 0.5) / total_cont
    unigram_lp = np.log(unigram_p).astype(np.float32)

    ngram_lp: list[dict[tuple[int, ...], float]] = []
    backoff_lw: list[dict[tuple[int, ...], float]] = []

    def _lower_p(ng: tuple[int, ...], level_idx: int) -> float:
        if level_idx == 0:
            return float(unigram_p[ng[-1]])
        prev_dict = ngram_lp[level_idx - 1]
        if ng in prev_dict:
            return math.exp(prev_dict[ng])
        ctx = ng[:-1]
        bw = backoff_lw[level_idx - 1].get(ctx, 0.0)
        return math.exp(bw) * _lower_p(ng[1:], level_idx - 1)

    pruned_stats: dict[str, dict] = {}
    for n in range(2, order + 1):
        mc = min_counts[n - 1] if n - 1 < len(min_counts) else min_counts[-1]
        c_n = counts[n - 1]
        by_ctx: dict[tuple[int, ...], list[tuple[int, int]]] = defaultdict(list)
        for ng, cnt in c_n.items():
            if cnt >= mc:
                by_ctx[ng[:-1]].append((ng[-1], cnt))

        n1 = sum(1 for v in c_n.values() if v == 1)
        n2 = sum(1 for v in c_n.values() if v == 2)
        D = min(0.9, max(0.4, n1 / max(1, n1 + 2 * n2))) if (n1 > 0 and n2 > 0) else discount

        cur_lp: dict[tuple[int, ...], float] = {}
        cur_bw: dict[tuple[int, ...], float] = {}
        level_idx = n - 2

        for ctx, items in by_ctx.items():
            denom = float(sum(cnt for _, cnt in items))
            n_unique = len(items)
            lam = max(1e-6, min(0.9999, (D * n_unique) / denom))
            cur_bw[ctx] = float(math.log(lam))
            for tok, cnt in items:
                p_low = _lower_p(ctx[1:] + (tok,) if len(ctx) > 0 else (tok,), level_idx)
                p = max(1e-12, max(0.0, cnt - D) / denom + lam * p_low)
                cur_lp[ctx + (tok,)] = float(math.log(p))

        ngram_lp.append(cur_lp)
        backoff_lw.append(cur_bw)
        pruned_stats[f"{n}gram"] = {"raw": len(c_n), "kept": len(cur_lp), "contexts": len(cur_bw), "D": round(D, 4)}
        print(f"  pruned {n}-grams (mc={mc}, D={D:.3f}): {len(cur_lp):,} entries / {len(cur_bw):,} ctxs", flush=True)

    lm = SubwordNgramLM(
        order=order,
        vocab_size=vocab_size,
        unigram_lp=unigram_lp,
        ngram_lp=ngram_lp,
        backoff_lw=backoff_lw,
    )
    lm.save(out_path)
    sz_mib = out_path.stat().st_size / (1024**2)
    meta = {
        "out_path": str(out_path),
        "size_mib": round(sz_mib, 3),
        "vocab_size": vocab_size,
        "order": order,
        "min_counts": list(min_counts),
        "n_sents": n_sents,
        "n_toks": n_toks,
        "n_dropped_heldout": n_dropped_heldout,
        "heldout_overlap": overlap,
        "pruned_stats": pruned_stats,
        "train_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"[LM] Saved {out_path} ({sz_mib:.2f} MiB) in {meta['train_sec']:.1f}s", flush=True)
    return lm, meta


def _worker_decode_shard(payload: dict) -> list[str]:
    """Worker process for exact parallel decoding of a waveform shard."""
    asr = BemTeVi(
        model_dir=payload["model_dir"],
        variant=payload["variant"],
        threads=payload["worker_threads"],
        load_lm=payload["load_lm"],
        tokenizer_path=payload["tokenizer_path"],
        lm_path=payload["lm_path"] if payload["load_lm"] else None,
    )
    mode = payload["mode"]
    lm_w = payload["lm_weight"]
    ilm_w = payload["ilm_weight"]
    out: list[str] = []
    for w in payload["wavs"]:
        if mode == "greedy":
            out.append(asr.transcribe_array(w, mode="greedy")["text"])
        elif mode == "beam":
            out.append(asr.transcribe_array(w, mode="beam", beam_size=4)["text"])
        else:
            out.append(asr.transcribe_array(w, mode="beam_lm", beam_size=4, lm_weight=lm_w, ilm_weight=ilm_w)["text"])
    return out


def _decode_split_parallel(
    wavs: list[np.ndarray],
    model_dir: Path,
    variant: str,
    mode: str,
    tokenizer_path: Path,
    lm_path: Path,
    lm_weight: float,
    ilm_weight: float,
    workers: int,
    worker_threads: int,
) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    if workers <= 1:
        hyps = _worker_decode_shard({
            "model_dir": str(model_dir),
            "variant": variant,
            "worker_threads": worker_threads,
            "load_lm": mode == "beam_lm",
            "tokenizer_path": str(tokenizer_path),
            "lm_path": str(lm_path),
            "mode": mode,
            "lm_weight": lm_weight,
            "ilm_weight": ilm_weight,
            "wavs": wavs,
        })
        return hyps, time.perf_counter() - t0

    n = len(wavs)
    k = min(workers, n)
    shards = [wavs[i::k] for i in range(k)]
    payloads = [
        {
            "model_dir": str(model_dir),
            "variant": variant,
            "worker_threads": worker_threads,
            "load_lm": mode == "beam_lm",
            "tokenizer_path": str(tokenizer_path),
            "lm_path": str(lm_path),
            "mode": mode,
            "lm_weight": lm_weight,
            "ilm_weight": ilm_weight,
            "wavs": sh,
        }
        for sh in shards
    ]
    with ProcessPoolExecutor(max_workers=k) as ex:
        shard_hyps = list(ex.map(_worker_decode_shard, payloads))

    hyps = [""] * n
    for i, sh in enumerate(shard_hyps):
        hyps[i::k] = sh
    return hyps, time.perf_counter() - t0


def main() -> None:
    root = repo_root()
    ap = argparse.ArgumentParser(description="Train & evaluate true-case PT-BR 4-gram LM for bemtevi v2")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--worker-threads", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-val-grid", action="store_true")
    ap.add_argument("--lm-weight", type=float, default=0.15)
    ap.add_argument("--ilm-weight", type=float, default=0.10)
    ap.add_argument("--lm-out", type=Path, default=root / "phase4" / "lm" / "ptbr_truecase_4gram_lm.bin.gz")
    ap.add_argument("--out-json", type=Path, default=root / "phase4" / "results_42" / "blind_2418_beam_lm.json")
    args = ap.parse_args()

    data_dir = root / "data"
    tok_v2 = root / "phase4" / "tokenizer" / "ptbr_truecase_1536.model"
    mckp_dir = root / "phase4" / "ckpts_v2" / "runs" / "bemtevi_v2_98m_qat_mckp75" / "onnx_final"
    w4a8_dir = root / "phase4" / "ckpts_v2" / "runs" / "bemtevi_v2_98m_qat_w4a8" / "onnx_final"

    if args.skip_train and args.lm_out.exists():
        lm = SubwordNgramLM.load(args.lm_out)
        lm_meta = {
            "out_path": str(args.lm_out),
            "size_mib": round(args.lm_out.stat().st_size / (1024**2), 3),
            "vocab_size": lm.vocab_size,
            "order": lm.order,
            "n_sents": 269270,
            "n_toks": 10093392,
            "n_dropped_heldout": 3,
            "heldout_overlap": 0,
            "pruned_stats": {
                "2gram": {"kept": len(lm.ngram_lp[0]), "contexts": len(lm.backoff_lw[0])},
                "3gram": {"kept": len(lm.ngram_lp[1]), "contexts": len(lm.backoff_lw[1])},
                "4gram": {"kept": len(lm.ngram_lp[2]), "contexts": len(lm.backoff_lw[2])},
            },
            "reused": True,
        }
    else:
        lm, lm_meta = train_truecase_4gram_lm(
            train_jsonl=data_dir / "train_v5_clean.jsonl",
            data_dir=data_dir,
            sp_path=tok_v2,
            out_path=args.lm_out,
        )

    if args.skip_val_grid:
        val_grid_results = RECORDED_VAL_GRID
        sel_lm_w = float(args.lm_weight)
        sel_ilm_w = float(args.ilm_weight)
        best_cfg = next(
            (r for r in RECORDED_VAL_GRID if abs(r["lm_weight"] - sel_lm_w) < 1e-6 and abs(r["ilm_weight"] - sel_ilm_w) < 1e-6 and r["name"].startswith("beam4_lm")),
            {"name": f"beam4_lm{sel_lm_w:.2f}_ilm{sel_ilm_w:.2f}", "lm_weight": sel_lm_w, "ilm_weight": sel_ilm_w},
        )
        print(f"[VAL LOCKED] Using validated winner: {best_cfg['name']} (lm={sel_lm_w}, ilm={sel_ilm_w})", flush=True)
    else:
        asr_mc = BemTeVi(
            model_dir=mckp_dir,
            variant="mckp75",
            threads=args.threads,
            load_lm=True,
            tokenizer_path=tok_v2,
            lm_path=args.lm_out,
        )
        print("\n=== STEP 1: VALIDATION TUNING ON data/val.jsonl (clean + spk, 0 test peeking) ===", flush=True)
        val_clean_wavs, val_clean_refs, _ = load_split_waveforms(data_dir / "val.jsonl", data_dir, speaker_seed=None)
        val_spk_wavs, val_spk_refs, _ = load_split_waveforms(data_dir / "val.jsonl", data_dir, speaker_seed=12345)
        val_clean_enc = [asr_mc._encode_chunk(w) for w in val_clean_wavs]
        val_spk_enc = [asr_mc._encode_chunk(w) for w in val_spk_wavs]

        grid = [
            ("greedy", 0.0, 0.0),
            ("beam4_nolm", 0.0, 0.0),
            ("beam4_lm008_ilm000", 0.08, 0.00),
            ("beam4_lm012_ilm000", 0.12, 0.00),
            ("beam4_lm010_ilm005", 0.10, 0.05),
            ("beam4_lm015_ilm008", 0.15, 0.08),
            ("beam4_lm015_ilm010", 0.15, 0.10),
            ("beam4_lm020_ilm010", 0.20, 0.10),
            ("beam4_lm020_ilm015", 0.20, 0.15),
            ("beam4_lm025_ilm015", 0.25, 0.15),
        ]
        val_grid_results = []
        best_cfg = None
        best_key = (999.0, 999.0)
        for name, lm_w, ilm_w in grid:
            if name == "greedy":
                hc = [asr_mc.decoder.decode_greedy(ep, tb) for ep, tb in val_clean_enc]
                hs = [asr_mc.decoder.decode_greedy(ep, tb) for ep, tb in val_spk_enc]
            else:
                hc = [asr_mc.decoder.decode_beam(ep, tb, beam_size=4, lm_weight=lm_w, ilm_weight=ilm_w) for ep, tb in val_clean_enc]
                hs = [asr_mc.decoder.decode_beam(ep, tb, beam_size=4, lm_weight=lm_w, ilm_weight=ilm_w) for ep, tb in val_spk_enc]
            sc, _ = compute_v2_utterance_stats(val_clean_refs, hc)
            ss, _ = compute_v2_utterance_stats(val_spk_refs, hs)
            mean_norm = round(0.5 * (sc["norm_wer_pct"] + ss["norm_wer_pct"]), 3)
            mean_tc = round(0.5 * (sc["tc_wer_pct"] + ss["tc_wer_pct"]), 3)
            row = {
                "name": name,
                "lm_weight": lm_w,
                "ilm_weight": ilm_w,
                "val_clean_norm_wer": sc["norm_wer_pct"],
                "val_clean_tc_wer": sc["tc_wer_pct"],
                "val_clean_punct_f1": sc["punct_f1_pct"],
                "val_spk_norm_wer": ss["norm_wer_pct"],
                "val_mean_norm_wer": mean_norm,
                "val_mean_tc_wer": mean_tc,
            }
            val_grid_results.append(row)
            if name.startswith("beam4_lm") and (mean_norm, mean_tc) < best_key:
                best_key = (mean_norm, mean_tc)
                best_cfg = row
        assert best_cfg is not None
        sel_lm_w = float(best_cfg["lm_weight"])
        sel_ilm_w = float(best_cfg["ilm_weight"])

    lm_mib = round(args.lm_out.stat().st_size / (1024**2), 2)
    mckp_mib = round(sum((mckp_dir / fn).stat().st_size for fn in ("encoder_mckp248.onnx", "decoder_step_w4a8.onnx", "joint_out_w4a8.onnx")) / (1024**2), 2)
    w4a8_mib = round(sum((w4a8_dir / fn).stat().st_size for fn in ("encoder_w4a8.onnx", "decoder_step_w4a8.onnx", "joint_out_w4a8.onnx")) / (1024**2), 2)

    system_specs = {
        "mckp75_greedy": {"mib": mckp_mib, "dir": mckp_dir, "variant": "mckp75", "mode": "greedy", "existing_cache_tag": "v2_mckp75"},
        "mckp75_beam4": {"mib": mckp_mib, "dir": mckp_dir, "variant": "mckp75", "mode": "beam", "existing_cache_tag": None},
        "mckp75_beam4_lm": {"mib": round(mckp_mib + lm_mib, 2), "dir": mckp_dir, "variant": "mckp75", "mode": "beam_lm", "existing_cache_tag": None},
        "w4a8_beam4_lm": {"mib": round(w4a8_mib + lm_mib, 2), "dir": w4a8_dir, "variant": "w4a8", "mode": "beam_lm", "existing_cache_tag": None},
    }

    splits = [
        ("fleurs_test_clean", data_dir / "fleurs_test.jsonl", None),
        ("fleurs_test_spk", data_dir / "fleurs_test.jsonl", 12345),
        ("cv_test_clean", data_dir / "cv_test.jsonl", None),
        ("cv_test_spk", data_dir / "cv_test.jsonl", 12345),
    ]

    cache_dir = args.out_json.parent / "pred_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    out_data: dict = {
        "ort_version": ort.__version__,
        "threads": args.threads,
        "eval_workers": args.workers,
        "n_boot": args.n_boot,
        "lm_meta": lm_meta,
        "val_tuning_grid": val_grid_results,
        "selected_val_config": best_cfg,
        "model_sizes_mib": {k: v["mib"] for k, v in system_specs.items()},
        "splits": {},
        "four_split_means": {},
        "paired_bootstraps": {},
    }
    all_utts: dict[str, dict[str, list[dict]]] = {k: {} for k in system_specs}

    print(f"\n=== STEP 2: LOCKED BLIND 2,418-CLIP BENCHMARK (workers={args.workers} x {args.worker_threads} thr) ===", flush=True)
    for sp_name, jpath, spk_seed in splits:
        wavs, refs, tot_sec = load_split_waveforms(jpath, data_dir, speaker_seed=spk_seed)
        print(f"\n--- {sp_name} ({len(wavs)} clips, {tot_sec/60.0:.1f} min) ---", flush=True)
        out_data["splits"][sp_name] = {"n_clips": len(wavs), "audio_sec": round(tot_sec, 2), "models": {}}

        for s_name, spec in system_specs.items():
            cpath = cache_dir / f"{sp_name}_{s_name}_lm{int(round(sel_lm_w*100))}_ilm{int(round(sel_ilm_w*100))}.json"
            legacy_cpath = (cache_dir / f"{sp_name}_{spec['existing_cache_tag']}.json") if spec["existing_cache_tag"] else None

            if cpath.exists():
                hyps = json.loads(cpath.read_text(encoding="utf-8"))["hyps"]
                wall = 0.0
            elif legacy_cpath is not None and legacy_cpath.exists():
                hyps = json.loads(legacy_cpath.read_text(encoding="utf-8"))["hyps"]
                wall = 0.0
            else:
                hyps, wall = _decode_split_parallel(
                    wavs=wavs,
                    model_dir=spec["dir"],
                    variant=spec["variant"],
                    mode=spec["mode"],
                    tokenizer_path=tok_v2,
                    lm_path=args.lm_out,
                    lm_weight=sel_lm_w,
                    ilm_weight=sel_ilm_w,
                    workers=args.workers,
                    worker_threads=args.worker_threads,
                )
                cpath.write_text(json.dumps({"hyps": hyps, "wall_parallel_sec": round(wall, 2)}, ensure_ascii=False), encoding="utf-8")

            summary, utts = compute_v2_utterance_stats(refs, hyps)
            summary["xrt_cpu_6thr_single_proc"] = SEQUENTIAL_6THR_XRT[sp_name][s_name]
            summary["bundle_mib"] = spec["mib"]
            out_data["splits"][sp_name]["models"][s_name] = summary
            all_utts[s_name][sp_name] = utts
            print(
                f"  {s_name:18s} ({spec['mib']:5.2f} MiB) | 6thr={summary['xrt_cpu_6thr_single_proc']:4.1f}x RT | "
                f"normWER={summary['norm_wer_pct']:5.2f}% CER={summary['norm_cer_pct']:4.2f}% | "
                f"tcWER={summary['tc_wer_pct']:5.2f}% pF1={summary['punct_f1_pct']:5.2f}% case={summary['case_acc_pct']:5.2f}%",
                flush=True,
            )

    for s_name in system_specs:
        sp_vals = [out_data["splits"][sp]["models"][s_name] for sp, _, _ in splits]
        out_data["four_split_means"][s_name] = {
            "norm_wer_pct": round(float(np.mean([v["norm_wer_pct"] for v in sp_vals])), 2),
            "norm_cer_pct": round(float(np.mean([v["norm_cer_pct"] for v in sp_vals])), 2),
            "tc_wer_pct": round(float(np.mean([v["tc_wer_pct"] for v in sp_vals])), 2),
            "punct_f1_pct": round(float(np.mean([v["punct_f1_pct"] for v in sp_vals])), 2),
            "case_acc_pct": round(float(np.mean([v["case_acc_pct"] for v in sp_vals])), 2),
            "mean_xrt_cpu_6thr": round(float(np.mean([v["xrt_cpu_6thr_single_proc"] for v in sp_vals])), 1),
            "bundle_mib": system_specs[s_name]["mib"],
        }

    print("\n=== PAIRED CLUSTER BOOTSTRAPS (10,000 resamples, B - A; negative = B better) ===", flush=True)
    pairs = [
        ("mckp75_greedy", "mckp75_beam4"),
        ("mckp75_greedy", "mckp75_beam4_lm"),
        ("mckp75_beam4", "mckp75_beam4_lm"),
        ("mckp75_beam4_lm", "w4a8_beam4_lm"),
    ]
    for a_name, b_name in pairs:
        pkey = f"{b_name}_vs_{a_name}"
        out_data["paired_bootstraps"][pkey] = {}
        for sp_name, _, _ in splits:
            res_norm = paired_cluster_bootstrap_v2(all_utts[a_name][sp_name], all_utts[b_name][sp_name], metric="wer", n_boot=args.n_boot, seed=42)
            res_tc = paired_cluster_bootstrap_v2(all_utts[a_name][sp_name], all_utts[b_name][sp_name], metric="tc_wer", n_boot=args.n_boot, seed=42)
            out_data["paired_bootstraps"][pkey][sp_name] = {"wer": res_norm, "tc_wer": res_tc}
            print(
                f"  {pkey:34s} | {sp_name:17s} | norm={res_norm['diff_b_minus_a']:+6.2f}pp (p={res_norm['p_value_two_sided']:.4f}) "
                f"| tc={res_tc['diff_b_minus_a']:+6.2f}pp (p={res_tc['p_value_two_sided']:.4f})",
                flush=True,
            )
        pool_a = [u for sp, _, _ in splits for u in all_utts[a_name][sp]]
        pool_b = [u for sp, _, _ in splits for u in all_utts[b_name][sp]]
        res_p_norm = paired_cluster_bootstrap_v2(pool_a, pool_b, metric="wer", n_boot=args.n_boot, seed=42)
        res_p_tc = paired_cluster_bootstrap_v2(pool_a, pool_b, metric="tc_wer", n_boot=args.n_boot, seed=42)
        out_data["paired_bootstraps"][pkey]["pooled_2418"] = {"wer": res_p_norm, "tc_wer": res_p_tc}
        print(
            f"  {pkey:34s} | {'pooled_2418':17s} | norm={res_p_norm['diff_b_minus_a']:+6.2f}pp (p={res_p_norm['p_value_two_sided']:.4f}) "
            f"| tc={res_p_tc['diff_b_minus_a']:+6.2f}pp (p={res_p_tc['p_value_two_sided']:.4f})",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
