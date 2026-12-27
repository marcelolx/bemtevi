"""Phase 5 — Gate 5B.2 ($0.00 CPU-Only): Exact K-Best RNN-T Oracle WER Ceiling for bemtevi v2.0.1.

Extracts the top-K=8 beam hypotheses (with acoustic log-probs, ILM scores, and 4-gram LM scores)
from `bemtevi v2.0.1` (`mckp75`) on `val.jsonl` and the blind splits (`cv_test_clean`, `cv_test_spk`,
`fleurs_test_clean`, `fleurs_test_spk`) on CPU (0 GPU VRAM, parallel workers), computing:
  1. Exact 1-best vs K=8 Oracle WER (both Whisper-norm and Keep-Parens spoken WER, plus True-Case WER)
  2. Exact headroom available for a tiny neural PT-BR LM rescorer (`3f_champion` ~8 MiB W4A8)
  3. Saved `nbest_k8/*.json` candidate lists for instant, zero-recompute neural rescoring benchmarks!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bemtevi.lm import _log_softmax_1d, _logaddexp
from bemtevi.runtime import SAMPLE_RATE, BemTeVi, split_audio_at_pauses
from bemtevi.v2.error_autopsy import align_words
from bemtevi.v2.eval_blind_v2 import load_split_waveforms
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats
from bemtevi.v2.text_norm import normalize_ptbr_eval
from bemtevi.v2.tokenizer import repo_root


def decode_beam_nbest(
    asr: BemTeVi,
    enc_proj: np.ndarray,
    T_b: int,
    beam_size: int = 8,
    lm_weight: float = 0.15,
    ilm_weight: float = 0.10,
    max_sym_per_frame: int = 3,
    fast_blank_thresh: float = 0.98,
    prune_margin: float = 10.0,
) -> list[dict]:
    """Return top-K hypotheses with exact (text, ac_score, lm_score, ilm_score, total_score, n_toks)."""
    dec = asr.decoder
    use_lm = (dec.lm is not None) and (lm_weight != 0.0)
    use_ilm = ilm_weight != 0.0
    blank_log_thresh = math.log(fast_blank_thresh) if fast_blank_thresh > 0.0 else 1.0

    state_cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        (): (dec._sos_pred_p, dec._sos_h, dec._sos_c)
    }
    ilm_cache: dict[tuple[int, ...], np.ndarray] = {}

    def _get_state(ys: tuple[int, ...]):
        st = state_cache.get(ys)
        if st is not None:
            return st
        _, ph, pc = _get_state(ys[:-1])
        tok_arr = np.array([[ys[-1]]], dtype=np.int64)
        st = tuple(dec.dec_sess.run(None, {"tok": tok_arr, "h_in": ph, "c_in": pc}))
        state_cache[ys] = st  # type: ignore[assignment]
        return st

    def _get_ilm_lp(ys: tuple[int, ...], pred_p: np.ndarray) -> np.ndarray:
        lp = ilm_cache.get(ys)
        if lp is not None:
            return lp
        logits = dec.jnt_sess.run(None, {"enc_frame": dec._zero_enc, "pred_step": pred_p})[0][0]
        nb_lp = _log_softmax_1d(logits[1:])
        ilm_cache[ys] = nb_lp
        return nb_lp

    # Track (ac_s, lm_s, ilm_s) separately so neural rescorer has exact acoustic & ILM scores!
    B: dict[tuple[int, ...], tuple[float, float, float]] = {(): (0.0, 0.0, 0.0)}
    expand_k = max(beam_size, 6)

    def _tot(v: tuple[float, float, float]) -> float:
        return v[0] + lm_weight * v[1] - ilm_weight * v[2]

    for t in range(T_b):
        e_t = enc_proj[:, t, :]
        A: dict[tuple[int, ...], tuple[float, float, float]] = {}
        frontier = B

        for sym_step in range(max_sym_per_frame + 1):
            if not frontier:
                break
            next_frontier: dict[tuple[int, ...], tuple[float, float, float]] = {}
            items = sorted(frontier.items(), key=lambda kv: _tot(kv[1]), reverse=True)[:beam_size]

            for ys, (ac_s, lm_s, ilm_s) in items:
                pred_p, _, _ = _get_state(ys)
                logits = dec.jnt_sess.run(None, {"enc_frame": e_t, "pred_step": pred_p})[0][0]
                logp = _log_softmax_1d(logits)

                blk_ac = ac_s + float(logp[0])
                if ys in A:
                    o_ac, o_lm, o_ilm = A[ys]
                    A[ys] = (_logaddexp(o_ac, blk_ac), o_lm, o_ilm)
                else:
                    A[ys] = (blk_ac, lm_s, ilm_s)

                if sym_step == max_sym_per_frame or float(logp[0]) >= blank_log_thresh:
                    continue

                nb_logp = logp[1:]
                top_idx = np.argpartition(nb_logp, -expand_k)[-expand_k:]
                ilm_lp = _get_ilm_lp(ys, pred_p) if use_ilm else None

                for idx0 in top_idx:
                    k = int(idx0) + 1
                    new_ys = ys + (k,)
                    new_ac = ac_s + float(logp[k])
                    new_lm = lm_s + (dec.lm.score_next(ys, k) if (use_lm and dec.lm is not None) else 0.0)
                    new_ilm = ilm_s + (float(ilm_lp[idx0]) if (use_ilm and ilm_lp is not None) else 0.0)

                    if new_ys in next_frontier:
                        o_ac, o_lm, o_ilm = next_frontier[new_ys]
                        next_frontier[new_ys] = (_logaddexp(o_ac, new_ac), o_lm, o_ilm)
                    else:
                        next_frontier[new_ys] = (new_ac, new_lm, new_ilm)

            if next_frontier:
                best_a = max(_tot(v) for v in A.values()) if A else -math.inf
                cand = sorted(next_frontier.items(), key=lambda kv: _tot(kv[1]), reverse=True)[:beam_size]
                frontier = {ys: sc for ys, sc in cand if _tot(sc) >= best_a - prune_margin}
            else:
                frontier = {}

        B = dict(sorted(A.items(), key=lambda kv: _tot(kv[1]), reverse=True)[:beam_size])

    scored = []
    for ys, (ac_s, lm_s, ilm_s) in B.items():
        eos_lm = dec.lm.score_next(ys, dec.eos_id) if (use_lm and dec.lm is not None) else 0.0
        tot_lm = lm_s + eos_lm
        tot = ac_s + lm_weight * tot_lm - ilm_weight * ilm_s
        txt = dec.sp.decode(list(ys)).strip()
        scored.append({
            "text": txt,
            "ac": round(ac_s, 4),
            "lm4g": round(tot_lm, 4),
            "ilm": round(ilm_s, 4),
            "total": round(tot, 4),
            "n_toks": len(ys),
        })
    scored.sort(key=lambda x: x["total"], reverse=True)
    # Deduplicate identical decoded strings while preserving best score
    dedup = []
    seen: set[str] = set()
    for item in scored:
        if item["text"] not in seen:
            seen.add(item["text"])
            dedup.append(item)
    return dedup[:beam_size]


def _worker_nbest(payload: dict) -> list[list[dict]]:
    asr = BemTeVi(
        model_dir=payload["model_dir"],
        variant=payload["variant"],
        threads=payload["worker_threads"],
        load_lm=True,
        tokenizer_path=payload["tokenizer_path"],
        lm_path=payload["lm_path"],
    )
    beam_size = payload["beam_size"]
    out: list[list[dict]] = []
    for w in payload["wavs"]:
        chunks = split_audio_at_pauses(w, SAMPLE_RATE, min_chunk_sec=8.0, max_chunk_sec=20.0)
        if len(chunks) == 1:
            ep, tb = asr._encode_chunk(chunks[0][2])
            out.append(decode_beam_nbest(asr, ep, tb, beam_size=beam_size, lm_weight=0.15, ilm_weight=0.10))
        else:
            # Combine per-chunk top-K beams cleanly via Cartesian beam pruning (top-K overall)
            combined = [{"text": "", "ac": 0.0, "lm4g": 0.0, "ilm": 0.0, "total": 0.0, "n_toks": 0}]
            for _, _, seg in chunks:
                ep, tb = asr._encode_chunk(seg)
                c_hyps = decode_beam_nbest(asr, ep, tb, beam_size=min(beam_size, 4), lm_weight=0.15, ilm_weight=0.10)
                nxt = []
                for a in combined:
                    for b in c_hyps:
                        txt = (a["text"] + " " + b["text"]).strip() if a["text"] else b["text"]
                        nxt.append({
                            "text": txt,
                            "ac": round(a["ac"] + b["ac"], 4),
                            "lm4g": round(a["lm4g"] + b["lm4g"], 4),
                            "ilm": round(a["ilm"] + b["ilm"], 4),
                            "total": round(a["total"] + b["total"], 4),
                            "n_toks": a["n_toks"] + b["n_toks"],
                        })
                nxt.sort(key=lambda x: x["total"], reverse=True)
                combined = nxt[:beam_size]
            out.append(combined)
    return out


def _wer_edits(ref: str, hyp: str, keep_parens: bool = False) -> tuple[int, int]:
    if keep_parens:
        ref = ref.replace("(", " ").replace(")", " ")
        hyp = hyp.replace("(", " ").replace(")", " ")
    rw = normalize_ptbr_eval(ref).split()
    hw = normalize_ptbr_eval(hyp).split()
    ops = align_words(rw, hw)
    return sum(1 for o, _, _ in ops if o != "eq"), len(rw)


def main() -> None:
    root = repo_root()
    ap = argparse.ArgumentParser(description="Extract K=8 N-best lists & exact Oracle WER ceiling (CPU-only)")
    ap.add_argument("--beam-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--worker-threads", type=int, default=2)
    ap.add_argument("--splits", nargs="+", default=["val_clean", "val_spk", "cv_test_clean", "cv_test_spk", "fleurs_test_clean", "fleurs_test_spk"])
    args = ap.parse_args()

    data_dir = root / "data"
    tok_v2 = root / "phase4" / "tokenizer" / "ptbr_truecase_1536.model"
    lm_v2 = root / "phase4" / "lm" / "ptbr_truecase_4gram_lm.bin.gz"
    mckp_dir = root / "phase4" / "ckpts_v2" / "runs" / "bemtevi_v2_98m_qat_mckp75" / "onnx_final"

    out_dir = root / "phase5" / "nbest_k8"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_map = {
        "val_clean": (data_dir / "val.jsonl", None),
        "val_spk": (data_dir / "val.jsonl", 12345),
        "cv_test_clean": (data_dir / "cv_test.jsonl", None),
        "cv_test_spk": (data_dir / "cv_test.jsonl", 12345),
        "fleurs_test_clean": (data_dir / "fleurs_test.jsonl", None),
        "fleurs_test_spk": (data_dir / "fleurs_test.jsonl", 12345),
    }

    summary_out: dict = {"beam_size": args.beam_size, "splits": {}}

    for sp_name in args.splits:
        jpath, spk_seed = split_map[sp_name]
        wavs, refs, tot_sec = load_split_waveforms(jpath, data_dir, speaker_seed=spk_seed)
        cache_p = out_dir / f"{sp_name}_mckp75_k{args.beam_size}.json"
        if cache_p.exists():
            nbests = json.loads(cache_p.read_text(encoding="utf-8"))["nbests"]
        else:
            t0 = time.perf_counter()
            k = min(args.workers, len(wavs))
            shards = [wavs[i::k] for i in range(k)]
            payloads = [
                {
                    "model_dir": str(mckp_dir),
                    "variant": "mckp75",
                    "worker_threads": args.worker_threads,
                    "tokenizer_path": str(tok_v2),
                    "lm_path": str(lm_v2),
                    "beam_size": args.beam_size,
                    "wavs": sh,
                }
                for sh in shards
            ]
            with ProcessPoolExecutor(max_workers=k) as ex:
                parts = list(ex.map(_worker_nbest, payloads))
            nbests = [[] for _ in range(len(wavs))]
            for i, p in enumerate(parts):
                nbests[i::k] = p
            wall = time.perf_counter() - t0
            cache_p.write_text(
                json.dumps({"split": sp_name, "beam_size": args.beam_size, "wall_sec": round(wall, 1), "nbests": nbests}, ensure_ascii=False),
                encoding="utf-8",
            )

        top1_hyps = [nb[0]["text"] if nb else "" for nb in nbests]
        oracle_hyps = []
        oracle_kp_hyps = []
        w_std = e1_std = eo_std = 0
        w_kp = e1_kp = eo_kp = 0
        avg_unique = float(np.mean([len(nb) for nb in nbests]))

        for ref, nb in zip(refs, nbests):
            cands = [x["text"] for x in nb] if nb else [""]
            e1, nw = _wer_edits(ref, cands[0], keep_parens=False)
            best_c = min(cands, key=lambda c: _wer_edits(ref, c, keep_parens=False)[0])
            eo, _ = _wer_edits(ref, best_c, keep_parens=False)
            oracle_hyps.append(best_c)
            w_std += nw; e1_std += e1; eo_std += eo

            e1k, nwk = _wer_edits(ref, cands[0], keep_parens=True)
            best_ck = min(cands, key=lambda c: _wer_edits(ref, c, keep_parens=True)[0])
            eok, _ = _wer_edits(ref, best_ck, keep_parens=True)
            oracle_kp_hyps.append(best_ck)
            w_kp += nwk; e1_kp += e1k; eo_kp += eok

        s1, _ = compute_v2_utterance_stats(refs, top1_hyps)
        so, _ = compute_v2_utterance_stats(refs, oracle_hyps)
        row = {
            "n_clips": len(refs),
            "avg_unique_hyps": round(avg_unique, 2),
            "top1_norm_wer": round(100.0 * e1_std / max(1, w_std), 2),
            "oracle_norm_wer": round(100.0 * eo_std / max(1, w_std), 2),
            "headroom_norm_pp": round(100.0 * (e1_std - eo_std) / max(1, w_std), 2),
            "top1_keep_parens_wer": round(100.0 * e1_kp / max(1, w_kp), 2),
            "oracle_keep_parens_wer": round(100.0 * eo_kp / max(1, w_kp), 2),
            "headroom_keep_parens_pp": round(100.0 * (e1_kp - eo_kp) / max(1, w_kp), 2),
            "top1_tc_wer": s1["tc_wer_pct"],
            "oracle_tc_wer": so["tc_wer_pct"],
        }
        summary_out["splits"][sp_name] = row
        print(
            f"  {sp_name:17s} (avgK={avg_unique:.1f}) | Std: {row['top1_norm_wer']:5.2f}% -> Oracle {row['oracle_norm_wer']:5.2f}% (-{row['headroom_norm_pp']:.2f}pp) "
            f"| Spoken(KP): {row['top1_keep_parens_wer']:5.2f}% -> Oracle {row['oracle_keep_parens_wer']:5.2f}% (-{row['headroom_keep_parens_pp']:.2f}pp) "
            f"| TC: {row['top1_tc_wer']:5.2f}% -> {row['oracle_tc_wer']:5.2f}%",
            flush=True,
        )

    out_p = root / "phase5" / "nbest_k8_oracle_summary.json"
    out_p.write_text(json.dumps(summary_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
