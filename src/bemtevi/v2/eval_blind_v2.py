"""Step 4.2 Final Blind 2,418-Clip PT-BR Benchmark (CPU ORT 1.32.0, $0.00 Local Verification).

Evaluates strictly blind test splits (never seen during training, validation, Fisher calibration, or RL):
  1. `fleurs_test_clean` (909 clips, FLEURS PT-BR test)
  2. `fleurs_test_spk`   (909 clips, unseen speaker_sim seed=12345)
  3. `cv_test_clean`     (300 clips, Common Voice 17 PT-BR test)
  4. `cv_test_spk`       (300 clips, unseen speaker_sim seed=12345)
  Total = 2,418 clips, identical waveforms across all 4 real binary CPU ORT models:
    - `v1_greedy`   : published bemtevi v1.0 (46.1 MiB W4A8 ONNX, greedy)
    - `v1_beam_lm`  : published bemtevi v1.0 + 3.23 MiB PT-BR 4-gram LM (49.3 MiB, beam=4)
    - `v2_w4a8`     : bemtevi v2 97.90M Flagship Uniform W4A8 QAT (55.23 MiB, greedy, zero LM)
    - `v2_mckp75`   : bemtevi v2 97.90M Compact {2,4,8}-Bit Exact DP MCKP QAT (43.34 MiB, greedy, zero LM)

Computes normalized lowercase WER/CER (apples-to-apples vs v1.0), true-case/punctuated WER/CER,
Punctuation F1 (overall & per-mark `. , ? !`), Case Accuracy, real Windows CPU xRT, and
10,000-resample paired cluster bootstrap p-values + 95% CIs (clustered by normalized reference text).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

from bemtevi.frontend import NumpyLogMelFrontend
from bemtevi.runtime import BemTeVi, split_audio_at_pauses
from bemtevi.v2.augment_v2 import augment_speaker_eval
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, paired_cluster_bootstrap_v2
from bemtevi.v2.run_gate41a import read_wav_fast
from bemtevi.v2.tokenizer import SAMPLE_RATE, repo_root


class V2FastORT:
    """Real binary ORT CPU runner for bemtevi v2 (configurable pause-aware chunking; raw waveforms without silence trim/dither)."""

    def __init__(
        self,
        enc_p: Path,
        dec_p: Path,
        jnt_p: Path,
        sp_p: Path,
        pred_dim: int = 384,
        threads: int = 4,
        max_chunk_sec: float = 20.0,
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.enc_sess = ort.InferenceSession(str(enc_p), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(dec_p), sess_options=opts, providers=["CPUExecutionProvider"])
        self.jnt_sess = ort.InferenceSession(str(jnt_p), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sp = spm.SentencePieceProcessor(model_file=str(sp_p))
        self.frontend = NumpyLogMelFrontend(n_mels=80)
        self.pred_dim = pred_dim
        self.max_chunk_sec = float(max_chunk_sec)
        self.bundle_mib = round((enc_p.stat().st_size + dec_p.stat().st_size + jnt_p.stat().st_size) / (1024**2), 2)

    def _decode_chunk(self, wav_chunk: np.ndarray, max_sym_per_frame: int = 5) -> str:
        if len(wav_chunk) < 400:
            wav_chunk = np.pad(wav_chunk, (0, 400 - len(wav_chunk)))
        feats, ml = self.frontend(wav_chunk)
        enc_proj, enc_lens = self.enc_sess.run(None, {"feats": feats, "mel_lens": ml})
        T_b = int(enc_lens[0])

        h = np.zeros((1, 1, self.pred_dim), dtype=np.float32)
        c = np.zeros((1, 1, self.pred_dim), dtype=np.float32)
        tok = np.zeros((1, 1), dtype=np.int64)
        pred_p, h, c = self.dec_sess.run(None, {"tok": tok, "h_in": h, "c_in": c})

        hyps: list[int] = []
        for t in range(T_b):
            e_t = enc_proj[:, t, :]
            emitted = 0
            while emitted < max_sym_per_frame:
                logits = self.jnt_sess.run(None, {"enc_frame": e_t, "pred_step": pred_p})[0]
                k = int(np.argmax(logits[0]))
                if k == 0:
                    break
                hyps.append(k)
                emitted += 1
                tok[0, 0] = k
                pred_p, h, c = self.dec_sess.run(None, {"tok": tok, "h_in": h, "c_in": c})
        return self.sp.decode(hyps).strip()

    def transcribe_array(self, wav: np.ndarray) -> str:
        chunks = split_audio_at_pauses(wav, SAMPLE_RATE, min_chunk_sec=8.0, max_chunk_sec=self.max_chunk_sec)
        parts = [self._decode_chunk(seg) for _, _, seg in chunks]
        return " ".join(p for p in parts if p).strip()


def load_split_waveforms(jsonl_path: Path, data_dir: Path, speaker_seed: int | None = None) -> tuple[list[np.ndarray], list[str], float]:
    wavs: list[np.ndarray] = []
    refs: list[str] = []
    tot_sec = 0.0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            w = read_wav_fast(str(data_dir / r["audio"]))
            if speaker_seed is not None:
                rng = np.random.default_rng(speaker_seed + idx * 7919)
                w = augment_speaker_eval(w, sr=SAMPLE_RATE, rng=rng)
            wavs.append(np.ascontiguousarray(w, dtype=np.float32))
            refs.append(r["text"])
            tot_sec += len(w) / float(SAMPLE_RATE)
    return wavs, refs, tot_sec


def main() -> None:
    root = repo_root()
    ap = argparse.ArgumentParser(description="Locked 2,418-clip blind PT-BR CPU ORT benchmark for bemtevi v2 vs v1.0")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-chunk-sec", type=float, default=20.0)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=root / "phase4" / "results_42" / "blind_2418_benchmark.json")
    args = ap.parse_args()

    data_dir = root / "data"
    tok_v2 = root / "phase4" / "tokenizer" / "ptbr_truecase_1536.model"
    w4_dir = root / "phase4" / "ckpts_v2" / "runs" / "bemtevi_v2_98m_qat_w4a8" / "onnx_final"
    mc_dir = root / "phase4" / "ckpts_v2" / "runs" / "bemtevi_v2_98m_qat_mckp75" / "onnx_final"

    print("[eval] Loading 4 real binary CPU ORT models (threads=%d)..." % args.threads, flush=True)
    v1_engine = BemTeVi(threads=args.threads, load_lm=True)
    v2_w4 = V2FastORT(w4_dir / "encoder_w4a8.onnx", w4_dir / "decoder_step_w4a8.onnx", w4_dir / "joint_out_w4a8.onnx", tok_v2, pred_dim=384, threads=args.threads, max_chunk_sec=args.max_chunk_sec)
    v2_mc = V2FastORT(mc_dir / "encoder_mckp248.onnx", mc_dir / "decoder_step_w4a8.onnx", mc_dir / "joint_out_w4a8.onnx", tok_v2, pred_dim=384, threads=args.threads, max_chunk_sec=args.max_chunk_sec)

    models = {
        "v1_greedy": {"mib": v1_engine.bundle_mib, "fn": lambda w: v1_engine.transcribe_array(w, mode="greedy")["text"]},
        "v1_beam_lm": {"mib": round(v1_engine.bundle_mib + v1_engine.lm_mib, 2), "fn": lambda w: v1_engine.transcribe_array(w, mode="beam_lm")["text"]},
        "v2_w4a8": {"mib": v2_w4.bundle_mib, "fn": v2_w4.transcribe_array},
        "v2_mckp75": {"mib": v2_mc.bundle_mib, "fn": v2_mc.transcribe_array},
    }

    splits = [
        ("fleurs_test_clean", data_dir / "fleurs_test.jsonl", None),
        ("fleurs_test_spk", data_dir / "fleurs_test.jsonl", 12345),
        ("cv_test_clean", data_dir / "cv_test.jsonl", None),
        ("cv_test_spk", data_dir / "cv_test.jsonl", 12345),
    ]

    results: dict = {
        "ort_version": ort.__version__,
        "threads": args.threads,
        "n_boot": args.n_boot,
        "model_sizes_mib": {k: v["mib"] for k, v in models.items()},
        "splits": {},
        "four_split_means": {},
        "paired_bootstraps": {},
        "sample_predictions": [],
    }
    all_utts: dict[str, dict[str, list[dict]]] = {m: {} for m in models}

    cache_dir = args.out_json.parent / "pred_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    for sp_name, jpath, spk_seed in splits:
        wavs, refs, tot_sec = load_split_waveforms(jpath, data_dir, speaker_seed=spk_seed)
        print(f"\n=== SPLIT {sp_name} ({len(wavs)} clips, {tot_sec/60.0:.1f} min) ===", flush=True)
        results["splits"][sp_name] = {"n_clips": len(wavs), "audio_sec": round(tot_sec, 2), "models": {}}

        split_hyps: dict[str, list[str]] = {}
        for m_name, m_info in models.items():
            cpath = cache_dir / f"{sp_name}_{m_name}_t{args.threads}_c{int(args.max_chunk_sec)}.json"
            if (not args.no_cache) and cpath.exists():
                cached = json.loads(cpath.read_text(encoding="utf-8"))
                hyps = cached["hyps"]
                wall = float(cached["wall_sec"])
                xrt = float(cached["xrt_cpu"])
            else:
                m_info["fn"](wavs[0])
                t0 = time.perf_counter()
                hyps = [m_info["fn"](w) for w in wavs]
                wall = time.perf_counter() - t0
                xrt = round(tot_sec / max(1e-6, wall), 1)
                cpath.write_text(
                    json.dumps(
                        {"hyps": hyps, "wall_sec": round(wall, 2), "xrt_cpu": xrt, "threads": args.threads, "max_chunk_sec": args.max_chunk_sec},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            summary, utts = compute_v2_utterance_stats(refs, hyps)
            summary["xrt_cpu"] = xrt
            summary["wall_sec"] = round(wall, 2)
            summary["bundle_mib"] = m_info["mib"]
            results["splits"][sp_name]["models"][m_name] = summary
            all_utts[m_name][sp_name] = utts
            split_hyps[m_name] = hyps
            print(
                f"  {m_name:12s} ({m_info['mib']:5.2f} MiB) | {xrt:5.1f}x RT | "
                f"normWER={summary['norm_wer_pct']:5.2f}% normCER={summary['norm_cer_pct']:4.2f}% | "
                f"tcWER={summary['tc_wer_pct']:5.2f}% punctF1={summary['punct_f1_pct']:5.2f}% case={summary['case_acc_pct']:5.2f}%",
                flush=True,
            )

        if sp_name == "fleurs_test_clean":
            for i in range(min(12, len(refs))):
                results["sample_predictions"].append({
                    "idx": i,
                    "ref": refs[i],
                    "v1_beam_lm": split_hyps["v1_beam_lm"][i],
                    "v2_w4a8": split_hyps["v2_w4a8"][i],
                    "v2_mckp75": split_hyps["v2_mckp75"][i],
                })

    # 4-split means
    sp_names = [s[0] for s in splits]
    print("\n=== 4-SPLIT MEANS (2,418 CLIPS TOTAL) ===", flush=True)
    for m_name in models:
        ms = [results["splits"][sn]["models"][m_name] for sn in sp_names]
        mean_rec = {
            "bundle_mib": models[m_name]["mib"],
            "norm_wer_pct": round(float(np.mean([x["norm_wer_pct"] for x in ms])), 2),
            "norm_cer_pct": round(float(np.mean([x["norm_cer_pct"] for x in ms])), 2),
            "tc_wer_pct": round(float(np.mean([x["tc_wer_pct"] for x in ms])), 2),
            "punct_f1_pct": round(float(np.mean([x["punct_f1_pct"] for x in ms])), 2),
            "case_acc_pct": round(float(np.mean([x["case_acc_pct"] for x in ms])), 2),
            "xrt_cpu": round(float(np.mean([x["xrt_cpu"] for x in ms])), 1),
        }
        results["four_split_means"][m_name] = mean_rec
        print(
            f"  {m_name:12s} ({mean_rec['bundle_mib']:5.2f} MiB) | {mean_rec['xrt_cpu']:5.1f}x RT | "
            f"4-mean normWER={mean_rec['norm_wer_pct']:5.2f}% | tcWER={mean_rec['tc_wer_pct']:5.2f}% | "
            f"punctF1={mean_rec['punct_f1_pct']:5.2f}% | case={mean_rec['case_acc_pct']:5.2f}%",
            flush=True,
        )

    # 10,000-resample paired cluster bootstraps per split + pooled 2,418 clips (diff = treat - base; negative = improvement!)
    pairs = [
        ("v2_w4a8_vs_v1_greedy", "v1_greedy", "v2_w4a8"),
        ("v2_w4a8_vs_v1_beam_lm", "v1_beam_lm", "v2_w4a8"),
        ("v2_mckp75_vs_v1_greedy", "v1_greedy", "v2_mckp75"),
        ("v2_mckp75_vs_v1_beam_lm", "v1_beam_lm", "v2_mckp75"),
        ("v2_mckp75_vs_v2_w4a8", "v2_w4a8", "v2_mckp75"),
    ]
    print("\n=== PAIRED CLUSTER BOOTSTRAPS (10,000 RESAMPLES, B - A) ===", flush=True)
    for pname, m_base, m_treat in pairs:
        results["paired_bootstraps"][pname] = {}
        for sn in sp_names:
            bt_w = paired_cluster_bootstrap_v2(all_utts[m_base][sn], all_utts[m_treat][sn], metric="wer", n_boot=args.n_boot, seed=42)
            bt_tc = paired_cluster_bootstrap_v2(all_utts[m_base][sn], all_utts[m_treat][sn], metric="tc_wer", n_boot=args.n_boot, seed=42)
            results["paired_bootstraps"][pname][sn] = {"norm_wer": bt_w, "tc_wer": bt_tc}
            print(
                f"  {pname:24s} | {sn:18s} | d_normWER={bt_w['diff_b_minus_a']:+6.2f} pp "
                f"CI=[{bt_w['ci95_lo']:+.2f}, {bt_w['ci95_hi']:+.2f}] p={bt_w['p_value_two_sided']:.4g} | "
                f"d_tcWER={bt_tc['diff_b_minus_a']:+6.2f} pp p={bt_tc['p_value_two_sided']:.4g}",
                flush=True,
            )
        pooled_base = [u for sn in sp_names for u in all_utts[m_base][sn]]
        pooled_treat = [u for sn in sp_names for u in all_utts[m_treat][sn]]
        bt_pw = paired_cluster_bootstrap_v2(pooled_base, pooled_treat, metric="wer", n_boot=args.n_boot, seed=42)
        bt_ptc = paired_cluster_bootstrap_v2(pooled_base, pooled_treat, metric="tc_wer", n_boot=args.n_boot, seed=42)
        results["paired_bootstraps"][pname]["pooled_2418"] = {"norm_wer": bt_pw, "tc_wer": bt_ptc}
        print(
            f"  {pname:24s} | {'pooled_2418':18s} | d_normWER={bt_pw['diff_b_minus_a']:+6.2f} pp "
            f"CI=[{bt_pw['ci95_lo']:+.2f}, {bt_pw['ci95_hi']:+.2f}] p={bt_pw['p_value_two_sided']:.4g} | "
            f"d_tcWER={bt_ptc['diff_b_minus_a']:+6.2f} pp p={bt_ptc['p_value_two_sided']:.4g}",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved blind 2,418-clip benchmark -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
