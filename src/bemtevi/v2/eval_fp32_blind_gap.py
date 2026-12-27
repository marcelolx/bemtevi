"""Phase 5 — Gate 5B.2b ($0.00 CPU-Only): Exact FP32 vs W4A8 vs MCKP75 Blind Quantization Gap Audit.

Evaluates the saved FP32 folded checkpoint (`stage3_rl.pt`, 373 MiB, exact pre-QAT teacher!)
strictly on CPU (0 GPU VRAM, `torch.set_num_threads(4)`) against the exact blind splits
(`cv_test_clean`, `cv_test_spk`, `fleurs_test_clean`) to quantify to 0.01 pp how much blind WER
is lost to QAT/MCKP compression (`373 MiB -> 55.23 MiB W4A8 -> 43.35 MiB MCKP75`) vs
model/data capacity!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from bemtevi.frontend import NumpyLogMelFrontend
from bemtevi.runtime import SAMPLE_RATE, split_audio_at_pauses
from bemtevi.v2.eval_blind_v2 import load_split_waveforms
from bemtevi.v2.mckp_onnx import V2DecoderStepONNX, V2EncoderONNX, V2JointOutONNX
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, paired_cluster_bootstrap_v2
from bemtevi.v2.model_v2 import FastConformerV2ASR, V2Config
from bemtevi.v2.tokenizer import repo_root


def load_fp32_folded_modules(ckpt_path: Path):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = V2Config(**ck["cfg"])
    model = FastConformerV2ASR(cfg).eval()
    model.load_state_dict(ck.get("state_dict") or ck.get("model"), strict=True)
    folded = model.fold_v2_for_export(half_width=31).eval()
    enc = V2EncoderONNX(folded).eval()
    dec = V2DecoderStepONNX(folded, fp16_embed=False).eval()
    jnt = V2JointOutONNX(folded).eval()
    return cfg, enc, dec, jnt


@torch.no_grad()
def greedy_decode_fp32(
    cfg: V2Config,
    enc: V2EncoderONNX,
    dec: V2DecoderStepONNX,
    jnt: V2JointOutONNX,
    frontend: NumpyLogMelFrontend,
    sp: spm.SentencePieceProcessor,
    wav: np.ndarray,
    max_sym_per_frame: int = 5,
) -> str:
    chunks = split_audio_at_pauses(wav, SAMPLE_RATE, min_chunk_sec=8.0, max_chunk_sec=20.0)
    parts: list[str] = []
    for _, _, seg in chunks:
        if len(seg) < 400:
            seg = np.pad(seg, (0, 400 - len(seg)))
        feats, ml = frontend(seg)
        enc_proj, enc_lens = enc(torch.from_numpy(feats), torch.from_numpy(ml))
        T_b = int(enc_lens[0].item())

        h = torch.zeros(1, 1, cfg.pred_dim, dtype=torch.float32)
        c = torch.zeros(1, 1, cfg.pred_dim, dtype=torch.float32)
        tok = torch.zeros(1, 1, dtype=torch.long)
        pred_p, h, c = dec(tok, h, c)

        hyps: list[int] = []
        for t in range(T_b):
            e_t = enc_proj[:, t, :]
            emitted = 0
            while emitted < max_sym_per_frame:
                logits = jnt(e_t, pred_p)
                k = int(torch.argmax(logits[0]).item())
                if k == 0:
                    break
                hyps.append(k)
                emitted += 1
                tok[0, 0] = k
                pred_p, h, c = dec(tok, h, c)
        txt = sp.decode(hyps).strip()
        if txt:
            parts.append(txt)
    return " ".join(parts).strip()


def main() -> None:
    root = repo_root()
    ap = argparse.ArgumentParser(description="CPU-only FP32 vs W4A8 vs MCKP75 blind quantization gap audit")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--splits", nargs="+", default=["cv_test_clean", "cv_test_spk", "fleurs_test_clean"])
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    data_dir = root / "data"
    tok_v2 = root / "phase4" / "tokenizer" / "ptbr_truecase_1536.model"
    sp = spm.SentencePieceProcessor(model_file=str(tok_v2))
    frontend = NumpyLogMelFrontend(n_mels=80)

    ckpt_p = root / "phase4" / "ckpts_v2" / "runs" / "bemtevi_v2_98m_stage3_rl" / "stage3_rl.pt"
    print(f"[fp32_gap] Loading {ckpt_p.name} on CPU ({args.threads} threads, 0 GPU VRAM)...", flush=True)
    cfg, enc, dec, jnt = load_fp32_folded_modules(ckpt_p)

    split_map = {
        "val_clean": (data_dir / "val.jsonl", None),
        "cv_test_clean": (data_dir / "cv_test.jsonl", None),
        "cv_test_spk": (data_dir / "cv_test.jsonl", 12345),
        "fleurs_test_clean": (data_dir / "fleurs_test.jsonl", None),
    }

    cache_dir = root / "phase4" / "results_42" / "pred_cache"
    out_data: dict = {"checkpoint": str(ckpt_p.name), "threads": args.threads, "splits": {}}

    for sp_name in args.splits:
        jpath, spk_seed = split_map[sp_name]
        wavs, refs, tot_sec = load_split_waveforms(jpath, data_dir, speaker_seed=spk_seed)
        t0 = time.perf_counter()
        hyps_fp32 = [greedy_decode_fp32(cfg, enc, dec, jnt, frontend, sp, w) for w in wavs]
        wall = time.perf_counter() - t0
        xrt = round(tot_sec / max(1e-6, wall), 2)
        s_fp32, u_fp32 = compute_v2_utterance_stats(refs, hyps_fp32)
        s_fp32["xrt_cpu"] = xrt
        s_fp32["wall_sec"] = round(wall, 1)

        row = {"fp32_greedy": s_fp32, "bootstraps_vs_fp32": {}}
        print(
            f"  {sp_name:17s} | FP32 (373 MiB, {xrt:4.1f}x RT): norm={s_fp32['norm_wer_pct']:5.2f}% CER={s_fp32['norm_cer_pct']:4.2f}% tc={s_fp32['tc_wer_pct']:5.2f}% pF1={s_fp32['punct_f1_pct']:5.2f}%",
            flush=True,
        )

        for qname, tag in [("w4a8_greedy", "v2_w4a8"), ("mckp75_greedy", "v2_mckp75")]:
            cp = cache_dir / f"{sp_name}_{tag}.json"
            if cp.exists():
                hyps_q = json.loads(cp.read_text(encoding="utf-8"))["hyps"]
                s_q, u_q = compute_v2_utterance_stats(refs, hyps_q)
                b_norm = paired_cluster_bootstrap_v2(u_fp32, u_q, metric="wer", n_boot=10000, seed=42)
                b_tc = paired_cluster_bootstrap_v2(u_fp32, u_q, metric="tc_wer", n_boot=10000, seed=42)
                row[qname] = s_q
                row["bootstraps_vs_fp32"][qname] = {"wer": b_norm, "tc_wer": b_tc}
                print(
                    f"    vs {qname:14s}: norm={s_q['norm_wer_pct']:5.2f}% (delta={b_norm['diff_b_minus_a']:+5.2f}pp, p={b_norm['p_value_two_sided']:.4f}) "
                    f"| tc={s_q['tc_wer_pct']:5.2f}% (delta={b_tc['diff_b_minus_a']:+5.2f}pp, p={b_tc['p_value_two_sided']:.4f})",
                    flush=True,
                )
        out_data["splits"][sp_name] = row

    out_p = root / "phase5" / "fp32_vs_qat_blind_gap.json"
    out_p.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
