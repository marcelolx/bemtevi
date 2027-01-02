"""Phase 6 — Gate 6D Track 6D.2 Orchestrator: Export `bemtevi v3` Stateless `HAINAN-TDT`
to REAL Binary ONNX Runtime `MatMulNBits` W4A8 (`block_size=128, accuracy_level=4`),
Verify Exact Tensor Parity vs PyTorch Fake-Quant, Run Fresh Zero-PyTorch Subprocess
(`"torch" not in sys.modules`) for CPU Latency (`1T`/`4T`), 3-Split Parity, Stateless TDT
Beam-4 + 4-Gram LM + Zero-Encoder ILM, & Rollback-Safe Hotword Prefix Trie (`M=50/200`)!

Strictly on `val_clean`, `val_spk`, and `dev_multidomain` — ZERO blind test access!
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

from bemtevi.v2.error_autopsy import align_words
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, paired_cluster_bootstrap_v2
from bemtevi.v2.phase5_5d_models import V3Config
from bemtevi.v2.phase5_5w_track2a_trie import (
    build_domain_lexicon,
    build_train_vocab_and_distractor_pool,
    build_unrelated_lexicon,
    compute_proper_noun_stats,
)
from bemtevi.v2.phase6_6c_stateless_hainan import FastConformerV3StatelessHainanASR
from bemtevi.v2.phase6_6d_ebranchformer import FastConformerV3EBranchformerASR
from bemtevi.v2.run_gate41a import verify_prereg_sha256
from bemtevi.v2.text_norm import normalize_ptbr_eval
from bemtevi.v2.tokenizer import repo_root


# ---------------------------------------------------------------------------
# 1. Exact ONNX Export Wrappers for bemtevi v3 Stateless HAINAN-TDT (+ SC-CTC)
# ---------------------------------------------------------------------------

class V3StatelessEncoderONNX(nn.Module):
    """Folded `4x 40ms` encoder + 8 blocks (FastConformerV3 or E-Branchformer) + `SC-CTC` `{2,5}` + `enc_proj`."""

    def __init__(self, folded: FastConformerV3StatelessHainanASR) -> None:
        super().__init__()
        self.stem = folded.stem
        self.blocks = folded.blocks
        self.sc_layers = tuple(int(x) for x in folded.sc_layers)
        self.sc_norms = folded.sc_norms
        self.sc_projs = folded.sc_projs
        self.ctc_head = folded.ctc_head
        self.enc_norm = folded.enc_norm
        self.enc_proj = folded.joint_net.enc_proj

    def forward(self, feats: torch.Tensor, mel_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        T_mel = feats.size(1)
        mel_mask = (torch.arange(T_mel, device=feats.device).unsqueeze(0) < mel_lens.unsqueeze(1)).unsqueeze(-1).to(feats.dtype)
        feats = feats * mel_mask

        x, enc_lens = self.stem(feats, mel_lens)
        T = x.size(1)
        valid_mask = torch.arange(T, device=x.device).unsqueeze(0) < enc_lens.unsqueeze(1)
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)

        for l_idx, blk in enumerate(self.blocks):
            x = blk(x, valid_mask)
            if l_idx in self.sc_layers:
                key = str(l_idx)
                logits_l = self.ctc_head(self.sc_norms[key](x))
                probs_l = F.softmax(logits_l, dim=-1)
                x = (x + self.sc_projs[key](probs_l)) * mask_f

        x = self.enc_norm(x) * mask_f
        return self.enc_proj(x), enc_lens


class V3StatelessPredictorONNX(nn.Module):
    """Exact single-step Stateless `Conv1d(k=2)` predictor (`tok_pair: [1, 2]`) -> `pred_proj` `(1, 256)`.

    Uses FP16 embedding table + 3D `pw_proj` / `pred_proj` so ORT `MatMulNBitsQuantizer` quantizes
    BOTH `pw_proj (384->384)` and `pred_proj (384->256)` to native W4A8 `MatMulNBits`!
    """

    def __init__(self, folded: FastConformerV3StatelessHainanASR, fp16_embed: bool = True) -> None:
        super().__init__()
        w_emb = folded.pred_net.embed.weight.detach().clone()
        self.register_buffer("embed_w", w_emb.half() if fp16_embed else w_emb.float())
        w_dw = folded.pred_net.dw_conv.weight.detach().clone()[:, 0, :]  # (D, 2)
        self.register_buffer("dw_w0", w_dw[:, 0].view(1, 1, -1).contiguous())
        self.register_buffer("dw_w1", w_dw[:, 1].view(1, 1, -1).contiguous())
        self.pw_proj = folded.pred_net.pw_proj
        self.norm = folded.pred_net.norm
        self.pred_proj = folded.joint_net.pred_proj

    def forward(self, tok_pair: torch.Tensor) -> torch.Tensor:
        e = F.embedding(tok_pair, self.embed_w).float()  # (1, 2, D)
        c = e[:, 0:1, :] * self.dw_w0 + e[:, 1:2, :] * self.dw_w1  # (1, 1, D) -> keeps 3D MatMul!
        h = F.silu(self.norm(self.pw_proj(c)))
        return self.pred_proj(h)[:, 0, :]  # (1, joint_dim)


class V3TDTJointONNX(nn.Module):
    """Exact TDT joint output projection (`enc_frame`, `pred_step`) -> `logits (1, V + n_dur)`."""

    def __init__(self, folded: FastConformerV3StatelessHainanASR) -> None:
        super().__init__()
        self.out_proj = folded.joint_net.out_proj

    def forward(self, enc_frame: torch.Tensor, pred_step: torch.Tensor) -> torch.Tensor:
        h = F.silu(enc_frame + pred_step).unsqueeze(1)  # 3D -> native MatMul -> MatMulNBits!
        return self.out_proj(h)[:, 0, :]


def _quantize_uniform_w4a8(fp32_path: Path, out_path: Path) -> dict:
    logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)
    q = MatMulNBitsQuantizer(
        model=str(fp32_path),
        bits=4,
        block_size=128,
        is_symmetric=True,
        accuracy_level=4,
    )
    q.process()
    q.model.topological_sort()
    q.model.save_model_to_file(str(out_path), use_external_data_format=False)

    mp = onnx.load(str(out_path))
    n_nbits = 0
    n_fp32_matmul = 0
    for node in mp.graph.node:
        if node.op_type == "MatMulNBits":
            attrs = {a.name: a.i for a in node.attribute}
            assert int(attrs["bits"]) == 4
            assert int(attrs["block_size"]) == 128
            assert int(attrs["accuracy_level"]) == 4
            n_nbits += 1
        elif node.op_type in ("MatMul", "Gemm"):
            # Count any remaining non-attention constant-weight matmuls
            n_fp32_matmul += 1
    return {
        "n_matmul_nbits_nodes": n_nbits,
        "n_remaining_matmul_gemm_nodes": n_fp32_matmul,
        "size_bytes": int(out_path.stat().st_size),
        "size_mib": round(out_path.stat().st_size / (1024**2), 3),
    }


def export_v3_stateless_w4a8_onnx(
    model: FastConformerV3StatelessHainanASR,
    out_dir: Path,
    half_width: int = 62,
) -> dict:
    """Fold STU -> `k=125`, export FP32 ONNX graphs, quantize to ORT `MatMulNBits` W4A8, and verify tensor parity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    folded = model.fold_v3_for_export(half_width=half_width).cpu().eval()
    cfg = folded.cfg

    enc_mod = V3StatelessEncoderONNX(folded).eval()
    pred_mod = V3StatelessPredictorONNX(folded, fp16_embed=True).eval()
    jnt_mod = V3TDTJointONNX(folded).eval()

    enc_fp32 = out_dir / "encoder_v3_fp32.onnx"
    pred_fp32 = out_dir / "predictor_v3_stateless_fp32.onnx"
    jnt_fp32 = out_dir / "joint_v3_tdt_fp32.onnx"

    enc_w4 = out_dir / "encoder_v3_w4a8.onnx"
    pred_w4 = out_dir / "predictor_v3_stateless_w4a8.onnx"
    jnt_w4 = out_dir / "joint_v3_tdt_w4a8.onnx"

    torch.onnx.export(
        enc_mod,
        (torch.randn(1, 200, cfg.n_mels), torch.tensor([200], dtype=torch.long)),
        str(enc_fp32),
        input_names=["feats", "mel_lens"],
        output_names=["enc_proj", "enc_lens"],
        dynamic_shapes={
            "feats": {0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC},
            "mel_lens": {0: torch.export.Dim.DYNAMIC},
        },
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    torch.onnx.export(
        pred_mod,
        (torch.zeros((1, 2), dtype=torch.long),),
        str(pred_fp32),
        input_names=["tok_pair"],
        output_names=["pred_proj"],
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    torch.onnx.export(
        jnt_mod,
        (torch.randn(1, cfg.joint_dim), torch.randn(1, cfg.joint_dim)),
        str(jnt_fp32),
        input_names=["enc_frame", "pred_step"],
        output_names=["logits"],
        opset_version=18,
        dynamo=True,
        external_data=False,
    )

    enc_meta = _quantize_uniform_w4a8(enc_fp32, enc_w4)
    pred_meta = _quantize_uniform_w4a8(pred_fp32, pred_w4)
    jnt_meta = _quantize_uniform_w4a8(jnt_fp32, jnt_w4)

    # Verify tensor parity: Real ORT CPU `MatMulNBits` vs PyTorch `QATLinear` fake-quant W4A8!
    torch.manual_seed(2026)
    probe_feats = torch.randn(1, 240, cfg.n_mels)
    probe_ml = torch.tensor([240], dtype=torch.long)
    probe_pair = torch.tensor([[17, 42]], dtype=torch.long)

    folded.set_qat(True, default_bits=4, int4_engram=False)
    with torch.no_grad():
        e_pt, l_pt, _ = folded.encode_from_feats(probe_feats, probe_ml)
        ep_pt = folded.joint_net.enc_proj(e_pt).numpy()
        ph_pt = folded.pred_net.forward_step(17, 42, device=torch.device("cpu"))
        pp_pt = folded.joint_net.pred_proj(ph_pt).numpy()
        j_pt = folded.joint_net.out_proj(F.silu(torch.from_numpy(ep_pt[:, 0, :]) + torch.from_numpy(pp_pt))).numpy()
    folded.set_qat(False, int4_engram=False)

    s_enc = ort.InferenceSession(str(enc_w4), providers=["CPUExecutionProvider"])
    s_pred = ort.InferenceSession(str(pred_w4), providers=["CPUExecutionProvider"])
    s_jnt = ort.InferenceSession(str(jnt_w4), providers=["CPUExecutionProvider"])

    ep_ort, l_ort = s_enc.run(None, {"feats": probe_feats.numpy(), "mel_lens": probe_ml.numpy()})
    pp_ort = s_pred.run(None, {"tok_pair": probe_pair.numpy()})[0]
    j_ort = s_jnt.run(None, {"enc_frame": ep_pt[:, 0, :], "pred_step": pp_pt})[0]

    assert int(l_ort[0]) == int(l_pt[0])
    assert np.isfinite(ep_ort).all() and np.isfinite(pp_ort).all() and np.isfinite(j_ort).all()

    enc_max_diff = float(np.max(np.abs(ep_ort - ep_pt)))
    enc_mean_diff = float(np.mean(np.abs(ep_ort - ep_pt)))
    pred_max_diff = float(np.max(np.abs(pp_ort - pp_pt)))
    jnt_max_diff = float(np.max(np.abs(j_ort - j_pt)))

    fp32_bytes = enc_fp32.stat().st_size + pred_fp32.stat().st_size + jnt_fp32.stat().st_size
    w4_bytes = enc_meta["size_bytes"] + pred_meta["size_bytes"] + jnt_meta["size_bytes"]

    # Remove intermediate FP32 .onnx files right after quantization to keep disk tidy
    for p in (enc_fp32, pred_fp32, jnt_fp32):
        if p.exists():
            p.unlink()

    return {
        "paths": {
            "encoder": str(enc_w4),
            "predictor": str(pred_w4),
            "joint": str(jnt_w4),
        },
        "components": {
            "encoder_v3_w4a8": enc_meta,
            "predictor_v3_stateless_w4a8": pred_meta,
            "joint_v3_tdt_w4a8": jnt_meta,
        },
        "fp32_total_mib": round(fp32_bytes / (1024**2), 3),
        "w4a8_total_bytes": int(w4_bytes),
        "w4a8_total_mib": round(w4_bytes / (1024**2), 3),
        "tensor_parity_vs_pytorch_fakequant": {
            "encoder_max_abs_diff": round(enc_max_diff, 6),
            "encoder_mean_abs_diff": round(enc_mean_diff, 6),
            "predictor_max_abs_diff": round(pred_max_diff, 6),
            "joint_max_abs_diff": round(jnt_max_diff, 6),
        },
    }


def compute_nontarget_word_stats(
    refs: list[str],
    hyps: list[str],
    target_norm_set: set[str],
) -> tuple[dict, list[dict]]:
    """Compute WER strictly on NON-TARGET words in `refs` (measures collateral drift on non-hotwords!)."""
    nt_words = 0
    nt_errs = 0
    utts: list[dict] = []
    for ref_raw, hyp_raw in zip(refs, hyps):
        r_norm = normalize_ptbr_eval(ref_raw)
        h_norm = normalize_ptbr_eval(hyp_raw)
        ops = align_words(r_norm.split(), h_norm.split())
        uw = ue = 0
        for op, r_tok, _ in ops:
            if r_tok is None:
                continue
            if r_tok not in target_norm_set:
                uw += 1
                if op != "eq":
                    ue += 1
        nt_words += uw
        nt_errs += ue
        utts.append({
            "ref_norm": r_norm,
            "words": uw,
            "w_edits": ue,
            "ref_words": uw,
            "word_errs": ue,
        })
    return {
        "nontarget_words": nt_words,
        "nontarget_errs": nt_errs,
        "nontarget_wer_pct": round(100.0 * nt_errs / max(1, nt_words), 2),
    }, utts


def load_v3_checkpoint(ckpt_path: Path) -> tuple[FastConformerV3StatelessHainanASR, str]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arm = str(ck["arm"])
    cfg = V3Config(**ck["cfg"])
    if arm == "6d_ebranchformer":
        model: FastConformerV3StatelessHainanASR = FastConformerV3EBranchformerASR(cfg).eval()
    else:
        model = FastConformerV3StatelessHainanASR(cfg).eval()
    model.load_state_dict(ck["state_dict"], strict=True)
    return model, arm


def write_json_gz(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
    with gzip.open(path, "wb", compresslevel=6) as f:
        f.write(raw)


def select_best_s42_checkpoint(root: Path, summary_6d1: dict) -> tuple[str, Path]:
    """Apply pre-registered Track 6D.2 checkpoint selection rule from Track 6D.1 summary."""
    verdicts = summary_6d1["verdicts"]
    utts_dir = root / "phase6" / "results_6d" / "utts"
    candidates = ["6d_bpedrop_sdistill", "6d_ebranchformer"]

    def _s42_w4_pooled_wer(arm: str) -> float:
        u_map = json.loads(
            gzip.decompress((utts_dir / f"{arm}_s42_w4a8_utts.json.gz").read_bytes()).decode("utf-8")
        )
        tot_e = sum(int(u["w_edits"]) for sp in ("val_clean", "val_spk", "dev_multidomain") for u in u_map[sp])
        tot_w = sum(int(u["words"]) for sp in ("val_clean", "val_spk", "dev_multidomain") for u in u_map[sp])
        return 100.0 * tot_e / max(1, tot_w)

    rank_map = {"PROMOTE": 2, "CONDITIONAL": 1, "DROP": 0}
    v_map = {
        "6d_ebranchformer": verdicts["H6D_1a_ebranchformer"]["verdict"],
        "6d_bpedrop_sdistill": verdicts["H6D_1b_bpedrop_sdistill"]["verdict"],
    }
    best_arm = sorted(candidates, key=lambda a: (-rank_map[v_map[a]], _s42_w4_pooled_wer(a)))[0]
    ckpt_p = root / "phase6" / "runs" / "gate6d" / f"{best_arm}_s42" / "final_ema.pt"
    assert ckpt_p.exists(), f"Selected checkpoint missing: {ckpt_p}"
    return best_arm, ckpt_p


def run_track6d2(ckpt_path: Path | None = None, reuse_raw: bool = False) -> dict:
    root = repo_root()
    prereg, prereg_sha = verify_prereg_sha256(
        root / "phase6" / "gate6d_prereg.json",
        root / "phase6" / "gate6d_prereg.sha256",
    )
    print(f"[PREREG LOCKED] gate6d_prereg.json SHA-256 = {prereg_sha}", flush=True)

    res_dir = root / "phase6" / "results_6d"
    utts_dir = res_dir / "utts"
    summary_6d1 = json.loads((res_dir / "track6d1_summary.json").read_text(encoding="utf-8"))

    if ckpt_path is None:
        sel_arm, ckpt_path = select_best_s42_checkpoint(root, summary_6d1)
    else:
        sel_arm = ckpt_path.parent.name.rsplit("_s", 1)[0]

    sel_run_id = f"{sel_arm}_s42"
    print(f"\n=== Track 6D.2 Selected Checkpoint: {sel_run_id} -> {ckpt_path} ===", flush=True)

    p1 = prereg["track_6d1"]
    p2 = prereg["track_6d2"]
    hw_fold = int(p2["onnx_export"]["fold_half_width_40ms"])
    onnx_dir = root / "phase6" / "runs" / "gate6d" / "onnx_6d2"
    export_meta_file = onnx_dir / "export_meta_6d2.json"

    # 1. Export real binary ORT MatMulNBits W4A8 bundle
    if reuse_raw and export_meta_file.exists():
        export_meta = json.loads(export_meta_file.read_text(encoding="utf-8"))
        arm_loaded = sel_arm
    else:
        model, arm_loaded = load_v3_checkpoint(ckpt_path)
        export_meta = export_v3_stateless_w4a8_onnx(model, onnx_dir, half_width=hw_fold)
        export_meta_file.write_text(json.dumps(export_meta, indent=2, allow_nan=False), encoding="utf-8")
        del model
    print(
        f"[ONNX W4A8 EXPORTED] total={export_meta['w4a8_total_mib']:.3f} MiB "
        f"(enc={export_meta['components']['encoder_v3_w4a8']['size_mib']:.3f}, "
        f"pred={export_meta['components']['predictor_v3_stateless_w4a8']['size_mib']:.3f}, "
        f"joint={export_meta['components']['joint_v3_tdt_w4a8']['size_mib']:.3f}) | "
        f"tensor parity={export_meta['tensor_parity_vs_pytorch_fakequant']}",
        flush=True,
    )

    # 2. Build val_clean hotword lexicons (M=50, M=200) & strictly zero-overlap unrelated M=200
    # Strictly zero blind test access — ONLY scan val_clean & train_v5_clean.jsonl!
    val_clean_p = root / p1["datasets"]["val_clean_jsonl"]
    vc_refs = [json.loads(l)["text"] for l in val_clean_p.open(encoding="utf-8") if l.strip()]
    train_vocab, distractor_pool, excluded_words = build_train_vocab_and_distractor_pool(
        root, [val_clean_p]
    )
    hw_cfg = p2["hotword_trie_config"]
    d_seed = int(hw_cfg["distractor_seed"])
    lex_m50, tgt_norms_m50, n_tgt_50 = build_domain_lexicon(
        vc_refs, train_vocab, distractor_pool, M=50, max_targets=int(hw_cfg["max_targets_by_M"]["50"]), seed=d_seed
    )
    lex_m200, tgt_norms_m200, n_tgt_200 = build_domain_lexicon(
        vc_refs, train_vocab, distractor_pool, M=200, max_targets=int(hw_cfg["max_targets_by_M"]["200"]), seed=d_seed
    )
    lex_unrel_m200 = build_unrelated_lexicon(
        distractor_pool, excluded_words, M=int(hw_cfg["unrelated_drift_lexicon_M"]), seed=d_seed + 7
    )
    print(
        f"[LEXICONS] val_clean pos_M50 ({n_tgt_50} targets + {len(lex_m50)-n_tgt_50} distractors), "
        f"pos_M200 ({n_tgt_200} targets + {len(lex_m200)-n_tgt_200} distractors), "
        f"unrelated_M200 ({len(lex_unrel_m200)} zero-overlap)",
        flush=True,
    )

    # 3. Launch FRESH zero-PyTorch subprocess for ALL ORT inference & timing!
    job_file = onnx_dir / "ort_job_6d2.json"
    raw_out_file = onnx_dir / "ort_raw_output_6d2.json"
    if not (reuse_raw and raw_out_file.exists()):
        job_payload = {
            "mode": "full_track6d2_eval",
            "enc_path": export_meta["paths"]["encoder"],
            "pred_path": export_meta["paths"]["predictor"],
            "jnt_path": export_meta["paths"]["joint"],
            "sp_path": str(root / p2["assets"]["tokenizer"]),
            "lm_path": str(root / p2["assets"]["lm_4gram"]),
            "data_root": str(root / "data"),
            "threads_tested": p2["cpu_latency_bench"]["threads_tested"],
            "lat_n_clips": p2["cpu_latency_bench"]["n_clips"],
            "lat_warmup_clips": p2["cpu_latency_bench"]["warmup_clips"],
            "splits": {
                "val_clean": {"jsonl": str(root / p1["datasets"]["val_clean_jsonl"]), "speaker_seed": None},
                "val_spk": {"jsonl": str(root / p1["datasets"]["val_spk_jsonl"]), "speaker_seed": int(p1["datasets"]["val_spk_seed"])},
                "dev_multidomain": {"jsonl": str(root / p1["datasets"]["dev_multidomain_jsonl"]), "speaker_seed": None},
            },
            "tdt_beam_lm_config": p2["tdt_beam_lm_config"],
            "hotword_trie_config": hw_cfg,
            "hotword_lexicons": {
                "pos_M50": lex_m50,
                "pos_M200": lex_m200,
                "unrelated_M200": lex_unrel_m200,
            },
            "output_json": str(raw_out_file),
        }
        job_file.write_text(json.dumps(job_payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")

        print("\n=== Launching Fresh Zero-PyTorch ONNX Runtime Subprocess ===", flush=True)
        subprocess.run(
            [sys.executable, "-m", "bemtevi.v2.phase6_6d_ort_runtime", "--job-json", str(job_file)],
            check=True,
        )
    ort_raw = json.loads(raw_out_file.read_text(encoding="utf-8"))
    assert ort_raw["torch_in_sys_modules"] is False, "Zero-PyTorch invariant violated!"

    # 4. Compute exact metrics & 10,000-resample paired cluster bootstraps (seed=2026)
    n_boot = int(p2["bootstrap_resamples"])
    b_seed = int(p2["bootstrap_seed"])
    splits = ("val_clean", "val_spk", "dev_multidomain")

    # Load matching PyTorch fake-quant W4A8 s42 utterances from Track 6D.1!
    pt_w4_utts = json.loads(
        gzip.decompress((utts_dir / f"{sel_run_id}_w4a8_utts.json.gz").read_bytes()).decode("utf-8")
    )

    # Track 6D.1 DataLoader evaluates in ascending audio-duration order (DurationBucketBatchSampler shuffle=False).
    # Compute exact duration-sort permutation per split so ORT & PyTorch utterance lists align 1-to-1!
    from bemtevi.v2.tokenizer import wav_nframes

    split_jsonls = {
        "val_clean": root / p1["datasets"]["val_clean_jsonl"],
        "val_spk": root / p1["datasets"]["val_spk_jsonl"],
        "dev_multidomain": root / p1["datasets"]["dev_multidomain_jsonl"],
    }
    data_dir = root / "data"

    ort_greedy_eval, ort_greedy_utts = {}, {}
    ort_beam_eval, ort_beam_utts = {}, {}
    vc_beam_utts_jsonl_order: list[dict] = []

    for sp_name in splits:
        rows_sp = [json.loads(l) for l in split_jsonls[sp_name].open(encoding="utf-8") if l.strip()]
        lens_sp = [int(r["nframes"]) if "nframes" in r else wav_nframes(data_dir / r["audio"]) for r in rows_sp]
        dur_order = sorted(range(len(rows_sp)), key=lambda i: lens_sp[i])

        sd = ort_raw["splits"][sp_name]
        s_g, u_g_raw = compute_v2_utterance_stats(sd["refs"], sd["hyps_greedy"])
        s_b, u_b_raw = compute_v2_utterance_stats(sd["refs"], sd["hyps_beam4_lm"])
        if sp_name == "val_clean":
            vc_beam_utts_jsonl_order = u_b_raw

        # Reorder into exact DurationBucketBatchSampler order to align 1-to-1 with pt_w4_utts!
        u_g = [u_g_raw[i] for i in dur_order]
        u_b = [u_b_raw[i] for i in dur_order]
        for idx_chk, (up, uo) in enumerate(zip(pt_w4_utts[sp_name], u_g)):
            assert up["ref_norm"] == uo["ref_norm"], f"Alignment mismatch on {sp_name}[{idx_chk}]"

        s_g["frames_eval_ratio"] = sd["greedy_frames_eval_ratio"]
        s_g["joint_evals_per_frame"] = sd["greedy_joint_evals_per_frame"]
        ort_greedy_eval[sp_name] = s_g
        ort_greedy_utts[sp_name] = u_g
        ort_beam_eval[sp_name] = s_b
        ort_beam_utts[sp_name] = u_b
        print(
            f"  [{sp_name:15s}] ORT Greedy={s_g['norm_wer_pct']:.2f}% (tc={s_g['tc_wer_pct']:.2f}%) | "
            f"ORT Beam4+LM+ILM={s_b['norm_wer_pct']:.2f}% (tc={s_b['tc_wer_pct']:.2f}%, pF1={s_b['punct_f1_pct']:.2f}%)",
            flush=True,
        )

    # Save compact gzipped utterances for independent CPU audit
    write_json_gz(utts_dir / f"6d2_ort_greedy_{sel_run_id}_utts.json.gz", ort_greedy_utts)
    write_json_gz(utts_dir / f"6d2_ort_beam4_lm_{sel_run_id}_utts.json.gz", ort_beam_utts)

    # Bootstraps: (A) Real ORT W4A8 Greedy vs PyTorch fake-quant W4A8 Greedy
    boot_parity = {}
    boot_lm_vs_greedy = {}
    for sp_name in splits:
        boot_parity[sp_name] = {
            "norm_wer": paired_cluster_bootstrap_v2(pt_w4_utts[sp_name], ort_greedy_utts[sp_name], metric="wer", n_boot=n_boot, seed=b_seed),
        }
        boot_lm_vs_greedy[sp_name] = {
            "norm_wer": paired_cluster_bootstrap_v2(ort_greedy_utts[sp_name], ort_beam_utts[sp_name], metric="wer", n_boot=n_boot, seed=b_seed),
            "norm_cer": paired_cluster_bootstrap_v2(ort_greedy_utts[sp_name], ort_beam_utts[sp_name], metric="cer", n_boot=n_boot, seed=b_seed),
            "tc_wer": paired_cluster_bootstrap_v2(ort_greedy_utts[sp_name], ort_beam_utts[sp_name], metric="tc_wer", n_boot=n_boot, seed=b_seed),
        }
    pt_pool = [u for sp in splits for u in pt_w4_utts[sp]]
    og_pool = [u for sp in splits for u in ort_greedy_utts[sp]]
    ob_pool = [u for sp in splits for u in ort_beam_utts[sp]]
    boot_parity["pooled_3split"] = {
        "norm_wer": paired_cluster_bootstrap_v2(pt_pool, og_pool, metric="wer", n_boot=n_boot, seed=b_seed),
        "norm_cer": paired_cluster_bootstrap_v2(pt_pool, og_pool, metric="cer", n_boot=n_boot, seed=b_seed),
        "tc_wer": paired_cluster_bootstrap_v2(pt_pool, og_pool, metric="tc_wer", n_boot=n_boot, seed=b_seed),
    }
    boot_lm_vs_greedy["pooled_3split"] = {
        "norm_wer": paired_cluster_bootstrap_v2(og_pool, ob_pool, metric="wer", n_boot=n_boot, seed=b_seed),
        "norm_cer": paired_cluster_bootstrap_v2(og_pool, ob_pool, metric="cer", n_boot=n_boot, seed=b_seed),
        "tc_wer": paired_cluster_bootstrap_v2(og_pool, ob_pool, metric="tc_wer", n_boot=n_boot, seed=b_seed),
    }

    # 5. Hotword Trie metrics & bootstraps on val_clean (M=50, M=200, unrelated M=200) — all in JSONL order!
    vc_base_hyps = ort_raw["splits"]["val_clean"]["hyps_beam4_lm"]
    vc_base_utts = vc_beam_utts_jsonl_order
    pn_base_50, pn_base_50_u = compute_proper_noun_stats(vc_refs, vc_base_hyps, tgt_norms_m50)
    pn_base_200, pn_base_200_u = compute_proper_noun_stats(vc_refs, vc_base_hyps, tgt_norms_m200)
    nt_base_50, nt_base_50_u = compute_nontarget_word_stats(vc_refs, vc_base_hyps, tgt_norms_m50)
    nt_base_200, nt_base_200_u = compute_nontarget_word_stats(vc_refs, vc_base_hyps, tgt_norms_m200)

    trie_results = {
        "baseline_beam4_lm": {
            "overall": ort_beam_eval["val_clean"],
            "pn_M50": pn_base_50,
            "pn_M200": pn_base_200,
            "nontarget_M50": nt_base_50,
            "nontarget_M200": nt_base_200,
        }
    }
    trie_utts_bundle = {
        "base_overall": vc_base_utts,
        "base_pn_M50": pn_base_50_u,
        "base_pn_M200": pn_base_200_u,
        "base_nt_M50": nt_base_50_u,
        "base_nt_M200": nt_base_200_u,
    }
    boot_trie = {}

    for mode_name, tgt_set, base_pn_u, base_nt_u in [
        ("pos_M50", tgt_norms_m50, pn_base_50_u, nt_base_50_u),
        ("pos_M200", tgt_norms_m200, pn_base_200_u, nt_base_200_u),
        ("unrelated_M200", tgt_norms_m200, pn_base_200_u, nt_base_200_u),
    ]:
        hyps_m = ort_raw["trie_val_clean_hyps"][mode_name]
        s_ov, u_ov = compute_v2_utterance_stats(vc_refs, hyps_m)
        s_pn, u_pn = compute_proper_noun_stats(vc_refs, hyps_m, tgt_set)
        s_nt, u_nt = compute_nontarget_word_stats(vc_refs, hyps_m, tgt_set)
        trie_results[mode_name] = {
            "meta": ort_raw["trie_meta"][mode_name],
            "overall": s_ov,
            "target_pn": s_pn,
            "nontarget": s_nt,
        }
        trie_utts_bundle[f"{mode_name}_overall"] = u_ov
        trie_utts_bundle[f"{mode_name}_pn"] = u_pn
        trie_utts_bundle[f"{mode_name}_nt"] = u_nt

        boot_trie[mode_name] = {
            "overall_norm_wer": paired_cluster_bootstrap_v2(vc_base_utts, u_ov, metric="wer", n_boot=n_boot, seed=b_seed),
            "target_pn_wer": paired_cluster_bootstrap_v2(base_pn_u, u_pn, metric="wer", n_boot=n_boot, seed=b_seed),
            "nontarget_wer": paired_cluster_bootstrap_v2(base_nt_u, u_nt, metric="wer", n_boot=n_boot, seed=b_seed),
        }
        print(
            f"  [TRIE {mode_name:14s}] overall={s_ov['norm_wer_pct']:.2f}% ({boot_trie[mode_name]['overall_norm_wer']['diff_b_minus_a']:+.2f}pp) | "
            f"tgtPN={s_pn['target_pn_wer_pct']:.2f}% ({boot_trie[mode_name]['target_pn_wer']['diff_b_minus_a']:+.2f}pp, "
            f"p={boot_trie[mode_name]['target_pn_wer']['p_value_two_sided']:.4g}) | "
            f"nonTgt={s_nt['nontarget_wer_pct']:.2f}% ({boot_trie[mode_name]['nontarget_wer']['diff_b_minus_a']:+.2f}pp)",
            flush=True,
        )

    write_json_gz(utts_dir / f"6d2_trie_val_clean_{sel_run_id}_utts.json.gz", trie_utts_bundle)

    # 6. Pre-Registered Verdict H6D.2
    h2 = p2["hypothesis_H6D_2"]
    lat_4t = ort_raw["latency"]["4T"]
    bt_par = boot_parity["pooled_3split"]["norm_wer"]
    bt_lm = boot_lm_vs_greedy["pooled_3split"]["norm_wer"]
    bt_m50_pn = boot_trie["pos_M50"]["target_pn_wer"]
    bt_m200_pn = boot_trie["pos_M200"]["target_pn_wer"]
    bt_m50_nt = boot_trie["pos_M50"]["nontarget_wer"]
    bt_m200_nt = boot_trie["pos_M200"]["nontarget_wer"]
    bt_unrel = boot_trie["unrelated_M200"]["overall_norm_wer"]

    check_zero_torch = (ort_raw["torch_in_sys_modules"] is False)
    check_parity = (abs(float(bt_par["diff_b_minus_a"])) <= float(h2["max_ort_minus_pt_w4a8_pp"]))
    check_speed = (
        float(lat_4t["xrt"]) >= float(h2["min_ort_4t_xrt"])
        and float(lat_4t["total_ms_per_clip"]) <= float(h2["max_ort_4t_ms_per_clip"])
    )
    check_lm = (
        float(bt_lm["diff_b_minus_a"]) <= float(h2["min_lm_beam_gain_pp"])
        and float(bt_lm["p_value_two_sided"]) < float(h2["max_lm_beam_p_value"])
    )
    check_trie_m200 = (
        float(bt_m200_pn["diff_b_minus_a"]) <= float(h2["min_trie_rare_wer_cut_pp"])
        and float(bt_m200_pn["p_value_two_sided"]) < float(h2["max_trie_p_value"])
        and float(bt_m200_nt["diff_b_minus_a"]) < float(h2["max_nontarget_drift_pp"])
        and float(bt_unrel["diff_b_minus_a"]) < float(h2["max_nontarget_drift_pp"])
    )
    check_trie_m50 = (
        float(bt_m50_pn["diff_b_minus_a"]) <= float(h2["min_trie_rare_wer_cut_pp"])
        and float(bt_m50_pn["p_value_two_sided"]) < float(h2["max_trie_p_value"])
        and float(bt_m50_nt["diff_b_minus_a"]) < float(h2["max_nontarget_drift_pp"])
    )
    passed_all = bool(check_zero_torch and check_parity and check_speed and check_lm and check_trie_m200 and check_trie_m50)

    verdict_h6d2 = {
        "verdict": "PASS_READY_FOR_CLOUD" if passed_all else "NEEDS_ATTENTION",
        "passed_all": passed_all,
        "checks": {
            "zero_pytorch_subprocess": check_zero_torch,
            "ort_vs_pt_w4a8_parity_within_0_40pp": check_parity,
            "ort_4t_speed_ge_80xrt_le_150ms": check_speed,
            "tdt_beam4_lm_ilm_beats_greedy_le_m2pp_p_lt_2e4": check_lm,
            "trie_M200_rare_cut_le_m10pp_p_lt_2e4_drift_lt_0_50pp": check_trie_m200,
            "trie_M50_rare_cut_le_m10pp_p_lt_2e4_drift_lt_0_50pp": check_trie_m50,
        },
        "headline": {
            "selected_checkpoint": sel_run_id,
            "onnx_w4a8_total_mib": export_meta["w4a8_total_mib"],
            "ort_1t_ms_per_clip": ort_raw["latency"]["1T"]["total_ms_per_clip"],
            "ort_1t_xrt": ort_raw["latency"]["1T"]["xrt"],
            "ort_4t_ms_per_clip": lat_4t["total_ms_per_clip"],
            "ort_4t_enc_ms": lat_4t["encode_ms_per_clip"],
            "ort_4t_dec_ms": lat_4t["decode_ms_per_clip"],
            "ort_4t_xrt": lat_4t["xrt"],
            "pt_fakequant_w4a8_pooled_wer_pct": bt_par["val_a"],
            "ort_real_w4a8_pooled_wer_pct": bt_par["val_b"],
            "ort_minus_pt_w4a8_pp": bt_par["diff_b_minus_a"],
            "ort_beam4_lm_pooled_wer_pct": bt_lm["val_b"],
            "lm_beam4_minus_greedy_pp": bt_lm["diff_b_minus_a"],
            "lm_beam4_p": bt_lm["p_value_two_sided"],
            "trie_M50_target_pn_delta_pp": bt_m50_pn["diff_b_minus_a"],
            "trie_M50_target_pn_p": bt_m50_pn["p_value_two_sided"],
            "trie_M50_nontarget_drift_pp": bt_m50_nt["diff_b_minus_a"],
            "trie_M200_target_pn_delta_pp": bt_m200_pn["diff_b_minus_a"],
            "trie_M200_target_pn_p": bt_m200_pn["p_value_two_sided"],
            "trie_M200_nontarget_drift_pp": bt_m200_nt["diff_b_minus_a"],
            "trie_unrelated_M200_overall_drift_pp": bt_unrel["diff_b_minus_a"],
        },
    }

    summary = {
        "prereg_sha256": prereg_sha,
        "selected_arm": arm_loaded,
        "selected_run_id": sel_run_id,
        "torch_in_ort_subprocess": ort_raw["torch_in_sys_modules"],
        "ort_version": ort_raw["ort_version"],
        "onnx_export": {k: v for k, v in export_meta.items() if k != "paths"},
        "cpu_latency": ort_raw["latency"],
        "ort_greedy_eval": ort_greedy_eval,
        "ort_beam4_lm_eval": ort_beam_eval,
        "hotword_lexicon_stats": {
            "pos_M50": {"M": len(lex_m50), "n_targets": n_tgt_50, "n_distractors": len(lex_m50) - n_tgt_50},
            "pos_M200": {"M": len(lex_m200), "n_targets": n_tgt_200, "n_distractors": len(lex_m200) - n_tgt_200},
            "unrelated_M200": {"M": len(lex_unrel_m200), "zero_overlap_val_clean": True},
        },
        "trie_val_clean_eval": trie_results,
        "bootstraps_10k": {
            "ort_w4a8_vs_pt_fakequant_w4a8": boot_parity,
            "ort_beam4_lm_vs_ort_greedy": boot_lm_vs_greedy,
            "ort_trie_vs_ort_beam4_lm_val_clean": boot_trie,
        },
        "verdict_H6D_2": verdict_h6d2,
    }

    out_p = res_dir / "track6d2_onnx_tdt_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\nSaved Track 6D.2 summary -> {out_p}", flush=True)
    print("H6D.2:", json.dumps(verdict_h6d2, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--reuse-raw", action="store_true")
    args = p.parse_args()
    run_track6d2(Path(args.ckpt) if args.ckpt else None, reuse_raw=bool(args.reuse_raw))


if __name__ == "__main__":
    main()
