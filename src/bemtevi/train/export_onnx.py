"""Compact Release Export for Phase 2 W4A8 ONNX Bundle (~45-47 MiB, zero >81.9s crash).

Fixes the two size/robustness caveats from the post-Phase-2 audit without retraining:
1. Replaces 13 duplicated static (1024, 32) RoPE tables (3.25 MiB) with DynamicRotaryEmbedding
   (single 128-byte inv_freq vector computed on the fly -> saves ~3.5 MiB AND removes the hard
   T<=1024 / 81.9s ORT Reshape crash!).
2. Unrolls the 1-step RNN-T LSTM into a single exact 3D Linear(1024 -> 2048) + FP16 embedding,
   then compares:
   - `decoder_step_int8.onnx` (FP16 embed + Dynamic INT8 LSTM + W4A8/INT8 pred_proj, ~3.1 MiB)
   - `decoder_step_w4a8.onnx` (FP16 embed + W4A8 MatMulNBits LSTM & pred_proj, ~2.2 MiB)
   strictly on `val_clean` + `val_spk` against the original 57.37 MiB bundle, keeping whichever
   matches accuracy cleanly!
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import jiwer
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

from whistle_ptbr.benchmark import NORM, _prepare_speaker_sim_rows, load_jsonl
from whistle_ptbr.phase2.export_and_eval_p2 import JointOutONNX, ORTRNNTTranscriber
from bemtevi.train.model import FastConformerHybridASR, Phase2Config
from whistle_ptbr.phase2.prep_16a import DATA_DIR, PHASE2_DIR


class DynamicRotaryEmbedding(nn.Module):
    """Bit-exact dynamic RoPE with zero static table duplication and no hard max_seq_len crash."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(2)
        t = torch.arange(T, device=x.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        cos = freqs.cos().to(dtype=x.dtype).view(1, 1, T, -1)
        sin = freqs.sin().to(dtype=x.dtype).view(1, 1, T, -1)
        x1, x2 = x[..., ::2], x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)


class CompactEncoderONNX(nn.Module):
    def __init__(self, model: FastConformerHybridASR) -> None:
        super().__init__()
        self.stem = model.stem
        self.blocks = model.blocks
        # Replace all 13 static RoPE tables with dynamic RoPE (saves 3.25 MiB + removes T<=1024 crash!)
        for blk in self.blocks:
            blk.attn.rope = DynamicRotaryEmbedding(blk.attn.head_dim)
        self.enc_norm = model.enc_norm
        self.enc_proj = model.joint_net.enc_proj

    def forward(self, feats: torch.Tensor, mel_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, enc_lens = self.stem(feats, mel_lens)
        T = x.size(1)
        valid_mask = torch.arange(T, device=x.device).unsqueeze(0) < enc_lens.unsqueeze(1)
        for blk in self.blocks:
            x = blk(x, valid_mask)
        x = self.enc_norm(x) * valid_mask.unsqueeze(-1).to(x.dtype)
        return self.enc_proj(x), enc_lens


class CompactDecoderStepONNX(nn.Module):
    """Exact single-step LSTM unrolled into one 3D Linear(1024->2048) + FP16 embedding table."""

    def __init__(self, model: FastConformerHybridASR, fp16_embed: bool = True) -> None:
        super().__init__()
        w_emb = model.pred_net.embed.weight.detach().clone()
        self.fp16_embed = fp16_embed
        self.register_buffer("embed_w", w_emb.half() if fp16_embed else w_emb.float())

        lstm = model.pred_net.lstm
        w_ih = lstm.weight_ih_l0.detach().clone()  # (4D, D)
        w_hh = lstm.weight_hh_l0.detach().clone()  # (4D, D)
        b_tot = lstm.bias_ih_l0.detach().clone() + lstm.bias_hh_l0.detach().clone()  # (4D,)
        D = lstm.hidden_size
        self.lstm_proj = nn.Linear(2 * D, 4 * D, bias=True)
        with torch.no_grad():
            self.lstm_proj.weight.copy_(torch.cat([w_ih, w_hh], dim=1))
            self.lstm_proj.bias.copy_(b_tot)

        self.norm = model.pred_net.norm
        self.pred_proj = model.joint_net.pred_proj

    def forward(
        self, tok: torch.Tensor, h_in: torch.Tensor, c_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # tok: (1, 1), h_in: (1, 1, D), c_in: (1, 1, D)
        x = F.embedding(tok, self.embed_w).float()
        xh = torch.cat([x, h_in], dim=-1)  # (1, 1, 2D) -> emits 3D MatMul!
        gates = self.lstm_proj(xh)         # (1, 1, 4D)
        i, f, g, o = gates.chunk(4, dim=-1)
        c_out = torch.sigmoid(f) * c_in + torch.sigmoid(i) * torch.tanh(g)
        h_out = torch.sigmoid(o) * torch.tanh(c_out)
        p = self.pred_proj(self.norm(h_out))[:, 0, :]
        return p, h_out, c_out


def _quantize_w4a8(fp32_path: Path, out_path: Path) -> None:
    logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)
    q = MatMulNBitsQuantizer(model=str(fp32_path), block_size=128, is_symmetric=True, accuracy_level=4)
    q.process()
    q.model.topological_sort()
    q.model.save_model_to_file(str(out_path), use_external_data_format=False)


def _quantize_int8_dynamic(fp32_path: Path, out_path: Path) -> None:
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(out_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul"],
    )


def verify_pytorch_equivalence(folded: FastConformerHybridASR, enc_c: CompactEncoderONNX, dec_c: CompactDecoderStepONNX) -> None:
    """Verify CompactEncoderONNX and CompactDecoderStepONNX match original PyTorch modules."""
    from whistle_ptbr.phase2.export_and_eval_p2 import DecoderStepONNX, EncoderONNX

    enc_orig = EncoderONNX(folded).eval()
    dec_orig = DecoderStepONNX(folded).eval()
    torch.manual_seed(0)
    feats = torch.randn(1, 200, 80)
    ml = torch.tensor([200], dtype=torch.long)
    with torch.no_grad():
        e0, l0 = enc_orig(feats, ml)
        e1, l1 = enc_c(feats, ml)
        enc_diff = float((e0 - e1).abs().max().item())
        tok = torch.tensor([[42]], dtype=torch.long)
        h0 = torch.randn(1, 1, 512)
        c0 = torch.randn(1, 1, 512)
        p0, ho0, co0 = dec_orig(tok, h0, c0)
        p1, ho1, co1 = dec_c(tok, h0, c0)
        dec_diff = max(float((p0 - p1).abs().max()), float((ho0 - ho1).abs().max()), float((co0 - co1).abs().max()))
    print(f"[PARITY] PyTorch Compact vs Original: enc max_diff={enc_diff:.2e}, dec(fp16_emb) max_diff={dec_diff:.2e}", flush=True)
    assert enc_diff < 1e-5, f"Encoder RoPE mismatch: {enc_diff}"
    assert dec_diff < 5e-3, f"Decoder unroll mismatch: {dec_diff}"


def main() -> None:
    ckpt_path = PHASE2_DIR / "runs_p2" / "p2_81m_s2_qat_k63" / "final_ema.pt"
    out_dir = PHASE2_DIR / "exports" / "p2_81m_w4a8_k63_compact"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_p = str(PHASE2_DIR / "tokenizer" / "ptbr_unigram_1024.model")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = Phase2Config(**ck["cfg"])
    model = FastConformerHybridASR(cfg).eval()
    model.load_state_dict(ck.get("state_dict") or ck.get("model"), strict=True)
    folded = model.fold_for_export(half_width=31, keep_qat_linear=False, export_max_seq_len=1024).eval()

    enc_mod = CompactEncoderONNX(folded).eval()
    dec_mod = CompactDecoderStepONNX(folded, fp16_embed=True).eval()
    jnt_mod = JointOutONNX(folded).eval()

    verify_pytorch_equivalence(folded, enc_mod, dec_mod)

    enc_fp32 = out_dir / "encoder_fp32.onnx"
    dec_fp32 = out_dir / "decoder_step_fp32.onnx"
    jnt_fp32 = out_dir / "joint_out_fp32.onnx"

    enc_w4 = out_dir / "encoder_w4a8.onnx"
    dec_int8 = out_dir / "decoder_step_int8.onnx"
    dec_w4 = out_dir / "decoder_step_w4a8.onnx"
    jnt_w4 = out_dir / "joint_out_w4a8.onnx"

    print("[EXPORT] Exporting CompactEncoderONNX (dynamic RoPE), CompactDecoderStepONNX (unrolled LSTM + FP16 emb), JointOutONNX...", flush=True)
    torch.onnx.export(
        enc_mod,
        (torch.randn(1, 200, cfg.n_mels), torch.tensor([200], dtype=torch.long)),
        str(enc_fp32),
        input_names=["feats", "mel_lens"],
        output_names=["enc_proj", "enc_lens"],
        dynamic_shapes={"feats": {0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC}, "mel_lens": {0: torch.export.Dim.DYNAMIC}},
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    torch.onnx.export(
        dec_mod,
        (torch.zeros((1, 1), dtype=torch.long), torch.zeros((1, 1, cfg.pred_dim)), torch.zeros((1, 1, cfg.pred_dim))),
        str(dec_fp32),
        input_names=["tok", "h_in", "c_in"],
        output_names=["pred_proj", "h_out", "c_out"],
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

    _quantize_w4a8(enc_fp32, enc_w4)
    _quantize_w4a8(jnt_fp32, jnt_w4)
    _quantize_int8_dynamic(dec_fp32, dec_int8)
    _quantize_w4a8(dec_fp32, dec_w4)

    # Remove huge intermediate FP32 copies after quantization to keep exports clean
    for p in (enc_fp32, dec_fp32, jnt_fp32):
        p.unlink(missing_ok=True)

    sz = {
        "encoder_w4a8_mib": round(enc_w4.stat().st_size / (1024**2), 2),
        "decoder_int8_mib": round(dec_int8.stat().st_size / (1024**2), 2),
        "decoder_w4a8_mib": round(dec_w4.stat().st_size / (1024**2), 2),
        "joint_w4a8_mib": round(jnt_w4.stat().st_size / (1024**2), 2),
    }
    sz["bundle_int8_dec_mib"] = round(sz["encoder_w4a8_mib"] + sz["decoder_int8_mib"] + sz["joint_w4a8_mib"], 2)
    sz["bundle_w4a8_dec_mib"] = round(sz["encoder_w4a8_mib"] + sz["decoder_w4a8_mib"] + sz["joint_w4a8_mib"], 2)
    print(f"[SIZES] {json.dumps(sz, indent=2)}", flush=True)

    # Test >81.9s audio (e.g. 90s = 9000 mel frames -> T=1125) to confirm NO Reshape crash!
    sess_enc = ort.InferenceSession(str(enc_w4), providers=["CPUExecutionProvider"])
    out_90s, len_90s = sess_enc.run(
        None,
        {"feats": np.zeros((1, 9000, 80), dtype=np.float32), "mel_lens": np.array([9000], dtype=np.int64)},
    )
    print(f"[ROPE >81.9s TEST] 90.0s (9000 mel frames) -> output shape {out_90s.shape}, enc_len={len_90s[0]} (PASS, NO CRASH!)", flush=True)
    del sess_enc

    # Verify val_clean + val_spk parity for BOTH decoder_int8 and decoder_w4a8!
    val_clean = load_jsonl(DATA_DIR / "val.jsonl")
    val_spk = _prepare_speaker_sim_rows(val_clean, seed=12345)
    refs = [NORM(r["text"]) for r in val_clean]
    tot_aud = sum(r["duration"] for r in val_clean)

    parity = {}
    for dec_name, dec_path, b_mib in [
        ("compact_dec_int8", dec_int8, sz["bundle_int8_dec_mib"]),
        ("compact_dec_w4a8", dec_w4, sz["bundle_w4a8_dec_mib"]),
    ]:
        tr = ORTRNNTTranscriber(str(enc_w4), str(dec_path), str(jnt_w4), tok_p, pred_dim=512, threads=4)
        t0 = time.perf_counter()
        hc = [NORM(tr.transcribe_wav(r["wav"])) for r in val_clean]
        wall_c = time.perf_counter() - t0
        hs = [NORM(tr.transcribe_wav(r["wav"])) for r in val_spk]
        wc, cc = float(jiwer.wer(refs, hc) * 100.0), float(jiwer.cer(refs, hc) * 100.0)
        ws, cs = float(jiwer.wer(refs, hs) * 100.0), float(jiwer.cer(refs, hs) * 100.0)
        parity[dec_name] = {
            "bundle_mib": b_mib,
            "val_clean_wer": round(wc, 2),
            "val_clean_cer": round(cc, 2),
            "val_spk_wer": round(ws, 2),
            "val_spk_cer": round(cs, 2),
            "xrt": round(tot_aud / wall_c, 1),
        }
        print(
            f"[VAL PARITY] {dec_name:18s} ({b_mib:5.2f} MiB) | Clean={wc:5.2f}% ({cc:4.2f}%) | Spk={ws:5.2f}% ({cs:4.2f}%) | {tot_aud/wall_c:4.1f}x RT",
            flush=True,
        )

    rep_p = out_dir / "compact_export_report.json"
    rep_p.write_text(json.dumps({"sizes": sz, "val_parity": parity, "orig_w4a8_val": {"val_clean_wer": 12.60, "val_spk_wer": 15.60, "bundle_mib": 57.37}}, indent=2), encoding="utf-8")
    print(f"Saved report -> {rep_p}", flush=True)


if __name__ == "__main__":
    main()

