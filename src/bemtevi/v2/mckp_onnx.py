"""Gate 4.1B: Real Binary ONNX Runtime 1.32.0 {2, 4, 8}-Bit Exact DP MCKP Export & Verification.

Directly closes Gate 3G audit H4 & M4:
1. Exact Dynamic Programming MCKP solver strictly constrained to ORT 1.32.0-native `bit_choices = (2, 4, 8)`
   (zero 3-bit allocations!). Uses diagonal Fisher sensitivity `sum((W_q(b) - W)^2 * E[g^2])` on real
   training calibration clips (zero val/test leakage) and exact ORT block-128 packed+scale byte costs.
2. Exports folded FastConformerV2ASR (Conv1d k=63 + folded direct_ag + DynamicRotaryEmbedding +
   unrolled 1-step LSTM) to real binary `.onnx` files:
     - Uniform W4A8 (`MatMulNBitsQuantizer(bits=4, block_size=128, is_symmetric=True, accuracy_level=4)`)
     - Mixed {2, 4, 8}-bit Exact DP MCKP (per-node `MatMulNBitsQuantizer` at sub-W4 byte budget, e.g. 75% of W4)
3. Executes BOTH exported bundles in real `onnxruntime.InferenceSession(CPUExecutionProvider)`, verifying:
     - Every `MatMulNBits` node has `bits in {2, 4, 8}` and runs on CPU without error
     - Exact numerical parity (`max_abs_diff`) vs PyTorch `QATLinear` with matching `{2, 4, 8}` bit map
     - Real `.onnx` disk MiB, CPU real-time factor (`x RT`), and `val.jsonl` greedy WER/CER/PunctF1/CaseAcc!
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

from bemtevi.frontend import NumpyLogMelFrontend
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats
from bemtevi.v2.model_v2 import FastConformerV2ASR, QATLinear, V2Config, fake_quant_wn_g128_ste
from bemtevi.v2.run_gate41a import Gate41ADataset, collate_hybrid, read_wav_fast
from bemtevi.v2.tokenizer import SAMPLE_RATE, repo_root

ORT_NATIVE_BITS: tuple[int, ...] = (2, 4, 8)


# ---------------------------------------------------------------------------
# 1. Exact ONNX Export Wrappers (Dynamic RoPE + Unrolled 1-Step LSTM)
# ---------------------------------------------------------------------------

class V2EncoderONNX(nn.Module):
    def __init__(self, folded: FastConformerV2ASR) -> None:
        super().__init__()
        self.stem = folded.stem
        self.blocks = folded.blocks
        self.enc_norm = folded.enc_norm
        self.enc_proj = folded.joint_net.enc_proj

    def forward(self, feats: torch.Tensor, mel_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, enc_lens = self.stem(feats, mel_lens)
        T = x.size(1)
        valid_mask = torch.arange(T, device=x.device).unsqueeze(0) < enc_lens.unsqueeze(1)
        for blk in self.blocks:
            x = blk(x, valid_mask)
        x = self.enc_norm(x) * valid_mask.unsqueeze(-1).to(x.dtype)
        return self.enc_proj(x), enc_lens


class V2DecoderStepONNX(nn.Module):
    """Exact single-step LSTM unrolled into one 3D Linear(2D->4D) + FP16 embedding table."""

    def __init__(self, folded: FastConformerV2ASR, fp16_embed: bool = True) -> None:
        super().__init__()
        w_emb = folded.pred_net.embed.weight.detach().clone()
        self.register_buffer("embed_w", w_emb.half() if fp16_embed else w_emb.float())

        lstm = folded.pred_net.lstm
        w_ih = lstm.weight_ih_l0.detach().clone()
        w_hh = lstm.weight_hh_l0.detach().clone()
        b_tot = lstm.bias_ih_l0.detach().clone() + lstm.bias_hh_l0.detach().clone()
        D = lstm.hidden_size
        self.lstm_proj = nn.Linear(2 * D, 4 * D, bias=True)
        with torch.no_grad():
            self.lstm_proj.weight.copy_(torch.cat([w_ih, w_hh], dim=1))
            self.lstm_proj.bias.copy_(b_tot)

        self.norm = folded.pred_net.norm
        self.pred_proj = folded.joint_net.pred_proj

    def forward(
        self, tok: torch.Tensor, h_in: torch.Tensor, c_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.embedding(tok, self.embed_w).float()
        xh = torch.cat([x, h_in], dim=-1)
        gates = self.lstm_proj(xh)
        i, f, g, o = gates.chunk(4, dim=-1)
        c_out = torch.sigmoid(f) * c_in + torch.sigmoid(i) * torch.tanh(g)
        h_out = torch.sigmoid(o) * torch.tanh(c_out)
        p = self.pred_proj(self.norm(h_out))[:, 0, :]
        return p, h_out, c_out


class V2JointOutONNX(nn.Module):
    def __init__(self, folded: FastConformerV2ASR) -> None:
        super().__init__()
        self.out_proj = folded.joint_net.out_proj

    def forward(self, enc_frame: torch.Tensor, pred_step: torch.Tensor) -> torch.Tensor:
        h = F.silu(enc_frame + pred_step).unsqueeze(1)
        return self.out_proj(h)[:, 0, :]


# ---------------------------------------------------------------------------
# 2. Exact DP MCKP Solver Strictly Over {2, 4, 8} Bits
# ---------------------------------------------------------------------------

def ort_matmul_nbits_bytes(out_features: int, in_features: int, bits: int, block_size: int = 128) -> int:
    """Exact ORT QOperator MatMulNBits packed weight + FP32 scale tensor byte size."""
    assert bits in ORT_NATIVE_BITS, f"Bit-width {bits} not in ORT-native {ORT_NATIVE_BITS}"
    k_blocks = (in_features + block_size - 1) // block_size
    kpack = 8 // bits
    blob_size = (block_size + kpack - 1) // kpack
    packed_bytes = out_features * k_blocks * blob_size
    scale_bytes = out_features * k_blocks * 4  # FP32 scales
    return int(packed_bytes + scale_bytes)


def compute_encoder_fisher_sensitivity(
    folded: FastConformerV2ASR,
    calib_loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_batches: int = 16,
    ctc_weight: float = 0.3,
) -> dict[str, dict[int, float]]:
    """Estimate per-layer diagonal Fisher quantization distortion D(layer, b) for b in {2, 4, 8}.

    D(i, b) = sum((W_q(i, b) - W_i)^2 * E[g_i^2]) approximates exact task-loss increase in nats.
    Uses ONLY training calibration clips (zero val/test leakage!).
    """
    folded = folded.to(device).eval()
    folded.set_qat(False)

    # Identify all quantizable encoder+enc_proj QATLinear layers (in_features % 128 == 0)
    target_layers: dict[str, QATLinear] = {}
    for name, m in folded.named_modules():
        if isinstance(m, QATLinear) and m.in_features % 128 == 0:
            if name.startswith(("stem.", "blocks.", "joint_net.enc_proj")):
                target_layers[name] = m

    fisher: dict[str, torch.Tensor] = {
        name: torch.zeros_like(m.weight, dtype=torch.float64, device=device)
        for name, m in target_layers.items()
    }
    n_seen = 0

    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported() and torch.cuda.get_device_properties(0).total_memory > 8 * 1024**3)
    for b_idx, (wav, wav_lens, rnnt_tgt, ctc_tgt, tgt_lens, _) in enumerate(calib_loader):
        if b_idx >= max_batches:
            break
        B_cal = min(8, wav.size(0))
        if B_cal < wav.size(0):
            wav_lens = wav_lens[:B_cal]
            wav = wav[:B_cal, : int(wav_lens.max().item())].contiguous()
            tgt_lens = tgt_lens[:B_cal]
            rnnt_tgt = rnnt_tgt[:B_cal, : int(tgt_lens.max().item())].contiguous()
            ctc_tgt = ctc_tgt[: int(tgt_lens.sum().item())].contiguous()
        folded.zero_grad(set_to_none=True)
        wav = wav.to(device)
        wav_lens_d = wav_lens.to(device)
        rnnt_tgt_d = rnnt_tgt.to(device)
        ctc_tgt_d = ctc_tgt.to(device)
        tgt_lens_i32 = tgt_lens.to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            enc, enc_lens, _ = folded.encode(wav, wav_lens_d, apply_specaug=False)
            ctc_logits = folded.ctc_head(enc)
        ctc_lp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
        ctc_loss = F.ctc_loss(ctc_lp, ctc_tgt_d, enc_lens, tgt_lens_i32.long(), blank=0, reduction="sum", zero_infinity=True)

        sos = torch.zeros((wav.size(0), 1), dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            with torch.backends.cudnn.flags(enabled=False):
                pred_out, _ = folded.pred_net(torch.cat([sos, rnnt_tgt_d.long()], dim=1))
            joint = folded.joint_net(enc, pred_out)
        rnnt_loss = torchaudio.functional.rnnt_loss(joint.float(), rnnt_tgt_d, enc_lens.to(torch.int32), tgt_lens_i32, blank=0, reduction="sum")

        tot_tok = max(1, int(tgt_lens_i32.sum().item()))
        loss = (rnnt_loss + ctc_weight * ctc_loss) / float(tot_tok)
        if torch.isfinite(loss):
            with torch.backends.cudnn.flags(enabled=False):
                loss.backward()
            for name, m in target_layers.items():
                if m.weight.grad is not None:
                    fisher[name].add_(m.weight.grad.detach().double().square())
            n_seen += 1

    assert n_seen > 0, "No valid calibration batches for Fisher sensitivity!"
    sens: dict[str, dict[int, float]] = {}
    with torch.no_grad():
        for name, m in target_layers.items():
            f_avg = fisher[name] / float(n_seen)
            w_f = m.weight.detach().float()
            # Ensure non-zero floor so even tiny-grad layers prefer higher bits when budget allows
            f_floor = f_avg + 1e-12
            sens[name] = {}
            for b in ORT_NATIVE_BITS:
                wq = fake_quant_wn_g128_ste(w_f, bits=b, group_size=128)
                err_sq = (wq - w_f).double().square()
                sens[name][b] = float((err_sq * f_floor).sum().item())
    folded.zero_grad(set_to_none=True)
    return sens


def solve_exact_dp_mckp(
    layer_costs: dict[str, dict[int, int]],
    layer_losses: dict[str, dict[int, float]],
    budget_bytes: int,
    bit_choices: tuple[int, ...] = ORT_NATIVE_BITS,
    unit_bytes: int | None = None,
) -> tuple[dict[str, int], dict]:
    """Exact Dynamic Programming solver for Multiple-Choice Knapsack Problem over `bit_choices`.

    Minimizes total sensitivity loss sum_i L(i, b_i) subject to sum_i cost(i, b_i) <= budget_bytes,
    with every b_i strictly in `bit_choices` (default `(2, 4, 8)`, zero 3-bit!).
    Automatically uses exact byte-delta GCD (e.g. 256 B on g_proj layers) when table size allows
    so every layer size including non-1024-multiples achieves exact global optimality!
    """
    assert tuple(sorted(bit_choices)) == (2, 4, 8), f"bit_choices must be (2, 4, 8), got {bit_choices}"
    names = sorted(layer_costs.keys())
    n = len(names)
    assert n > 0

    min_bytes = sum(min(layer_costs[nm][b] for b in bit_choices) for nm in names)
    assert budget_bytes >= min_bytes, f"Budget {budget_bytes} B < minimum all-2-bit size {min_bytes} B!"

    raw_extra_cap = budget_bytes - min_bytes
    pos_deltas: list[int] = []
    for nm in names:
        base_c = min(layer_costs[nm][b] for b in bit_choices)
        for b in bit_choices:
            db = layer_costs[nm][b] - base_c
            if db > 0:
                pos_deltas.append(int(db))
    delta_gcd = math.gcd(*pos_deltas) if pos_deltas else 1
    if unit_bytes is None:
        # Use exact GCD whenever DP table stays <= 32,768 states (exact global optimum, < 0.1s!)
        if raw_extra_cap // max(1, delta_gcd) <= 32768:
            eff_unit = max(1, delta_gcd)
        else:
            eff_unit = max(delta_gcd, math.ceil(raw_extra_cap / 16384))
    else:
        eff_unit = max(1, int(unit_bytes))
    cap_units = raw_extra_cap // eff_unit

    dp = np.full(cap_units + 1, np.inf, dtype=np.float64)
    dp[0] = 0.0
    choice_table = np.zeros((n, cap_units + 1), dtype=np.int8)
    prev_cap = np.zeros((n, cap_units + 1), dtype=np.int32)

    for i, nm in enumerate(names):
        base_c = min(layer_costs[nm][b] for b in bit_choices)
        new_dp = np.full(cap_units + 1, np.inf, dtype=np.float64)
        for bi, b in enumerate(bit_choices):
            delta_b = layer_costs[nm][b] - base_c
            dc = 0 if delta_b == 0 else math.ceil(delta_b / eff_unit)
            lv = float(layer_losses[nm][b])
            if dc > cap_units:
                continue
            cand = dp[: cap_units + 1 - dc] + lv
            better = cand < new_dp[dc:]
            if np.any(better):
                idxs = np.nonzero(better)[0]
                new_dp[dc + idxs] = cand[idxs]
                choice_table[i, dc + idxs] = bi
                prev_cap[i, dc + idxs] = idxs
        dp = new_dp

    best_u = int(np.argmin(dp))
    assert np.isfinite(dp[best_u]), "MCKP DP failed to find a feasible solution!"

    bit_map: dict[str, int] = {}
    cur_u = best_u
    for i in range(n - 1, -1, -1):
        bi = int(choice_table[i, cur_u])
        bit_map[names[i]] = int(bit_choices[bi])
        cur_u = int(prev_cap[i, cur_u])

    actual_bytes = sum(layer_costs[nm][bit_map[nm]] for nm in names)
    w4_bytes = sum(layer_costs[nm][4] for nm in names)
    actual_loss = sum(layer_losses[nm][bit_map[nm]] for nm in names)
    w4_loss = sum(layer_losses[nm][4] for nm in names)
    w2_loss = sum(layer_losses[nm][2] for nm in names)

    assert actual_bytes <= budget_bytes, f"Budget violated: {actual_bytes} > {budget_bytes}"
    assert all(b in (2, 4, 8) for b in bit_map.values())

    hist = {b: sum(1 for v in bit_map.values() if v == b) for b in bit_choices}
    meta = {
        "n_layers": n,
        "bit_choices": list(bit_choices),
        "budget_bytes": int(budget_bytes),
        "actual_bytes": int(actual_bytes),
        "uniform_w4_bytes": int(w4_bytes),
        "byte_ratio_vs_w4": round(actual_bytes / max(1, w4_bytes), 4),
        "bit_histogram": hist,
        "dp_unit_bytes": int(eff_unit),
        "mckp_expected_loss": actual_loss,
        "uniform_w4_expected_loss": w4_loss,
        "uniform_w2_expected_loss": w2_loss,
    }
    return bit_map, meta


# ---------------------------------------------------------------------------
# 3. Map ONNX MatMul Nodes to PyTorch QATLinear Names & Quantize {2, 4, 8}-Bit
# ---------------------------------------------------------------------------

def _map_onnx_matmuls_to_layers(
    onnx_model: onnx.ModelProto,
    pytorch_layers: dict[str, QATLinear],
) -> dict[str, str]:
    """Deterministically map each ONNX MatMul node name in V2EncoderONNX to its PyTorch QATLinear name.

    Matches every MatMul's constant weight tensor directly against PyTorch `m.weight.T` by exact
    shape & L_inf value parity (< 1e-6), guaranteeing 100% foolproof node-to-layer alignment!
    """
    init_map = {t.name: onnx.numpy_helper.to_array(t) for t in onnx_model.graph.initializer}
    # Also trace Transpose(initializer) if dynamo emitted Transpose before MatMul
    transpose_src: dict[str, np.ndarray] = {}
    for node in onnx_model.graph.node:
        if node.op_type == "Transpose" and node.input[0] in init_map:
            arr = init_map[node.input[0]]
            if arr.ndim == 2:
                transpose_src[node.output[0]] = arr.T

    pt_weights = {
        name: m.weight.detach().cpu().float().numpy().T  # (in_f, out_f)
        for name, m in pytorch_layers.items()
    }
    used_pt: set[str] = set()
    node_to_pt: dict[str, str] = {}

    for node in onnx_model.graph.node:
        if node.op_type != "MatMul":
            continue
        b_name = node.input[1]
        arr = init_map.get(b_name)
        if arr is None:
            arr = transpose_src.get(b_name)
        if arr is None or arr.ndim != 2:
            continue
        best_nm = None
        best_err = 1e9
        for pt_nm, pt_w in pt_weights.items():
            if pt_nm in used_pt or pt_w.shape != arr.shape:
                continue
            err = float(np.max(np.abs(arr - pt_w)))
            if err < best_err:
                best_err = err
                best_nm = pt_nm
        assert best_nm is not None and best_err < 1e-5, (
            f"Could not match ONNX MatMul node {node.name} (shape {arr.shape}) to any PyTorch layer (best_err={best_err})"
        )
        node_to_pt[node.name] = best_nm
        used_pt.add(best_nm)

    assert len(node_to_pt) == len(pytorch_layers), (
        f"Matched {len(node_to_pt)} ONNX MatMul nodes vs {len(pytorch_layers)} PyTorch encoder QATLinear layers!"
    )
    return node_to_pt


def quantize_onnx_uniform_w4a8(fp32_path: Path, out_path: Path) -> None:
    logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)
    q = MatMulNBitsQuantizer(model=str(fp32_path), bits=4, block_size=128, is_symmetric=True, accuracy_level=4)
    q.process()
    q.model.topological_sort()
    q.model.save_model_to_file(str(out_path), use_external_data_format=False)


def quantize_onnx_mixed_mckp(
    fp32_path: Path,
    out_path: Path,
    node_bit_map: dict[str, int],
) -> dict[int, int]:
    """Apply ORT 1.32.0 MatMulNBitsQuantizer sequentially for bits in (2, 4, 8) using nodes_to_exclude."""
    logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)
    mp = onnx.load(str(fp32_path))
    all_target_nodes = list(node_bit_map.keys())

    for b in ORT_NATIVE_BITS:
        selected = [nd for nd, nb in node_bit_map.items() if nb == b]
        if not selected:
            continue
        excl = [nd for nd in all_target_nodes if nd not in selected]
        q = MatMulNBitsQuantizer(
            model=mp,
            bits=b,
            block_size=128,
            is_symmetric=True,
            accuracy_level=4,
            nodes_to_exclude=excl,
        )
        q.process()
        q.model.topological_sort()
        mp = q.model.model

    onnx.save(mp, str(out_path))

    # Audit every MatMulNBits node directly from the saved binary .onnx file!
    saved = onnx.load(str(out_path))
    bits_counts: dict[int, int] = {2: 0, 4: 0, 8: 0}
    for node in saved.graph.node:
        if node.op_type == "MatMulNBits":
            attrs = {a.name: a.i for a in node.attribute}
            b_val = int(attrs["bits"])
            assert b_val in (2, 4, 8), f"Illegal bit-width {b_val} in node {node.name}!"
            assert int(attrs["block_size"]) == 128
            assert int(attrs["accuracy_level"]) == 4
            bits_counts[b_val] += 1
    assert sum(bits_counts.values()) == len(node_bit_map), (
        f"Expected {len(node_bit_map)} MatMulNBits nodes, found {sum(bits_counts.values())}"
    )
    return bits_counts


# ---------------------------------------------------------------------------
# 4. Real ORT CPU Transcriber & Benchmark
# ---------------------------------------------------------------------------

class V2ORTTranscriber:
    def __init__(self, enc_path: Path, dec_path: Path, jnt_path: Path, sp_path: Path, pred_dim: int, threads: int = 4) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.enc_sess = ort.InferenceSession(str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(dec_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.jnt_sess = ort.InferenceSession(str(jnt_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sp = spm.SentencePieceProcessor(model_file=str(sp_path))
        self.frontend = NumpyLogMelFrontend(n_mels=80)
        self.pred_dim = pred_dim

    def transcribe_wav(self, wav_path: str, max_sym_per_frame: int = 5) -> str:
        wav = read_wav_fast(wav_path)
        feats, ml = self.frontend(wav)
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


def run_gate41b_mckp(
    ckpt_path: Path,
    tokenizer_path: Path,
    out_dir: Path,
    budget_ratio: float = 0.75,
    threads: int = 4,
    calib_loader: torch.utils.data.DataLoader | None = None,
    val_jsonl: Path | None = None,
    report_path: Path | None = None,
    bit_map_override: dict[str, int] | None = None,
) -> dict:
    """Full end-to-end Gate 4.1B real binary ONNX Uniform W4A8 vs Mixed {2,4,8}-bit MCKP verification."""
    root = repo_root()
    data_dir = root / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = V2Config(**ck["cfg"])
    model = FastConformerV2ASR(cfg).eval()
    model.load_state_dict(ck.get("state_dict") or ck.get("model"), strict=True)
    folded = model.fold_v2_for_export(half_width=31).eval()

    # 1. Calibration Fisher sensitivity on training calibration clips (zero val/test leakage!)
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    if bit_map_override is not None:
        enc_layers = {
            nm: m for nm, m in folded.named_modules()
            if isinstance(m, QATLinear) and nm in bit_map_override
        }
        bit_map = {nm: int(bit_map_override[nm]) for nm in enc_layers}
        layer_costs = {
            nm: {b: ort_matmul_nbits_bytes(m.out_features, m.in_features, b, block_size=128) for b in ORT_NATIVE_BITS}
            for nm, m in enc_layers.items()
        }
        w4_b = sum(layer_costs[nm][4] for nm in enc_layers)
        act_b = sum(layer_costs[nm][bit_map[nm]] for nm in enc_layers)
        dp_meta = {
            "n_layers": len(enc_layers),
            "bit_choices": list(ORT_NATIVE_BITS),
            "actual_bytes": int(act_b),
            "uniform_w4_bytes": int(w4_b),
            "byte_ratio_vs_w4": round(act_b / max(1, w4_b), 4),
            "bit_histogram": {b: sum(1 for v in bit_map.values() if v == b) for b in ORT_NATIVE_BITS},
            "source": "bit_map_override",
        }
        print(f"[MCKP OVERRIDE] {json.dumps(dp_meta, indent=2)}", flush=True)
    else:
        if calib_loader is None:
            calib_ds = Gate41ADataset(
                root / "phase2" / "subsets" / "train_16a_40h.jsonl",
                sp,
                data_dir,
                target_mode="truecase",
                aug_prob=0.0,
            )
            calib_sub = torch.utils.data.Subset(calib_ds, list(range(0, min(64, len(calib_ds)))))
            calib_loader = torch.utils.data.DataLoader(calib_sub, batch_size=2, shuffle=False, collate_fn=collate_hybrid)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory <= 6 * 1024**3:
            torch.cuda.set_per_process_memory_fraction(0.78, device=0)

        sens = compute_encoder_fisher_sensitivity(folded, calib_loader, device=device, max_batches=32)
        folded = folded.cpu().eval()

        enc_layers = {
            nm: m for nm, m in folded.named_modules() if nm in sens and isinstance(m, QATLinear)
        }
        layer_costs = {
            nm: {b: ort_matmul_nbits_bytes(m.out_features, m.in_features, b, block_size=128) for b in ORT_NATIVE_BITS}
            for nm, m in enc_layers.items()
        }
        uniform_w4_bytes = sum(layer_costs[nm][4] for nm in enc_layers)
        budget_bytes = int(round(uniform_w4_bytes * budget_ratio))

        bit_map, dp_meta = solve_exact_dp_mckp(layer_costs, sens, budget_bytes=budget_bytes)
        print(f"[MCKP DP] {json.dumps(dp_meta, indent=2)}", flush=True)

    # 2. Export FP32 ONNX graphs
    enc_mod = V2EncoderONNX(folded).eval()
    dec_mod = V2DecoderStepONNX(folded, fp16_embed=True).eval()
    jnt_mod = V2JointOutONNX(folded).eval()

    enc_fp32 = out_dir / "encoder_fp32.onnx"
    dec_fp32 = out_dir / "decoder_step_fp32.onnx"
    jnt_fp32 = out_dir / "joint_out_fp32.onnx"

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

    # 3. Quantize Uniform W4A8 bundle + Mixed {2,4,8}-bit MCKP encoder
    enc_w4 = out_dir / "encoder_w4a8.onnx"
    enc_mckp = out_dir / "encoder_mckp248.onnx"
    dec_w4 = out_dir / "decoder_step_w4a8.onnx"
    jnt_w4 = out_dir / "joint_out_w4a8.onnx"

    quantize_onnx_uniform_w4a8(enc_fp32, enc_w4)
    quantize_onnx_uniform_w4a8(dec_fp32, dec_w4)
    quantize_onnx_uniform_w4a8(jnt_fp32, jnt_w4)

    enc_proto = onnx.load(str(enc_fp32))
    node_to_pt = _map_onnx_matmuls_to_layers(enc_proto, enc_layers)
    node_bit_map = {nd: bit_map[pt_nm] for nd, pt_nm in node_to_pt.items()}
    ort_node_bits_hist = quantize_onnx_mixed_mckp(enc_fp32, enc_mckp, node_bit_map)
    print(f"[ORT BINARY AUDIT] encoder_mckp248.onnx MatMulNBits histogram: {ort_node_bits_hist}", flush=True)

    # 4. Numerical parity check: Real ORT CPU InferenceSession vs PyTorch QATLinear fake-quant!
    torch.manual_seed(7)
    probe_feats = torch.randn(1, 200, cfg.n_mels)
    probe_ml = torch.tensor([200], dtype=torch.long)

    parity = {}
    for label, onnx_p, bmap in [
        ("uniform_w4a8", enc_w4, {nm: 4 for nm in enc_layers}),
        ("mixed_mckp248", enc_mckp, bit_map),
    ]:
        folded.set_qat(True, default_bits=4, bit_map=bmap)
        with torch.no_grad():
            e_pt, l_pt, _ = folded.encode_from_feats(probe_feats, probe_ml)
            ep_pt = folded.joint_net.enc_proj(e_pt).numpy()
        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
        ep_ort, l_ort = sess.run(None, {"feats": probe_feats.numpy(), "mel_lens": probe_ml.numpy()})
        assert int(l_ort[0]) == int(l_pt[0])
        assert np.isfinite(ep_ort).all()
        max_diff = float(np.max(np.abs(ep_ort - ep_pt)))
        mean_diff = float(np.mean(np.abs(ep_ort - ep_pt)))
        parity[label] = {"max_abs_diff": round(max_diff, 6), "mean_abs_diff": round(mean_diff, 6)}
        print(f"[ORT vs PT PARITY] {label:15s}: max_abs_diff={max_diff:.6f}, mean_abs_diff={mean_diff:.6f}", flush=True)
    folded.set_qat(False)

    # 5. Evaluate BOTH real ORT CPU bundles on val_jsonl (when available) for WER + CPU xRT + disk MiB!
    val_p = val_jsonl if val_jsonl is not None else (data_dir / "val.jsonl")
    val_rows = []
    tot_aud = 0.0
    if val_p.exists():
        val_rows = [json.loads(l) for l in val_p.open("r", encoding="utf-8") if l.strip()]
        val_root = val_p.parent if val_rows and (val_p.parent / val_rows[0]["audio"]).exists() else data_dir
        for r in val_rows:
            r["wav"] = str(val_root / r["audio"]) if not Path(r["audio"]).is_absolute() else r["audio"]
            r["dur"] = len(read_wav_fast(r["wav"])) / float(SAMPLE_RATE)
        tot_aud = sum(r["dur"] for r in val_rows)

    fp32_mib = round((enc_fp32.stat().st_size + dec_fp32.stat().st_size + jnt_fp32.stat().st_size) / (1024**2), 2)
    dec_jnt_bytes = dec_w4.stat().st_size + jnt_w4.stat().st_size

    bundles = {}
    for label, enc_p in [("uniform_w4a8", enc_w4), ("mixed_mckp248", enc_mckp)]:
        enc_bytes = enc_p.stat().st_size
        enc_mib = round(enc_bytes / (1024**2), 2)
        tot_mib = round((enc_bytes + dec_jnt_bytes) / (1024**2), 2)
        if val_rows:
            tr = V2ORTTranscriber(enc_p, dec_w4, jnt_w4, tokenizer_path, pred_dim=cfg.pred_dim, threads=threads)
            tr.transcribe_wav(val_rows[0]["wav"])
            t0 = time.perf_counter()
            hyps = [tr.transcribe_wav(r["wav"]) for r in val_rows]
            wall = time.perf_counter() - t0
            refs = [r["text"] for r in val_rows]
            stats, _ = compute_v2_utterance_stats(refs, hyps)
            xrt_cpu = round(tot_aud / max(1e-6, wall), 1)
        else:
            stats, wall, xrt_cpu = None, 0.0, 0.0
        bundles[label] = {
            "encoder_mib": enc_mib,
            "bundle_mib": tot_mib,
            "fp32_bundle_mib": fp32_mib,
            "xrt_cpu": xrt_cpu,
            "wall_sec": round(wall, 2),
            "val_clean": stats,
            "parity_vs_pytorch_fakequant": parity[label],
        }
        if stats:
            print(
                f"[ORT VAL EVAL] {label:15s} | enc={enc_mib:5.2f} MiB (bundle={tot_mib:5.2f} MiB) | "
                f"{xrt_cpu:5.1f}x RT | normWER={stats['norm_wer_pct']:.2f}% tcWER={stats['tc_wer_pct']:.2f}% "
                f"punctF1={stats['punct_f1_pct']:.2f}% caseAcc={stats['case_acc_pct']:.2f}%",
                flush=True,
            )

    report = {
        "ckpt": str(ckpt_path),
        "ort_version": ort.__version__,
        "budget_ratio_vs_w4": budget_ratio,
        "mckp_dp": dp_meta,
        "ort_mckp_node_bits_histogram": ort_node_bits_hist,
        "layer_bit_allocation": bit_map,
        "bundles": bundles,
    }
    rep_p = report_path if report_path is not None else (root / "phase4" / "results_41" / "gate41b_mckp_onnx.json")
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Gate 4.1B MCKP ONNX report -> {rep_p}", flush=True)
    return report


def main() -> None:
    root = repo_root()
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--tokenizer", type=str, default=str(root / "phase4" / "tokenizer" / "ptbr_truecase_1536.model"))
    p.add_argument("--out-dir", type=str, default=str(root / "phase4" / "scratch" / "mckp_onnx"))
    p.add_argument("--budget-ratio", type=float, default=0.75)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    run_gate41b_mckp(Path(args.ckpt), Path(args.tokenizer), Path(args.out_dir), args.budget_ratio, args.threads)


if __name__ == "__main__":
    main()
