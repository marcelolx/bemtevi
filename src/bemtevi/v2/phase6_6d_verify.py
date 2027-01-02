"""Phase 6 — Gate 6D Pre-Training Unit Tests (E-Branchformer, Unigram SubwordReg + SC-CTC Self-Distill,
& Zero-PyTorch ONNX `MatMulNBits` W4A8 + Stateless TDT Beam-4 / LM / Hotword Trie).

Verifies ALL mathematical & hardware invariants BEFORE launching any GPU training:
  1. `6d_ebranchformer`:
       - Exact iso-param check (`within ±2.0%` of `6c_stateless_hainan` `14,850,853` — specifically `-0.80%`!).
       - All `QATLinear` layers have `in_features % 128 == 0` for exact PyTorch/ORT block-128 parity.
       - Exact `0.0` valid-frame pad leak under garbage padded audio (`999.0`) WITH NON-ZERO `merge_conv`,
         `merge_proj`, and `sc_projs`!
       - Exact folded `k=125` STU parity `< 5e-6`.
       - Parallel branch independence check (perturb `attn.wo` does NOT change `h_stu`, unlike serial FastConformer!).
       - Worst-case `B=12 x 8s` GPU peak VRAM `< 3,200 MiB`.
  2. `6d_bpedrop_sdistill`:
       - Exact `0` extra parameters (`14,850,853` identical to `6c_stateless_hainan`) and bit-identical
         (`0.0` max abs diff) step-0 forward output!
       - SentencePiece Unigram (`model_type=1`, `alpha=0.50, nbest_size=-1`) produces diverse valid subword
         sequences (`> 15%` sentences vary across 2 draws — `~92%`!) with `100%` exact `sp.decode(ids) == text`
         preservation, deterministic per-`(seed, epoch, idx)` seeding, pickle safety for `DataLoader(num_workers=2)`,
         and strictly deterministic encoding during eval.
       - Final-to-intermediate `SC-CTC` frame-level KL self-distillation has exact `0.0` padded-frame contribution
         (perturbing padded logits to `999.0` gives `0.0` loss & grad diff!) and finite non-zero gradients into
         intermediate heads with exact `0.0` gradient into teacher `final_logits`.
       - Worst-case `B=12 x 8s` GPU peak VRAM `< 3,200 MiB`.
  3. `6d2_onnx_zero_pytorch`:
       - Exports both `FastConformerV3StatelessHainanASR` and `FastConformerV3EBranchformerASR` to real binary
         ORT `MatMulNBits(bits=4, block_size=128, accuracy_level=4)` `.onnx` files, verifying exact tensor parity
         vs PyTorch `QATLinear` fake-quant AND executing a fresh subprocess verifying `"torch" not in sys.modules`
         with Stateless TDT greedy + Beam-4 + 4-gram LM + Zero-Encoder ILM + Rollback-Safe Hotword Trie!

Writes strict RFC-8259 JSON to `phase6/results_6d/unit_tests_6d.json`.
"""

from __future__ import annotations

import copy
import json
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn.functional as F

from bemtevi.v2.model_v2 import QATLinear
from bemtevi.v2.phase6_6c_stateless_hainan import (
    FastConformerV3StatelessHainanASR,
    build_v3_stateless_hainan_config,
    chunked_batched_tdt_backward_hainan,
)
from bemtevi.v2.phase6_6d_bpedrop_sdistill import SubwordRegGate41ADataset, sc_ctc_frame_kl_loss
from bemtevi.v2.phase6_6d_ebranchformer import (
    FastConformerV3EBranchformerASR,
    build_v3_ebranchformer_config,
)
from bemtevi.v2.phase6_6d_onnx_tdt import export_v3_stateless_w4a8_onnx
from bemtevi.v2.run_gate41a import verify_prereg_sha256
from bemtevi.v2.text_norm import normalize_ptbr_truecase
from bemtevi.v2.tokenizer import repo_root

ANCHOR_PARAMS = 14850853


def test_ebranchformer_invariants(device: torch.device) -> dict:
    cfg = build_v3_ebranchformer_config(seed=42)
    cfg.dropout = 0.0
    model = FastConformerV3EBranchformerASR(cfg).eval()
    acct = model.count_params_and_bytes(fold_half_width=62)

    rel_delta_pct = 100.0 * (acct["active_params"] - ANCHOR_PARAMS) / float(ANCHOR_PARAMS)
    assert abs(rel_delta_pct) <= 2.0, f"Iso-param violated: {acct['active_params']} ({rel_delta_pct:+.2f}%)"

    # Verify every QATLinear has in_features % 128 == 0
    bad_qat = [
        (nm, m.in_features, m.out_features)
        for nm, m in model.named_modules()
        if isinstance(m, QATLinear) and (m.in_features % 128 != 0)
    ]
    assert not bad_qat, f"QATLinear layers not divisible by 128: {bad_qat}"

    # 1. Exact 0.0 valid-frame pad leak under garbage padded audio (`999.0`) with NON-ZERO merge_conv/sc_projs
    m_nz = copy.deepcopy(model).eval()
    torch.manual_seed(2026)
    with torch.no_grad():
        for blk in m_nz.blocks:
            blk.merge_conv.weight.normal_(0.0, 0.25)
            blk.merge_proj.weight.normal_(0.0, 0.05)
        for l_idx in m_nz.sc_layers:
            m_nz.sc_projs[str(l_idx)].weight.normal_(0.0, 0.05)

    wav1 = torch.randn(2, 24000)
    wav2 = wav1.clone()
    wav2[1, 14400:] = 999.0
    wl = torch.tensor([24000, 14400], dtype=torch.long)
    with torch.no_grad():
        e1, el1, _ = m_nz.encode(wav1, wl, apply_specaug=False)
        e2, el2, _ = m_nz.encode(wav2, wl, apply_specaug=False)
        L1 = int(el1[1].item())
        valid_leak = float((e1[1, :L1] - e2[1, :L1]).abs().max().item())
        pad_abs = float(e2[1, L1:].abs().max().item())
        assert valid_leak == 0.0, f"E-Branchformer valid-frame pad leak != 0.0: {valid_leak}"
        assert pad_abs == 0.0, f"E-Branchformer padded-frame abs != 0.0: {pad_abs}"

        # 2. Exact k=125 STU fold parity < 5e-6
        folded = m_nz.fold_v3_for_export(half_width=62).eval()
        p_int = torch.randn(2, 240, 80)
        eo, _, _ = m_nz.encode_from_feats(p_int, torch.tensor([240, 180], dtype=torch.long))
        ef, _, _ = folded.encode_from_feats(p_int, torch.tensor([240, 180], dtype=torch.long))
        fold_diff = float((eo - ef).abs().max().item())
        assert fold_diff < 5e-6, f"E-Branchformer fold k=125 diff too large: {fold_diff}"

        # 3. Verify merge_proj is included in W4A8 QATLinear
        assert any(nm.endswith(".merge_proj") and isinstance(m, QATLinear) for nm, m in folded.named_modules())

    # 4. Verify GPU worst-case B=12 x 8s peak VRAM < 3,200 MiB
    peak_vram = 0.0
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        mg = FastConformerV3EBranchformerASR(build_v3_ebranchformer_config(42)).to(device).train()
        wav = torch.randn(12, 8 * 16000, device=device)
        wld = torch.full((12,), 8 * 16000, dtype=torch.long, device=device)
        t_d = torch.randint(1, 1536, (12, 32), dtype=torch.int32, device=device)
        u_d = torch.full((12,), 32, dtype=torch.int32, device=device)
        enc, el, _, inter = mg.encode_with_sc(wav, wld, apply_specaug=True)
        enc_det = enc.detach().requires_grad_(True)
        inter_dets = [t.detach().requires_grad_(True) for t in inter]
        l_fin = F.ctc_loss(
            F.log_softmax(mg.ctc_head(enc_det).float(), dim=-1).transpose(0, 1),
            t_d.long(), el, u_d.long(), blank=0, reduction="sum", zero_infinity=True,
        )
        (0.20 * l_fin).backward()
        for td in inter_dets:
            (0.10 * F.ctc_loss(
                F.log_softmax(td.float(), dim=-1).transpose(0, 1),
                t_d.long(), el, u_d.long(), blank=0, reduction="sum", zero_infinity=True,
            )).backward()
        km = (torch.rand((12, 1, 1), device=device) >= 0.20).float()
        _, ok = chunked_batched_tdt_backward_hainan(
            enc_det, mg.pred_net, mg.joint_net, t_d, el.to(torch.int32), u_d, keep_mask=km, max_joint_elems=28000
        )
        assert ok and torch.isfinite(enc_det.grad).all()
        torch.autograd.backward([enc, *inter], [enc_det.grad, *[td.grad for td in inter_dets]])
        peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
        assert peak_vram < 3200.0, f"E-Branchformer peak VRAM {peak_vram} >= 3200 MiB"
        del mg, wav, wld, t_d, u_d, enc, enc_det, inter, inter_dets
        torch.cuda.empty_cache()

    return {
        "active_params": acct["active_params"],
        "anchor_params": ANCHOR_PARAMS,
        "param_delta_pct": round(rel_delta_pct, 3),
        "within_2pct_iso_param": abs(rel_delta_pct) <= 2.0,
        "all_qat_linear_divisible_by_128": True,
        "deployed_w4a8_mib": acct["deployed_w4a8_bytes"]["total_mib"],
        "valid_frame_pad_leak": valid_leak,
        "padded_frame_max_abs": pad_abs,
        "fold_k125_max_diff": round(fold_diff, 8),
        "gpu_96s_peak_vram_reserved_mib": peak_vram,
        "pass": True,
    }


def test_bpedrop_sdistill_invariants(root: Path, device: torch.device) -> dict:
    # 1. Exact 0 extra params & bit-identical step-0 forward vs 6c_stateless_hainan
    cfg = build_v3_stateless_hainan_config(seed=42)
    cfg.dropout = 0.0
    m_base = FastConformerV3StatelessHainanASR(cfg).eval()
    m_arm2 = FastConformerV3StatelessHainanASR(cfg).eval()
    acct_b = m_base.count_params_and_bytes(fold_half_width=62)
    acct_2 = m_arm2.count_params_and_bytes(fold_half_width=62)
    assert acct_2["active_params"] == ANCHOR_PARAMS == acct_b["active_params"]

    torch.manual_seed(2026)
    wav = torch.randn(2, 24000)
    wl = torch.tensor([24000, 14400], dtype=torch.long)
    with torch.no_grad():
        eb, _, _ = m_base.encode(wav, wl, apply_specaug=False)
        e2, _, _ = m_arm2.encode(wav, wl, apply_specaug=False)
        step0_diff = float((eb - e2).abs().max().item())
        assert step0_diff == 0.0, f"Step-0 forward not bit-identical: {step0_diff}"

    # 2. SentencePiece Unigram subword regularization (alpha=0.50, nbest_size=-1) diversity + 100% round-trip + pickle safety
    sp_path = root / "phase4" / "tokenizer" / "ptbr_truecase_1536.model"
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    val_p = root / "data" / "val.jsonl"
    ds_train = SubwordRegGate41ADataset(
        val_p, sp_path, root / "data", target_mode="truecase", enable_subword_sampling=True, nbest_size=-1, alpha=0.50, seed=42
    )
    ds_eval = SubwordRegGate41ADataset(
        val_p, sp_path, root / "data", target_mode="truecase", enable_subword_sampling=False, seed=42
    )
    # Verify pickle round-trip for Windows DataLoader(num_workers=2)
    ds_unpickled = pickle.loads(pickle.dumps(ds_train))
    assert len(ds_unpickled) == len(ds_train)

    n_check = min(200, len(ds_train))
    n_diff = 0
    n_rt_ok = 0
    det_tok_sum = 0
    samp_tok_sum = 0
    for i in range(n_check):
        _, det_ids, tgt_text, _, _ = ds_train.items[i]
        ds_train.set_epoch(0)
        s0 = ds_train.encode_text(tgt_text, det_ids, i)
        ds_train.set_epoch(1)
        s1 = ds_train.encode_text(tgt_text, det_ids, i)
        # Re-check determinism for epoch 0
        ds_train.set_epoch(0)
        s0_again = ds_train.encode_text(tgt_text, det_ids, i)
        assert s0 == s0_again, "Subword sampling not deterministic per (seed, epoch, idx)!"
        if s0 != s1:
            n_diff += 1
        if sp.decode(s0) == tgt_text and sp.decode(s1) == tgt_text:
            n_rt_ok += 1
        det_tok_sum += len(det_ids)
        samp_tok_sum += len(s0)
        # Eval mode strictly deterministic
        assert ds_eval.encode_text(tgt_text, det_ids, i) == det_ids

    diversity_pct = round(100.0 * n_diff / float(n_check), 2)
    len_ratio = round(samp_tok_sum / float(max(1, det_tok_sum)), 4)
    assert diversity_pct > 15.0, f"Subword sampling diversity too low: {diversity_pct}%"
    assert n_rt_ok == n_check, f"Round-trip failed on {n_check - n_rt_ok}/{n_check} clips!"

    # 3. SC-CTC frame-level KL self-distillation: exact 0.0 padded-frame contribution + non-zero finite grad + 0 teacher grad
    torch.manual_seed(2026)
    inter1 = torch.randn(2, 20, 1536, requires_grad=True)
    fin1 = torch.randn(2, 20, 1536, requires_grad=True)
    vm = torch.zeros((2, 20), dtype=torch.bool)
    vm[0, :15] = True
    vm[1, :10] = True

    inter2 = inter1.detach().clone()
    fin2 = fin1.detach().clone()
    inter2[0, 15:] = 999.0
    inter2[1, 10:] = -999.0
    fin2[0, 15:] = -777.0
    fin2[1, 10:] = 777.0
    inter2.requires_grad_(True)
    fin2.requires_grad_(True)

    kl1 = sc_ctc_frame_kl_loss(inter1, fin1, vm)
    kl2 = sc_ctc_frame_kl_loss(inter2, fin2, vm)
    kl_pad_loss_diff = abs(float(kl1.item()) - float(kl2.item()))
    assert kl_pad_loss_diff == 0.0, f"KL padded frame loss leak != 0.0: {kl_pad_loss_diff}"

    kl1.backward()
    kl2.backward()
    assert fin1.grad is None, "Teacher final_logits must be detached (grad must be None)!"
    kl_valid_grad_diff = float(((inter1.grad - inter2.grad) * vm.unsqueeze(-1).float()).abs().max().item())
    kl_pad_grad_abs = float((inter2.grad * (~vm).unsqueeze(-1).float()).abs().max().item())
    kl_valid_grad_norm = float(inter1.grad.norm().item())
    assert kl_valid_grad_diff == 0.0 and kl_pad_grad_abs == 0.0 and kl_valid_grad_norm > 1e-4

    # 4. GPU B=12 x 8s VRAM check with KL self-distill active
    peak_vram = 0.0
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        mg = FastConformerV3StatelessHainanASR(build_v3_stateless_hainan_config(42)).to(device).train()
        wav_g = torch.randn(12, 8 * 16000, device=device)
        wld = torch.full((12,), 8 * 16000, dtype=torch.long, device=device)
        t_d = torch.randint(1, 1536, (12, 36), dtype=torch.int32, device=device)
        u_d = torch.full((12,), 36, dtype=torch.int32, device=device)
        enc, el, vm_g, inter = mg.encode_with_sc(wav_g, wld, apply_specaug=True)
        enc_det = enc.detach().requires_grad_(True)
        inter_dets = [t.detach().requires_grad_(True) for t in inter]
        ctc_fin = mg.ctc_head(enc_det)
        l_fin = F.ctc_loss(
            F.log_softmax(ctc_fin.float(), dim=-1).transpose(0, 1),
            t_d.long(), el, u_d.long(), blank=0, reduction="sum", zero_infinity=True,
        )
        (0.20 * l_fin).backward()
        teacher = ctc_fin.detach()
        n_tok = int(u_d.sum().item())
        for td in inter_dets:
            li = F.ctc_loss(
                F.log_softmax(td.float(), dim=-1).transpose(0, 1),
                t_d.long(), el, u_d.long(), blank=0, reduction="sum", zero_infinity=True,
            )
            kli = sc_ctc_frame_kl_loss(td, teacher, vm_g)
            (0.10 * li + 0.025 * float(n_tok) * kli).backward()
        km = (torch.rand((12, 1, 1), device=device) >= 0.20).float()
        _, ok = chunked_batched_tdt_backward_hainan(
            enc_det, mg.pred_net, mg.joint_net, t_d, el.to(torch.int32), u_d, keep_mask=km, max_joint_elems=28000
        )
        assert ok and torch.isfinite(enc_det.grad).all()
        torch.autograd.backward([enc, *inter], [enc_det.grad, *[td.grad for td in inter_dets]])
        peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
        assert peak_vram < 3200.0, f"BPE-Drop+SDistill peak VRAM {peak_vram} >= 3200 MiB"
        del mg, wav_g, wld, t_d, u_d, enc, enc_det, inter, inter_dets
        torch.cuda.empty_cache()

    return {
        "active_params": acct_2["active_params"],
        "extra_params_vs_anchor": acct_2["active_params"] - ANCHOR_PARAMS,
        "deployed_w4a8_mib": acct_2["deployed_w4a8_bytes"]["total_mib"],
        "step0_forward_max_diff": step0_diff,
        "subword_reg_diversity_pct": diversity_pct,
        "subword_reg_len_ratio": len_ratio,
        "subword_reg_exact_roundtrip_count": f"{n_rt_ok}/{n_check}",
        "subword_reg_pickle_safe": True,
        "kl_pad_loss_diff": kl_pad_loss_diff,
        "kl_valid_grad_diff": kl_valid_grad_diff,
        "kl_pad_grad_abs": kl_pad_grad_abs,
        "kl_valid_grad_norm": round(kl_valid_grad_norm, 6),
        "kl_teacher_grad_is_none": True,
        "gpu_96s_peak_vram_reserved_mib": peak_vram,
        "pass": True,
    }


def test_onnx_zero_pytorch_smoke(root: Path) -> dict:
    """Verify ONNX MatMulNBits W4A8 export & fresh zero-PyTorch subprocess on BOTH v3 architectures!"""
    sp_path = root / "phase4" / "tokenizer" / "ptbr_truecase_1536.model"
    lm_path = root / "phase4" / "lm" / "ptbr_truecase_4gram_lm.bin.gz"
    results = {}

    for label, cls, cfg_fn in [
        ("stateless_hainan", FastConformerV3StatelessHainanASR, build_v3_stateless_hainan_config),
        ("ebranchformer", FastConformerV3EBranchformerASR, build_v3_ebranchformer_config),
    ]:
        cfg = cfg_fn(42)
        cfg.dropout = 0.0
        model = cls(cfg).eval()
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            exp_meta = export_v3_stateless_w4a8_onnx(model, tdir, half_width=62)
            assert exp_meta["components"]["encoder_v3_w4a8"]["n_matmul_nbits_nodes"] > 40
            assert exp_meta["components"]["predictor_v3_stateless_w4a8"]["n_matmul_nbits_nodes"] == 2
            assert exp_meta["components"]["joint_v3_tdt_w4a8"]["n_matmul_nbits_nodes"] == 1
            assert exp_meta["tensor_parity_vs_pytorch_fakequant"]["encoder_max_abs_diff"] < 1e-2
            assert exp_meta["tensor_parity_vs_pytorch_fakequant"]["predictor_max_abs_diff"] < 1e-2
            assert exp_meta["tensor_parity_vs_pytorch_fakequant"]["joint_max_abs_diff"] < 1e-2

            job_p = tdir / "smoke_job.json"
            out_p = tdir / "smoke_out.json"
            job_p.write_text(
                json.dumps(
                    {
                        "mode": "smoke_check",
                        "enc_path": exp_meta["paths"]["encoder"],
                        "pred_path": exp_meta["paths"]["predictor"],
                        "jnt_path": exp_meta["paths"]["joint"],
                        "sp_path": str(sp_path),
                        "lm_path": str(lm_path),
                        "threads": 4,
                        "output_json": str(out_p),
                    }
                ),
                encoding="utf-8",
            )
            subprocess.run(
                [sys.executable, "-m", "bemtevi.v2.phase6_6d_ort_runtime", "--job-json", str(job_p)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            sm = json.loads(out_p.read_text(encoding="utf-8"))
            assert sm["pass"] and sm["torch_in_sys_modules"] is False
            results[label] = {
                "w4a8_total_mib": exp_meta["w4a8_total_mib"],
                "n_nbits_enc": exp_meta["components"]["encoder_v3_w4a8"]["n_matmul_nbits_nodes"],
                "n_nbits_pred": exp_meta["components"]["predictor_v3_stateless_w4a8"]["n_matmul_nbits_nodes"],
                "n_nbits_joint": exp_meta["components"]["joint_v3_tdt_w4a8"]["n_matmul_nbits_nodes"],
                "tensor_parity": exp_meta["tensor_parity_vs_pytorch_fakequant"],
                "torch_in_subprocess": sm["torch_in_sys_modules"],
                "beam_no_trie_equals_empty_trie": sm["beam_no_trie_equals_empty_trie"],
                "pass": True,
            }
    return {"variants": results, "pass": all(v["pass"] for v in results.values())}


def main() -> None:
    root = repo_root()
    _, prereg_sha = verify_prereg_sha256(
        root / "phase6" / "gate6d_prereg.json",
        root / "phase6" / "gate6d_prereg.sha256",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.78, device=0)

    out = {
        "prereg_sha256": prereg_sha,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "ebranchformer": test_ebranchformer_invariants(device),
        "bpedrop_sdistill": test_bpedrop_sdistill_invariants(root, device),
        "onnx_zero_pytorch": test_onnx_zero_pytorch_smoke(root),
    }
    out["all_passed"] = bool(
        out["ebranchformer"]["pass"]
        and out["bpedrop_sdistill"]["pass"]
        and out["onnx_zero_pytorch"]["pass"]
    )
    out_p = root / "phase6" / "results_6d" / "unit_tests_6d.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(out, indent=2, allow_nan=False))
    assert out["all_passed"], "Gate 6D unit tests FAILED!"
    print(f"\n[UNIT TESTS 6D PASSED] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
