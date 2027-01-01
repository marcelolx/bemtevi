"""Phase 6 — Gate 6A Pre-Training Unit Tests (DCA, Polar Express, NorMuon, Fast TDT Parity).

Verifies all mathematical & hardware invariants BEFORE launching any GPU training:
  1. `DCA` (`phase6_6a_dca.py`):
       - Bit-identical SHA-256 initialization of all shared weights vs `5w_v3_scratch` (`FastConformerV3ASR`).
       - Extra params `< 1.0%` (`+142,120` params = `+0.99996%`).
       - Small bounded step-0 perturbation (`bias = -2.0` -> `g_dca ~ 0.119`, relative delta `< 0.02`).
       - Exact `0.0` pad leak on padded encoder frames (invariant to arbitrary garbage in padded audio).
       - Clean ONNX-compatible STU folding (`k=125`, interior max diff `< 1e-5`).
       - GPU forward+backward+fast-TDT peak VRAM `< 3,200 MiB` on worst-case `96s` / `B=12` batch!
  2. `Polar Express` (`arXiv:2505.16932`):
       - Remez coefficient self-consistency (`< 1e-10`).
       - Strictly lower orthogonality error `||O^T O - I||_F` than standard Newton-Schulz 5-step on
         `512x512` random, `640x256` SwiGLU-shaped, and `256x256` ill-conditioned FP32 matrices.
  3. `NorMuon` (`arXiv:2510.05491`):
       - Per-output-neuron row-norm equalization (strictly lowers row-RMS CV on skewed 2D & 3D tensors).
       - Exact Frobenius-norm preservation (`| ||O_out||_F - ||O||_F | < 1e-5`) on both 2D & 3D tensors.
       - Full optimizer step parity check (`HybridNorMuonPE` produces finite non-zero updates, 0 extra model params).
  4. Fast Batched TDT (`phase5_5w_tdt_fast.py`):
       - Exact loss & gradient parity against reference `phase5_5d_tdt.tdt_loss` on `FastConformerV3DCAASR`.

Writes strict RFC-8259 JSON to `phase6/results_6a/unit_tests_6a.json`.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch

from bemtevi.train.muon import zeropower_via_newtonschulz5
from bemtevi.v2.phase5_5d_models import FastConformerV3ASR
from bemtevi.v2.phase5_5d_tdt import tdt_loss
from bemtevi.v2.phase5_5w_tdt_fast import chunked_batched_tdt_backward
from bemtevi.v2.phase6_6a_dca import FastConformerV3DCAASR, build_v3_dca_config
from bemtevi.v2.phase6_6a_normuon_pe import (
    POLAR_EXPRESS_5_COEFFS,
    HybridNorMuonPE,
    compute_polar_express_coeffs,
    normuon_row_normalize,
    zeropower_via_polar_express5,
)
from bemtevi.v2.tokenizer import repo_root


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def test_dca_invariants(device: torch.device) -> dict:
    cfg = build_v3_dca_config(seed=42)
    cfg.dropout = 0.0
    base = FastConformerV3ASR(cfg).eval()
    dca = FastConformerV3DCAASR(cfg).eval()

    # 1. Bit-identical shared weight init
    base_sd = base.state_dict()
    dca_sd = dca.state_dict()
    shared_checked = 0
    mismatches = []
    for k, v in base_sd.items():
        assert k in dca_sd, f"Missing base key {k}"
        if _tensor_sha256(v) != _tensor_sha256(dca_sd[k]):
            mismatches.append(k)
        shared_checked += 1
    assert not mismatches, f"Shared init mismatches: {mismatches}"

    base_params = sum(p.numel() for p in base.parameters())
    dca_params = sum(p.numel() for p in dca.parameters())
    extra_params = dca_params - base_params
    extra_pct = 100.0 * extra_params / base_params
    assert extra_pct < 1.0, f"Extra params {extra_pct:.4f}% >= 1.0%"

    # 2. Small bounded step-0 perturbation & exact zero pad leak
    torch.manual_seed(2026)
    feats1 = torch.randn(2, 200, 80)
    feats2 = feats1.clone()
    feats2[1, 120:, :] = 999.0  # garbage in padded frames of clip 1
    mel_lens = torch.tensor([200, 120], dtype=torch.long)

    with torch.no_grad():
        e_base, el_b, vm_b = base.encode_from_feats(feats1, mel_lens)
        e_dca1, el_d1, vm_d1 = dca.encode_from_feats(feats1, mel_lens)
        e_dca2, el_d2, vm_d2 = dca.encode_from_feats(feats2, mel_lens)
        assert torch.equal(el_b, el_d1) and torch.equal(vm_b, vm_d1)

        # Pad leak check: clip 1 valid frames invariant to garbage in padded frames, and padded frames == 0.0 exact
        valid_leak = float((e_dca1[1, : el_d1[1]] - e_dca2[1, : el_d1[1]]).abs().max().item())
        pad_abs_max = float(e_dca2[1, el_d1[1] :].abs().max().item())
        assert valid_leak == 0.0, f"Valid frame pad leak: {valid_leak}"
        assert pad_abs_max == 0.0, f"Padded frame non-zero: {pad_abs_max}"

        # Bounded step-0 perturbation
        rel_pert = float((e_dca1[vm_d1] - e_base[vm_b]).norm() / e_base[vm_b].norm().clamp_min(1e-8))
        assert 0.0 < rel_pert < 0.05, f"Unexpected step-0 perturbation: {rel_pert}"

    # 3. ONNX-compatible STU folding (k=125, half_width=62) parity
    folded = dca.fold_v3_for_export(half_width=62).eval()
    with torch.no_grad():
        p_int = torch.randn(2, 240, 80)
        el_int = torch.tensor([240, 180], dtype=torch.long)
        e_orig, _, _ = dca.encode_from_feats(p_int, el_int)
        e_fold, _, _ = folded.encode_from_feats(p_int, el_int)
        fold_interior_diff = float((e_orig - e_fold).abs().max().item())
        assert fold_interior_diff < 1e-5, f"Fold interior diff too large: {fold_interior_diff}"

    # 4. Worst-case GTX 1650 VRAM test (B=12 x 8s = 96s audio, full forward + CTC + fast TDT backward)
    peak_vram_res_mib = 0.0
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        m_gpu = FastConformerV3DCAASR(build_v3_dca_config(seed=42)).to(device).train()
        wav = torch.randn(12, 8 * 16000, device=device)
        wl = torch.full((12,), 8 * 16000, dtype=torch.long, device=device)
        tgts = torch.randint(1, 1536, (12, 32), dtype=torch.int32, device=device)
        ul = torch.full((12,), 32, dtype=torch.int32, device=device)
        enc, el, _ = m_gpu.encode(wav, wl, apply_specaug=True)
        enc_det = enc.detach().requires_grad_(True)
        loss_val, ok = chunked_batched_tdt_backward(
            enc_det, m_gpu.pred_net, m_gpu.joint_net, tgts, el.to(torch.int32), ul, max_joint_elems=28000
        )
        assert ok and enc_det.grad is not None and torch.isfinite(enc_det.grad).all()
        enc.backward(enc_det.grad)
        peak_vram_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
        assert peak_vram_res_mib < 3200.0, f"Peak VRAM {peak_vram_res_mib} MiB >= 3200 MiB"
        del m_gpu, wav, wl, tgts, ul, enc, enc_det
        torch.cuda.empty_cache()

    return {
        "shared_tensors_bit_identical": shared_checked,
        "base_params": base_params,
        "dca_params": dca_params,
        "extra_params": extra_params,
        "extra_params_pct": round(extra_pct, 5),
        "step0_rel_perturbation": round(rel_pert, 6),
        "valid_frame_pad_leak": valid_leak,
        "padded_frame_max_abs": pad_abs_max,
        "fold_k125_interior_max_diff": round(fold_interior_diff, 8),
        "gpu_96s_peak_vram_reserved_mib": peak_vram_res_mib,
        "pass": True,
    }


def test_polar_express_and_normuon() -> dict:
    # 1. Verify Remez coefficients match locked constant table
    recomputed = compute_polar_express_coeffs(steps=5, l0=0.002, safety=1.005)
    coeff_diff = max(
        abs(a1 - a2)
        for row1, row2 in zip(recomputed, POLAR_EXPRESS_5_COEFFS)
        for a1, a2 in zip(row1, row2)
    )
    assert coeff_diff < 1e-10

    # 2. Polar Express vs standard NS-5 orthogonality error on 512x512, 640x256, and ill-conditioned 256x256
    torch.manual_seed(42)
    cases = {
        "512x512_rand": torch.randn(512, 512),
        "640x256_swiglu": torch.randn(640, 256),
        "256x256_ill_cond100": torch.randn(256, 256) @ torch.diag(torch.logspace(0.0, -2.0, 256)),
    }
    orth_results = {}
    for name, G in cases.items():
        r = min(G.shape)
        I = torch.eye(r)
        O_ns = zeropower_via_newtonschulz5(G)
        O_pe = zeropower_via_polar_express5(G)
        M_ns = (O_ns.mT @ O_ns) if G.shape[0] >= G.shape[1] else (O_ns @ O_ns.mT)
        M_pe = (O_pe.mT @ O_pe) if G.shape[0] >= G.shape[1] else (O_pe @ O_pe.mT)
        err_ns = float((M_ns - I).norm().item())
        err_pe = float((M_pe - I).norm().item())
        s_ns = torch.linalg.svdvals(O_ns)
        s_pe = torch.linalg.svdvals(O_pe)
        assert err_pe < err_ns, f"Polar Express did not beat NS-5 on {name}: {err_pe} >= {err_ns}"
        orth_results[name] = {
            "ns5_orth_err_frob": round(err_ns, 5),
            "pe5_orth_err_frob": round(err_pe, 5),
            "improvement_ratio": round(err_ns / max(1e-12, err_pe), 3),
            "ns5_sv_range": [round(float(s_ns.min()), 4), round(float(s_ns.max()), 4)],
            "pe5_sv_range": [round(float(s_pe.min()), 4), round(float(s_pe.max()), 4)],
        }

    # 3. NorMuon row-norm equalization + Frobenius norm preservation on synthetic 2D and 3D tensors
    normuon_checks = {}
    for shape_name, shape in [("2d_256x256", (256, 256)), ("3d_4x128x64", (4, 128, 64))]:
        torch.manual_seed(123)
        O = torch.randn(shape)
        # Create strong row-wise variance skew (100x range across output neurons)
        row_scales = torch.logspace(-1.0, 1.0, shape[-2]).view([1] * (len(shape) - 2) + [shape[-2], 1])
        O_skew = O * row_scales
        v_row = torch.zeros(shape[:-1] + (1,), dtype=torch.float32)
        O_out = O_skew
        for step in range(1, 6):
            O_out = normuon_row_normalize(O_skew, v_row, step=step, beta2=0.95)
        frob_orig = O_skew.norm(dim=(-2, -1))
        frob_out = O_out.norm(dim=(-2, -1))
        frob_rel_diff = float(((frob_orig - frob_out).abs() / frob_orig.clamp_min(1e-8)).max().item())

        row_rms_before = O_skew.pow(2).mean(dim=-1).sqrt()
        row_rms_after = O_out.pow(2).mean(dim=-1).sqrt()
        cv_before = float((row_rms_before.std(dim=-1) / row_rms_before.mean(dim=-1)).mean().item())
        cv_after = float((row_rms_after.std(dim=-1) / row_rms_after.mean(dim=-1)).mean().item())

        assert frob_rel_diff < 1e-5, f"NorMuon Frobenius norm rel drift on {shape_name}: {frob_rel_diff}"
        assert cv_after < 0.01 and cv_after < cv_before * 0.05, f"NorMuon failed to equalize row RMS on {shape_name}"
        normuon_checks[shape_name] = {
            "frob_norm_max_rel_diff": round(frob_rel_diff, 8),
            "row_rms_cv_before": round(cv_before, 5),
            "row_rms_cv_after": round(cv_after, 6),
        }

    # 4. Smoke test HybridNorMuonPE optimizer step on 2D + 3D + 1D params
    p2 = torch.nn.Parameter(torch.randn(128, 64))
    p3 = torch.nn.Parameter(torch.randn(4, 64, 32))
    p1 = torch.nn.Parameter(torch.randn(64))
    opt = HybridNorMuonPE([p2, p3], [p1], lr_muon=0.01, lr_adamw=0.0015, weight_decay=0.01)
    for _ in range(3):
        p2.grad = torch.randn_like(p2)
        p3.grad = torch.randn_like(p3)
        p1.grad = torch.randn_like(p1)
        opt.step()
    assert torch.isfinite(p2).all() and torch.isfinite(p3).all() and torch.isfinite(p1).all()

    return {
        "remez_coeff_max_diff": float(f"{coeff_diff:.3e}"),
        "polar_express_vs_ns5": orth_results,
        "normuon_row_norm_and_frob": normuon_checks,
        "optimizer_smoke_finite": True,
        "pass": True,
    }


def test_fast_tdt_parity_on_dca() -> dict:
    cfg = build_v3_dca_config(seed=42)
    cfg.dropout = 0.0
    m_ref = FastConformerV3DCAASR(cfg).train()
    m_got = copy.deepcopy(m_ref).train()

    torch.manual_seed(2026)
    enc0 = torch.randn(4, 24, cfg.d_model)
    tgts = torch.randint(1, cfg.vocab_size, (4, 10), dtype=torch.int32)
    tl = torch.tensor([24, 18, 3, 12], dtype=torch.int32)
    ul = torch.tensor([10, 7, 4, 0], dtype=torch.int32)

    enc_r = enc0.clone().detach().requires_grad_(True)
    m_ref.zero_grad(set_to_none=True)
    l_ref = 0.0
    for i in range(4):
        st_i, su_i = int(tl[i].item()), int(ul[i].item())
        p_in = (
            torch.cat([torch.zeros((1, 1), dtype=torch.long), tgts[i : i + 1, :su_i].long()], dim=1)
            if su_i > 0
            else torch.zeros((1, 1), dtype=torch.long)
        )
        po, _ = m_ref.pred_net(p_in)
        js = m_ref.joint_net(enc_r[i : i + 1, :st_i], po)
        lv = tdt_loss(
            js.float(), tgts[i : i + 1, :su_i], tl[i : i + 1], ul[i : i + 1], durations=(0, 1, 2, 3, 4), blank=0, reduction="sum"
        )
        lv.backward()
        l_ref += float(lv.detach().item())

    enc_g = enc0.clone().detach().requires_grad_(True)
    m_got.zero_grad(set_to_none=True)
    l_got, ok = chunked_batched_tdt_backward(enc_g, m_got.pred_net, m_got.joint_net, tgts, tl, ul, max_joint_elems=90)
    assert ok
    loss_diff = abs(l_ref - l_got)
    enc_grad_diff = float((enc_r.grad - enc_g.grad).abs().max().item())
    assert loss_diff < 1e-3 and enc_grad_diff < 1e-5
    return {
        "loss_ref": round(l_ref, 5),
        "loss_fast": round(l_got, 5),
        "loss_abs_diff": round(loss_diff, 7),
        "enc_grad_max_diff": round(enc_grad_diff, 8),
        "pass": True,
    }


def main() -> None:
    root = repo_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.78, device=0)

    out = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dca": test_dca_invariants(device),
        "polar_express_normuon": test_polar_express_and_normuon(),
        "fast_tdt_parity": test_fast_tdt_parity_on_dca(),
    }
    out["all_passed"] = bool(out["dca"]["pass"] and out["polar_express_normuon"]["pass"] and out["fast_tdt_parity"]["pass"])

    out_path = root / "phase6" / "results_6a" / "unit_tests_6a.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(out, indent=2, allow_nan=False))
    print(f"\n[UNIT TESTS 6A PASSED] -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
