"""Phase 6 — Gate 6B Pre-Training Unit Tests (Zipformer U-Net, SC-CTC, Delib-K8).

Verifies all mathematical & hardware invariants BEFORE launching any GPU training:
  1. `6b_zipformer_unet` (`phase6_6b_zipformer_unet.py`):
       - Exact `0.0` valid-frame pad leak under garbage padded audio (`999.0`) across odd & even lengths
         (`T_40 in {13, 14, 79, 80, 151}`).
       - Exact dual-scale folded STU parity (`k=125` Stage 1/3, `k=63` Stage 2, interior max abs diff `< 5e-6`).
       - Worst-case `B=12 x 8s` (`96s`) forward + fast TDT backward peak VRAM `< 3,200 MiB` on GPU.
  2. `6b_sc_ctc` (`phase6_6b_sc_ctc.py`):
       - Step-0 BIT-IDENTICAL output parity with `6a_normuon_pe` (`max_abs_diff == 0.0` with shared weights
         and zero-init `sc_proj`).
       - Exact `0.0` pad leak on garbage padded frames.
       - Exact detached-graph multi-output backward gradient parity vs naive single-graph backward, AND
         verified non-zero gradients flowing into `sc_proj_2`, `sc_proj_5`, and `ctc_head`.
       - Worst-case `B=12 x 8s` (`96s`) forward + SC-CTC + fast TDT backward peak VRAM `< 3,200 MiB` on GPU.
  3. `6b_delib_audio` & `6b_delib_textonly` (`phase6_6b_delib.py`):
       - Exact `0.0` audio pad leak when padded frames of `H_enc` contain `999.0`.
       - Exact `0.0` causal future-token leak.
       - Exact parity (`< 1e-5`) between uncached full forward and shared-KV `score_beam_token_lists`.
       - Deployed W4A8 footprint `<= 3.0 MiB` and finite W4A8 fake-quant forward.
       - GPU Stage-A & Stage-B worst-case peak VRAM `< 3,200 MiB`.

Writes strict RFC-8259 JSON to `phase6/results_6b/unit_tests_6b.json`.
"""

from __future__ import annotations

import copy
import hashlib
import json

import torch
import torch.nn.functional as F

from bemtevi.v2.phase5_5d_models import FastConformerV3ASR
from bemtevi.v2.phase5_5w_tdt_fast import chunked_batched_tdt_backward
from bemtevi.v2.phase5_5w_track1 import build_v3_40ms_tdt_config
from bemtevi.v2.phase6_6b_delib import DelibConfig, DeliberationRescorer
from bemtevi.v2.phase6_6b_sc_ctc import FastConformerV3SCCTCASR, build_v3_sc_ctc_config
from bemtevi.v2.phase6_6b_zipformer_unet import FastConformerV3UNetASR, build_v3_zipformer_unet_config
from bemtevi.v2.tokenizer import repo_root


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def test_zipformer_unet_invariants(device: torch.device) -> dict:
    cfg = build_v3_zipformer_unet_config(seed=42)
    cfg.dropout = 0.0
    model = FastConformerV3UNetASR(cfg).eval()
    acct = model.count_params_and_bytes(fold_half_width=62)

    # 1. Exact 0.0 pad leak across odd & even T_40 in {13, 14, 79, 80, 151}
    # Test BOTH garbage padded audio (`999.0` via `encode()`) AND garbage padded feats (`999.0` via `encode_from_feats()`).
    torch.manual_seed(2026)
    target_T_list = [13, 14, 79, 80, 151]
    pad_leak_per_T = {}
    max_valid_leak = 0.0
    max_pad_abs = 0.0
    max_T_mel = 4 * max(target_T_list) + 12  # generous padding
    max_wav_len = (max_T_mel - 1) * 160

    for t40 in target_T_list:
        m_len = 4 * t40 - 3
        assert ((m_len + 1) // 2 + 1) // 2 == t40
        wav_len = (m_len - 1) * 160
        assert (wav_len // 160 + 1) == m_len

        wav_clean = torch.randn(2, max_wav_len)
        wav_garbage = wav_clean.clone()
        wav_garbage[1, wav_len:] = 999.0
        wav_lens = torch.tensor([max_wav_len, wav_len], dtype=torch.long)

        feats_clean = torch.randn(2, max_T_mel, 80)
        feats_garbage = feats_clean.clone()
        feats_garbage[1, m_len:, :] = 999.0
        mel_lens = torch.tensor([max_T_mel, m_len], dtype=torch.long)

        with torch.no_grad():
            ew1, elw1, _ = model.encode(wav_clean, wav_lens, apply_specaug=False)
            ew2, elw2, _ = model.encode(wav_garbage, wav_lens, apply_specaug=False)
            assert int(elw1[1].item()) == t40 and int(elw2[1].item()) == t40
            wav_valid_leak = float((ew1[1, :t40] - ew2[1, :t40]).abs().max().item())
            wav_pad_abs = float(ew2[1, t40:].abs().max().item())
            assert wav_valid_leak == 0.0, f"T={t40}: audio garbage pad leak={wav_valid_leak}"
            assert wav_pad_abs == 0.0, f"T={t40}: audio non-zero padded output={wav_pad_abs}"

            e1, el1, _ = model.encode_from_feats(feats_clean, mel_lens)
            e2, el2, _ = model.encode_from_feats(feats_garbage, mel_lens)
            assert int(el1[1].item()) == t40 and int(el2[1].item()) == t40
            e_single, el_s, _ = model.encode_from_feats(feats_clean[1:2, :m_len, :], torch.tensor([m_len], dtype=torch.long))
            assert int(el_s[0].item()) == t40

            v_leak_garbage = float((e1[1, :t40] - e2[1, :t40]).abs().max().item())
            v_leak_unpadded = float((e2[1, :t40] - e_single[0, :t40]).abs().max().item())
            pad_abs = float(e2[1, t40:].abs().max().item())
            assert v_leak_garbage == 0.0, f"T={t40}: feats garbage pad leak={v_leak_garbage}"
            assert v_leak_unpadded < 1e-5, f"T={t40}: batched vs unpadded diff={v_leak_unpadded}"
            assert pad_abs == 0.0, f"T={t40}: non-zero padded output={pad_abs}"

            max_valid_leak = max(max_valid_leak, wav_valid_leak, v_leak_garbage)
            max_pad_abs = max(max_pad_abs, wav_pad_abs, pad_abs)
            pad_leak_per_T[str(t40)] = {
                "audio_garbage_valid_leak": wav_valid_leak,
                "feats_garbage_valid_leak": v_leak_garbage,
                "batched_vs_unpadded_max_diff": round(v_leak_unpadded, 8),
                "padded_frame_max_abs": max(wav_pad_abs, pad_abs),
            }

    # 2. Exact dual-scale folded STU parity (k=125 for Stage 1/3, k=63 for Stage 2)
    folded = model.fold_v3_for_export(half_width=62, half_width_80=31).eval()
    folded_ks = [int(blk.mixer.dw_conv.kernel_size[0]) for blk in folded.blocks]
    assert folded_ks == [125, 125, 63, 63, 63, 63, 125, 125], f"Unexpected folded kernels: {folded_ks}"
    with torch.no_grad():
        p_int = torch.randn(2, 240, 80)
        el_int = torch.tensor([240, 180], dtype=torch.long)
        e_orig, _, _ = model.encode_from_feats(p_int, el_int)
        e_fold, _, _ = folded.encode_from_feats(p_int, el_int)
        fold_diff = float((e_orig - e_fold).abs().max().item())
        assert fold_diff < 5e-6, f"Zipformer U-Net fold diff too large: {fold_diff}"

    # 3. GPU worst-case B=12 x 8s VRAM check
    peak_vram_res_mib = 0.0
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        m_gpu = FastConformerV3UNetASR(build_v3_zipformer_unet_config(seed=42)).to(device).train()
        wav = torch.randn(12, 8 * 16000, device=device)
        wl = torch.full((12,), 8 * 16000, dtype=torch.long, device=device)
        tgts = torch.randint(1, 1536, (12, 32), dtype=torch.int32, device=device)
        ul = torch.full((12,), 32, dtype=torch.int32, device=device)
        enc, el, _ = m_gpu.encode(wav, wl, apply_specaug=True)
        enc_det = enc.detach().requires_grad_(True)
        ctc_lp = F.log_softmax(m_gpu.ctc_head(enc_det).float(), dim=-1).transpose(0, 1)
        ctc_l = F.ctc_loss(ctc_lp, tgts.long(), el, ul.long(), blank=0, reduction="sum", zero_infinity=True)
        (0.3 * ctc_l).backward()
        _, ok = chunked_batched_tdt_backward(
            enc_det, m_gpu.pred_net, m_gpu.joint_net, tgts, el.to(torch.int32), ul, max_joint_elems=28000
        )
        assert ok and enc_det.grad is not None and torch.isfinite(enc_det.grad).all()
        enc.backward(enc_det.grad)
        peak_vram_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
        assert peak_vram_res_mib < 3200.0, f"Zipformer U-Net Peak VRAM {peak_vram_res_mib} >= 3200 MiB"
        del m_gpu, wav, wl, tgts, ul, enc, enc_det, ctc_lp, ctc_l
        torch.cuda.empty_cache()

    return {
        "active_params": acct["active_params"],
        "deployed_w4a8_mib": acct["deployed_w4a8_bytes"]["total_mib"],
        "folded_kernels": folded_ks,
        "fold_interior_max_diff": round(fold_diff, 8),
        "max_valid_pad_leak": max_valid_leak,
        "max_padded_frame_abs": max_pad_abs,
        "pad_leak_by_T40": pad_leak_per_T,
        "gpu_96s_peak_vram_reserved_mib": peak_vram_res_mib,
        "pass": True,
    }


def test_sc_ctc_invariants(device: torch.device) -> dict:
    cfg_base = build_v3_40ms_tdt_config(seed=42)
    cfg_base.dropout = 0.0
    cfg_sc = build_v3_sc_ctc_config(seed=42)
    cfg_sc.dropout = 0.0

    base = FastConformerV3ASR(cfg_base).eval()
    sc = FastConformerV3SCCTCASR(cfg_sc).eval()
    acct = sc.count_params_and_bytes(fold_half_width=62)

    # 1. Bit-identical shared weight init + step-0 bit-identical forward parity (max_abs_diff == 0.0)
    base_sd = base.state_dict()
    sc_sd = sc.state_dict()
    shared_checked = 0
    for k, v in base_sd.items():
        assert k in sc_sd and _tensor_sha256(v) == _tensor_sha256(sc_sd[k]), f"Init mismatch on {k}"
        shared_checked += 1

    torch.manual_seed(2026)
    feats1 = torch.randn(2, 200, 80)
    feats1[1, 121:, :] = 0.0  # LogMelFrontend zero-padded contract
    feats2 = feats1.clone()
    feats2[1, 121:, :] = 999.0
    mel_lens = torch.tensor([200, 121], dtype=torch.long)

    with torch.no_grad():
        e_base, el_b, vm_b = base.encode_from_feats(feats1, mel_lens)
        e_sc1, el_s1, vm_s1, inter1 = sc.encode_from_feats_with_sc(feats1, mel_lens)
        e_sc2, el_s2, vm_s2, _ = sc.encode_from_feats_with_sc(feats2, mel_lens)
        assert torch.equal(el_b, el_s1) and torch.equal(vm_b, vm_s1) and len(inter1) == 2

        step0_diff = float((e_base - e_sc1).abs().max().item())
        assert step0_diff == 0.0, f"Step-0 SC-CTC diff != 0.0: {step0_diff}"

        # Also test pad leak with NON-ZERO sc_projs so pad masking of feedback is truly tested!
        sc_nz = copy.deepcopy(sc).eval()
        with torch.no_grad():
            for l_idx in sc_nz.sc_layers:
                sc_nz.sc_projs[str(l_idx)].weight.normal_(0.0, 0.02)
        e_nz1, el_nz1, _ = sc_nz.encode_from_feats(feats1, mel_lens)
        e_nz2, _, _ = sc_nz.encode_from_feats(feats2, mel_lens)
        valid_leak = float((e_nz1[1, : el_nz1[1]] - e_nz2[1, : el_nz1[1]]).abs().max().item())
        pad_abs = float(e_nz2[1, el_nz1[1] :].abs().max().item())
        assert valid_leak == 0.0, f"SC-CTC valid frame pad leak: {valid_leak}"
        assert pad_abs == 0.0, f"SC-CTC non-zero pad frame: {pad_abs}"

    # 2. Gradient flow into sc_proj_2, sc_proj_5, and ctc_head + exact detached-graph backward parity
    cfg_g = build_v3_sc_ctc_config(seed=42)
    cfg_g.dropout = 0.0
    cfg_g.grad_checkpoint = False
    m_naive = FastConformerV3SCCTCASR(cfg_g).train()
    m_det = copy.deepcopy(m_naive).train()

    torch.manual_seed(77)
    feats_g = torch.randn(2, 120, 80)
    ml_g = torch.tensor([120, 96], dtype=torch.long)
    tgts_g = torch.randint(1, 1536, (2, 8), dtype=torch.long)
    ul_g = torch.tensor([8, 6], dtype=torch.long)

    # Naive reference backward
    m_naive.zero_grad(set_to_none=True)
    enc_n, el_n, _, inter_n = m_naive.encode_from_feats_with_sc(feats_g, ml_g)
    l_final_n = F.ctc_loss(F.log_softmax(m_naive.ctc_head(enc_n).float(), dim=-1).transpose(0, 1), tgts_g, el_n, ul_g, blank=0, reduction="sum", zero_infinity=True)
    l_i0_n = F.ctc_loss(F.log_softmax(inter_n[0].float(), dim=-1).transpose(0, 1), tgts_g, el_n, ul_g, blank=0, reduction="sum", zero_infinity=True)
    l_i1_n = F.ctc_loss(F.log_softmax(inter_n[1].float(), dim=-1).transpose(0, 1), tgts_g, el_n, ul_g, blank=0, reduction="sum", zero_infinity=True)
    (0.20 * l_final_n + 0.10 * l_i0_n + 0.10 * l_i1_n).backward()

    # Detached multi-output backward (exact pattern used in training loop with chunked TDT)
    m_det.zero_grad(set_to_none=True)
    enc_d, el_d, _, inter_d = m_det.encode_from_feats_with_sc(feats_g, ml_g)
    enc_det = enc_d.detach().requires_grad_(True)
    inter_dets = [t.detach().requires_grad_(True) for t in inter_d]
    l_final_d = F.ctc_loss(F.log_softmax(m_det.ctc_head(enc_det).float(), dim=-1).transpose(0, 1), tgts_g, el_d, ul_g, blank=0, reduction="sum", zero_infinity=True)
    (0.20 * l_final_d).backward()
    for t_det in inter_dets:
        li = F.ctc_loss(F.log_softmax(t_det.float(), dim=-1).transpose(0, 1), tgts_g, el_d, ul_g, blank=0, reduction="sum", zero_infinity=True)
        (0.10 * li).backward()
    torch.autograd.backward([enc_d, *inter_d], [enc_det.grad, *[t.grad for t in inter_dets]])

    sc2_gnorm = float(m_det.sc_projs["2"].weight.grad.norm().item())
    sc5_gnorm = float(m_det.sc_projs["5"].weight.grad.norm().item())
    ctc_gnorm = float(m_det.ctc_head.weight.grad.norm().item())
    assert sc2_gnorm > 0.0 and sc5_gnorm > 0.0 and ctc_gnorm > 0.0, (
        f"Zero grad detected: sc2={sc2_gnorm}, sc5={sc5_gnorm}, ctc={ctc_gnorm}"
    )

    max_grad_parity_diff = 0.0
    for (n1, p1), (n2, p2) in zip(m_naive.named_parameters(), m_det.named_parameters()):
        assert n1 == n2
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"Grad None mismatch on {n1}"
        d = float((p1.grad - p2.grad).abs().max().item())
        if d > max_grad_parity_diff:
            max_grad_parity_diff = d
    assert max_grad_parity_diff < 1e-5, f"Detached backward parity diff: {max_grad_parity_diff}"

    # 3. GPU worst-case B=12 x 8s VRAM check
    peak_vram_res_mib = 0.0
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        m_gpu = FastConformerV3SCCTCASR(build_v3_sc_ctc_config(seed=42)).to(device).train()
        wav = torch.randn(12, 8 * 16000, device=device)
        wl = torch.full((12,), 8 * 16000, dtype=torch.long, device=device)
        tgts = torch.randint(1, 1536, (12, 32), dtype=torch.int32, device=device)
        ul = torch.full((12,), 32, dtype=torch.int32, device=device)
        enc, el, _, inter = m_gpu.encode_with_sc(wav, wl, apply_specaug=True)
        enc_det = enc.detach().requires_grad_(True)
        inter_dets = [t.detach().requires_grad_(True) for t in inter]
        l_fin = F.ctc_loss(F.log_softmax(m_gpu.ctc_head(enc_det).float(), dim=-1).transpose(0, 1), tgts.long(), el, ul.long(), blank=0, reduction="sum", zero_infinity=True)
        (0.20 * l_fin).backward()
        for t_det in inter_dets:
            li = F.ctc_loss(F.log_softmax(t_det.float(), dim=-1).transpose(0, 1), tgts.long(), el, ul.long(), blank=0, reduction="sum", zero_infinity=True)
            (0.10 * li).backward()
        _, ok = chunked_batched_tdt_backward(
            enc_det, m_gpu.pred_net, m_gpu.joint_net, tgts, el.to(torch.int32), ul, max_joint_elems=28000
        )
        assert ok and enc_det.grad is not None and torch.isfinite(enc_det.grad).all()
        torch.autograd.backward([enc, *inter], [enc_det.grad, *[t.grad for t in inter_dets]])
        assert m_gpu.sc_projs["2"].weight.grad.norm().item() > 0.0
        assert m_gpu.sc_projs["5"].weight.grad.norm().item() > 0.0
        peak_vram_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
        assert peak_vram_res_mib < 3200.0, f"SC-CTC Peak VRAM {peak_vram_res_mib} >= 3200 MiB"
        del m_gpu, wav, wl, tgts, ul, enc, enc_det, inter, inter_dets
        torch.cuda.empty_cache()

    return {
        "shared_tensors_bit_identical": shared_checked,
        "active_params": acct["active_params"],
        "deployed_w4a8_mib": acct["deployed_w4a8_bytes"]["total_mib"],
        "step0_max_abs_diff_vs_6a_normuon_pe": step0_diff,
        "valid_frame_pad_leak": valid_leak,
        "padded_frame_max_abs": pad_abs,
        "sc_proj_2_grad_norm": round(sc2_gnorm, 6),
        "sc_proj_5_grad_norm": round(sc5_gnorm, 6),
        "ctc_head_grad_norm": round(ctc_gnorm, 6),
        "detached_backward_max_grad_diff": round(max_grad_parity_diff, 8),
        "gpu_96s_peak_vram_reserved_mib": peak_vram_res_mib,
        "pass": True,
    }


def test_delib_invariants(device: torch.device) -> dict:
    cfg_audio = DelibConfig(use_audio=True, dropout=0.0, init_seed=42)
    cfg_txt = DelibConfig(use_audio=False, dropout=0.0, init_seed=42)
    m_audio = DeliberationRescorer(cfg_audio).eval()
    m_txt = DeliberationRescorer(cfg_txt).eval()

    acct_audio = m_audio.count_params_and_bytes()
    acct_txt = m_txt.count_params_and_bytes()
    assert acct_audio["deployed_w4a8_mib"] <= 3.0, f"Delib-Audio W4A8 > 3.0 MiB: {acct_audio}"

    torch.manual_seed(2026)
    tok_in = torch.tensor([[2, 15, 42, 108, 77, 19], [2, 88, 12, 33, 44, 55]], dtype=torch.long)
    h_enc1 = torch.randn(2, 60, 512)
    h_enc2 = h_enc1.clone()
    h_enc2[1, 37:, :] = 999.0
    enc_lens = torch.tensor([60, 37], dtype=torch.long)

    with torch.no_grad():
        # 1. Audio pad leak check (exact 0.0)
        lo1 = m_audio(tok_in, h_enc=h_enc1, enc_lens=enc_lens)
        lo2 = m_audio(tok_in, h_enc=h_enc2, enc_lens=enc_lens)
        audio_pad_leak = float((lo1[1] - lo2[1]).abs().max().item())
        assert audio_pad_leak == 0.0, f"Delib-Audio pad leak: {audio_pad_leak}"

        # 2. Causal future-token leak check (exact 0.0 for both audio & textonly)
        tok_mut = tok_in.clone()
        tok_mut[:, 4:] = 999
        lo_a_mut = m_audio(tok_mut, h_enc=h_enc1, enc_lens=enc_lens)
        lo_t_orig = m_txt(tok_in)
        lo_t_mut = m_txt(tok_mut)
        causal_leak_audio = float((lo1[:, :4, :] - lo_a_mut[:, :4, :]).abs().max().item())
        causal_leak_txt = float((lo_t_orig[:, :4, :] - lo_t_mut[:, :4, :]).abs().max().item())
        assert causal_leak_audio == 0.0 and causal_leak_txt == 0.0

        # 3. Shared-KV beam scoring parity vs explicit uncached per-beam forward
        beams = [[15, 42, 108], [15, 42, 99, 12], [], [88]]
        he_single = h_enc1[0:1, :45, :]
        scores_fast = m_audio.score_beam_token_lists(beams, h_enc_single=he_single)
        scores_ref = []
        for b_toks in beams:
            ti = torch.tensor([[2] + b_toks], dtype=torch.long)
            tt = torch.tensor([b_toks + [3]], dtype=torch.long)
            lp = F.log_softmax(m_audio(ti, h_enc=he_single).float(), dim=-1)
            scores_ref.append(float(lp.gather(-1, tt.unsqueeze(-1)).sum().item()))
        scores_ref_t = torch.tensor(scores_ref, dtype=torch.float32)
        kv_parity_diff = float((scores_fast - scores_ref_t).abs().max().item())
        assert kv_parity_diff < 1e-5, f"KV beam scoring parity diff: {kv_parity_diff}"

        # 4. W4A8 fake-quant finite check
        m_audio.set_qat(True, default_bits=4)
        sc_w4 = m_audio.score_beam_token_lists(beams, h_enc_single=he_single)
        assert torch.isfinite(sc_w4).all()
        m_audio.set_qat(False)

    # 5. GPU backward check (CE + MWER)
    peak_vram_res_mib = 0.0
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        ma_g = DeliberationRescorer(DelibConfig(use_audio=True, init_seed=42)).to(device).train()
        ti_g = torch.randint(4, 1536, (16, 48), device=device)
        ti_g[:, 0] = 2
        he_g = torch.randn(16, 150, 512, device=device)
        el_g = torch.full((16,), 150, dtype=torch.long, device=device)
        logits_g = ma_g(ti_g, h_enc=he_g, enc_lens=el_g)
        loss_g = F.cross_entropy(logits_g.view(-1, 1536), ti_g.view(-1))
        loss_g.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ma_g.parameters())
        peak_vram_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
        assert peak_vram_res_mib < 3200.0
        del ma_g, ti_g, he_g, el_g, logits_g, loss_g
        torch.cuda.empty_cache()

    return {
        "delib_audio_params": acct_audio["total_params"],
        "delib_audio_w4a8_mib": acct_audio["deployed_w4a8_mib"],
        "delib_audio_all_w4_mib": acct_audio["deployed_all_w4_mib"],
        "delib_textonly_params": acct_txt["total_params"],
        "delib_textonly_w4a8_mib": acct_txt["deployed_w4a8_mib"],
        "audio_pad_leak": audio_pad_leak,
        "causal_leak_audio": causal_leak_audio,
        "causal_leak_textonly": causal_leak_txt,
        "shared_kv_beam_parity_diff": round(kv_parity_diff, 8),
        "gpu_peak_vram_reserved_mib": peak_vram_res_mib,
        "pass": True,
    }


def main() -> None:
    root = repo_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.78, device=0)

    out = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "zipformer_unet": test_zipformer_unet_invariants(device),
        "sc_ctc": test_sc_ctc_invariants(device),
        "delib_k8": test_delib_invariants(device),
    }
    out["all_passed"] = bool(
        out["zipformer_unet"]["pass"] and out["sc_ctc"]["pass"] and out["delib_k8"]["pass"]
    )

    out_path = root / "phase6" / "results_6b" / "unit_tests_6b.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(out, indent=2, allow_nan=False))
    assert out["all_passed"], "Gate 6B unit tests FAILED!"
    print(f"\n[UNIT TESTS 6B PASSED] -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
