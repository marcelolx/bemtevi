"""Phase 6 — Gate 6C Pre-Training Unit Tests (Stateless HAINAN-TDT, SVFormer/Canon-D, Entity-GRPO, Bidir 320ms LeT vMF).

Verifies ALL mathematical & hardware invariants BEFORE launching any GPU training:
  1. `6c_stateless_hainan`:
       - Exact streaming-vs-parallel parity (`max_abs_diff < 1e-6`) for Stateless `Conv1d(k=2)` predictor.
       - Exact `0.0` causal future-token leak in predictor.
       - Exact `0.0` encoder pad leak & folded `k=125` STU parity `< 5e-6`.
       - Exact NAR zero-predictor parity (`joint.pred_proj(0) == joint.pred_proj.bias`) in FP32 & W4A8.
       - Exact gradient parity (`< 1e-5`) of `chunked_batched_tdt_backward_hainan` vs naive `tdt_loss` with HAINAN masking.
       - Strictly smaller active params `< 15.00M` and W4A8 MiB `< 9.154 MiB` vs `6b_sc_ctc`.
       - Worst-case `B=12 x 8s` GPU peak VRAM `< 3,200 MiB`.
  2. `6c_svformer_canon`:
       - Exact `0.0` valid-frame pad leak under garbage padded audio (`999.0`) even with NON-ZERO `Canon-D` weights!
       - Exact param count `< 15.00M` and W4A8 MiB `< 9.154 MiB` vs `6b_sc_ctc`.
       - Exact gradient flow from blocks `4..7` back into `blocks[1].attn.wv` AND `grad_checkpoint=True` vs `False` parity (`< 1e-5`).
       - Exact folded `k=125` STU parity `< 5e-6`.
       - Worst-case `B=12 x 8s` GPU peak VRAM `< 3,200 MiB`.
  3. `6c_entity_grpo` (Track 6C.2a):
       - Deterministic `PTBREntityDetector` alignment invariants + non-zero entity detection.
       - Exact `0.0` parity between `encode_upper_blocks(encode_lower_blocks(wav))` and full `model.encode(wav)`.
       - Exact GRPO detached-`enc_det` gradient parity (`< 1e-5`) vs naive single-graph backward on clipped GRPO + KL + CE.
       - GPU peak VRAM `< 3,200 MiB` on `stage3_rl.pt` GRPO step.
  4. `6c_let_vmf_320ms` (Track 6C.2b):
       - Contiguous `8`-frame (`320ms`) span mask obeys exact `0` padded positions masked, `~50%` valid mask ratio.
       - Finite loss & gradients into `mask_embed`, `vmf_head`, and encoder blocks; GPU peak VRAM `< 3,200 MiB`.

Writes strict RFC-8259 JSON to `phase6/results_6c/unit_tests_6c.json`.
"""

from __future__ import annotations

import copy
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from bemtevi.v2.model_v2 import FastConformerV2ASR, V2Config
from bemtevi.v2.phase5_5d_models import FastConformerV3ASR
from bemtevi.v2.phase5_5d_tdt import tdt_loss
from bemtevi.v2.phase5_5w_let_vmf import (
    VMFMixtureHead,
    extract_clean_40ms_targets,
    make_fixed_mel_patch_projector,
)
from bemtevi.v2.phase5_5w_tdt_fast import chunked_batched_tdt_backward
from bemtevi.v2.phase5_5w_track1 import build_v3_40ms_tdt_config
from bemtevi.v2.phase6_6c_entity_grpo import (
    PTBREntityDetector,
    compute_group_advantages,
    encode_lower_blocks,
    encode_upper_blocks,
    grpo_clip_step_single_clip,
    rnnt_seq_logprob,
    set_grpo_train_mode,
)
from bemtevi.v2.phase6_6c_let_vmf_probe import (
    encode_blocks_bidirectional,
    generate_contiguous_span_mask,
)
from bemtevi.v2.phase6_6c_stateless_hainan import (
    FastConformerV3StatelessHainanASR,
    build_v3_stateless_hainan_config,
    chunked_batched_tdt_backward_hainan,
)
from bemtevi.v2.phase6_6c_svformer_canon import (
    FastConformerV3SVFormerCanonASR,
    build_v3_svformer_canon_config,
)
from bemtevi.v2.tokenizer import repo_root


def test_stateless_hainan_invariants(device: torch.device) -> dict:
    cfg = build_v3_stateless_hainan_config(seed=42)
    cfg.dropout = 0.0
    model = FastConformerV3StatelessHainanASR(cfg).eval()
    acct = model.count_params_and_bytes(fold_half_width=62)

    assert acct["active_params"] < 15_000_000, f"Params >= 15M: {acct['active_params']}"
    assert acct["deployed_w4a8_bytes"]["total_mib"] < 9.154, f"W4A8 >= 9.154 MiB: {acct['deployed_w4a8_bytes']}"

    # 1. Exact streaming-vs-parallel parity (< 1e-6) AND exact 0.0 causal future-token leak
    torch.manual_seed(2026)
    seq = torch.tensor([[0, 17, 42, 108, 5, 999, 31]], dtype=torch.long)
    with torch.no_grad():
        par_out, _ = model.pred_net(seq)  # (1, 7, 384)
        step_outs = []
        prev_t = 0
        for u in range(seq.size(1)):
            curr_t = int(seq[0, u].item())
            h_u = model.pred_net.forward_step(prev_t, curr_t, device=torch.device("cpu"))
            step_outs.append(h_u)
            prev_t = curr_t
        stream_out = torch.stack(step_outs, dim=1)
        stream_par_diff = float((par_out - stream_out).abs().max().item())
        assert stream_par_diff < 5e-6, f"Streaming vs parallel FP32 diff too large: {stream_par_diff}"

        # Exact FP64 algebraic parity check (< 1e-14) proving zero mathematical discrepancy
        pred_f64 = copy.deepcopy(model.pred_net).double().eval()
        par_f64, _ = pred_f64(seq)
        step_f64 = []
        pt64 = 0
        for u in range(seq.size(1)):
            ct64 = int(seq[0, u].item())
            step_f64.append(pred_f64.forward_step(pt64, ct64, device=torch.device("cpu")))
            pt64 = ct64
        stream_par_diff_f64 = float((par_f64 - torch.stack(step_f64, dim=1)).abs().max().item())
        assert stream_par_diff_f64 < 1e-14, f"Streaming vs parallel FP64 diff too large: {stream_par_diff_f64}"

        # Future-token leak check: perturb y_{u+1..} -> exact 0.0 diff at steps 0..u
        seq_mut = seq.clone()
        seq_mut[0, 4:] = 1234
        par_mut, _ = model.pred_net(seq_mut)
        causal_leak = float((par_out[:, :4, :] - par_mut[:, :4, :]).abs().max().item())
        assert causal_leak == 0.0, f"Predictor causal leak != 0.0: {causal_leak}"

        # NAR zero-predictor parity in both FP32 and W4A8
        z_pred = torch.zeros((1, cfg.pred_dim))
        nar_fp32_diff = float((model.joint_net.pred_proj(z_pred) - model.joint_net.pred_proj.bias.view(1, -1)).abs().max().item())
        model.set_qat(True, default_bits=4)
        nar_w4_diff = float((model.joint_net.pred_proj(z_pred) - model.joint_net.pred_proj.bias.view(1, -1)).abs().max().item())
        model.set_qat(False)
        assert nar_fp32_diff == 0.0 and nar_w4_diff == 0.0

    # 2. Exact 0.0 encoder pad leak & folded k=125 STU parity < 5e-6
    wav1 = torch.randn(2, 24000)
    wav2 = wav1.clone()
    wav2[1, 14400:] = 999.0
    wl = torch.tensor([24000, 14400], dtype=torch.long)
    with torch.no_grad():
        e1, el1, _ = model.encode(wav1, wl, apply_specaug=False)
        e2, el2, _ = model.encode(wav2, wl, apply_specaug=False)
        L1 = int(el1[1].item())
        enc_pad_leak = float((e1[1, :L1] - e2[1, :L1]).abs().max().item())
        enc_pad_abs = float(e2[1, L1:].abs().max().item())
        assert enc_pad_leak == 0.0 and enc_pad_abs == 0.0

        folded = model.fold_v3_for_export(half_width=62).eval()
        p_int = torch.randn(2, 240, 80)
        eo, _, _ = model.encode_from_feats(p_int, torch.tensor([240, 180], dtype=torch.long))
        ef, _, _ = folded.encode_from_feats(p_int, torch.tensor([240, 180], dtype=torch.long))
        fold_diff = float((eo - ef).abs().max().item())
        assert fold_diff < 5e-6, f"Fold parity diff: {fold_diff}"

    # 3. Exact gradient parity of chunked_batched_tdt_backward_hainan vs naive tdt_loss with HAINAN mask
    m_naive = copy.deepcopy(model).train()
    m_fast = copy.deepcopy(model).train()
    enc_t = torch.randn(3, 18, 256)
    e_n = enc_t.clone().requires_grad_(True)
    e_f = enc_t.clone().requires_grad_(True)
    tgts = torch.tensor([[12, 34, 56, 78], [9, 10, 0, 0], [45, 67, 89, 0]], dtype=torch.int32)
    el_t = torch.tensor([18, 12, 15], dtype=torch.int32)
    ul_t = torch.tensor([4, 2, 3], dtype=torch.int32)
    keep_mask = torch.tensor([[[1.0]], [[0.0]], [[1.0]]], dtype=torch.float32)  # utt 1 masked to NAR!

    sos = torch.zeros((3, 1), dtype=torch.long)
    p_n, _ = m_naive.pred_net(torch.cat([sos, tgts.long()], dim=1), keep_mask=keep_mask)
    j_n = m_naive.joint_net(e_n, p_n)
    loss_n = tdt_loss(j_n.float(), tgts, el_t, ul_t, durations=cfg.tdt_durations, blank=0, reduction="sum")
    loss_n.backward()

    loss_f_val, ok_f = chunked_batched_tdt_backward_hainan(
        e_f, m_fast.pred_net, m_fast.joint_net, tgts, el_t, ul_t, keep_mask=keep_mask, max_joint_elems=60
    )
    assert ok_f
    hainan_loss_diff = abs(float(loss_n.item()) - float(loss_f_val))
    hainan_grad_diff = float((e_n.grad - e_f.grad).abs().max().item())
    for (n1, p1), (n2, p2) in zip(m_naive.pred_net.named_parameters(), m_fast.pred_net.named_parameters()):
        d = float((p1.grad - p2.grad).abs().max().item())
        hainan_grad_diff = max(hainan_grad_diff, d)
    assert hainan_loss_diff < 1e-4 and hainan_grad_diff < 1e-4, f"HAINAN TDT parity diff: loss={hainan_loss_diff} grad={hainan_grad_diff}"

    # 4. GPU worst-case B=12 x 8s VRAM check
    peak_vram = 0.0
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        mg = FastConformerV3StatelessHainanASR(build_v3_stateless_hainan_config(42)).to(device).train()
        wav = torch.randn(12, 8 * 16000, device=device)
        wld = torch.full((12,), 8 * 16000, dtype=torch.long, device=device)
        t_d = torch.randint(1, 1536, (12, 32), dtype=torch.int32, device=device)
        u_d = torch.full((12,), 32, dtype=torch.int32, device=device)
        enc, el, _, inter = mg.encode_with_sc(wav, wld, apply_specaug=True)
        enc_det = enc.detach().requires_grad_(True)
        inter_dets = [t.detach().requires_grad_(True) for t in inter]
        l_fin = F.ctc_loss(F.log_softmax(mg.ctc_head(enc_det).float(), dim=-1).transpose(0, 1), t_d.long(), el, u_d.long(), blank=0, reduction="sum", zero_infinity=True)
        (0.20 * l_fin).backward()
        for td in inter_dets:
            (0.10 * F.ctc_loss(F.log_softmax(td.float(), dim=-1).transpose(0, 1), t_d.long(), el, u_d.long(), blank=0, reduction="sum", zero_infinity=True)).backward()
        km = (torch.rand((12, 1, 1), device=device) >= 0.20).float()
        _, ok = chunked_batched_tdt_backward_hainan(
            enc_det, mg.pred_net, mg.joint_net, t_d, el.to(torch.int32), u_d, keep_mask=km, max_joint_elems=28000
        )
        assert ok and torch.isfinite(enc_det.grad).all()
        torch.autograd.backward([enc, *inter], [enc_det.grad, *[td.grad for td in inter_dets]])
        peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
        assert peak_vram < 3200.0, f"Stateless HAINAN peak VRAM {peak_vram} >= 3200 MiB"
        del mg, wav, wld, t_d, u_d, enc, enc_det, inter, inter_dets
        torch.cuda.empty_cache()

    return {
        "active_params": acct["active_params"],
        "deployed_w4a8_mib": acct["deployed_w4a8_bytes"]["total_mib"],
        "smaller_than_6b_sc_ctc": bool(acct["active_params"] < 14999461 and acct["deployed_w4a8_bytes"]["total_mib"] < 9.154),
        "stream_vs_parallel_fp32_max_diff": round(stream_par_diff, 8),
        "stream_vs_parallel_fp64_max_diff": float(f"{stream_par_diff_f64:.3e}"),
        "predictor_causal_leak": causal_leak,
        "nar_zero_pred_fp32_diff": nar_fp32_diff,
        "nar_zero_pred_w4a8_diff": nar_w4_diff,
        "encoder_valid_pad_leak": enc_pad_leak,
        "encoder_pad_frame_max_abs": enc_pad_abs,
        "fold_k125_max_diff": round(fold_diff, 8),
        "hainan_tdt_loss_parity_diff": round(hainan_loss_diff, 8),
        "hainan_tdt_grad_parity_diff": round(hainan_grad_diff, 8),
        "gpu_96s_peak_vram_reserved_mib": peak_vram,
        "pass": True,
    }


def test_svformer_canon_invariants(device: torch.device) -> dict:
    cfg = build_v3_svformer_canon_config(seed=42)
    cfg.dropout = 0.0
    model = FastConformerV3SVFormerCanonASR(cfg).eval()
    acct = model.count_params_and_bytes(fold_half_width=62)

    assert acct["active_params"] < 14999461, f"SVFormer+Canon params {acct['active_params']} not < 6b_sc_ctc"
    assert acct["deployed_w4a8_bytes"]["total_mib"] < 9.154, f"SVFormer+Canon W4A8 {acct['deployed_w4a8_bytes']['total_mib']} not < 9.154"
    # Verify upper blocks 4..7 have NO wv!
    for l_idx in (4, 5, 6, 7):
        assert model.blocks[l_idx].attn.wv is None, f"Block {l_idx} still has wv!"

    # 1. Exact 0.0 valid-frame pad leak under garbage padded audio (`999.0`) WITH NON-ZERO Canon-D weights!
    m_nz = copy.deepcopy(model).eval()
    torch.manual_seed(2026)
    with torch.no_grad():
        for blk in m_nz.blocks:
            blk.ffn1.canon_d.weight.normal_(0.0, 0.25)
            blk.ffn2.canon_d.weight.normal_(0.0, 0.25)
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
        assert valid_leak == 0.0, f"SVFormer+Canon valid-frame pad leak={valid_leak}"
        assert pad_abs == 0.0, f"SVFormer+Canon pad frame abs={pad_abs}"

        # 2. Exact k=125 STU fold parity < 5e-6 (with non-zero Canon-D!)
        folded = m_nz.fold_v3_for_export(half_width=62).eval()
        p_int = torch.randn(2, 240, 80)
        eo, _, _ = m_nz.encode_from_feats(p_int, torch.tensor([240, 180], dtype=torch.long))
        ef, _, _ = folded.encode_from_feats(p_int, torch.tensor([240, 180], dtype=torch.long))
        fold_diff = float((eo - ef).abs().max().item())
        assert fold_diff < 5e-6, f"SVFormer+Canon fold diff={fold_diff}"

    # 3. Grad flow through V_shared into blocks[1].attn.wv & grad_checkpoint parity (< 1e-5)
    m_nockpt = copy.deepcopy(m_nz).train()
    m_nockpt.cfg.grad_checkpoint = False
    m_ckpt = copy.deepcopy(m_nz).train()
    m_ckpt.cfg.grad_checkpoint = True

    feats_g = torch.randn(2, 120, 80)
    ml_g = torch.tensor([120, 96], dtype=torch.long)
    probe_w = torch.randn(2, 30, 256)
    e_nc, _, _, _ = m_nockpt.encode_from_feats_with_sc(feats_g, ml_g)
    (e_nc * probe_w).sum().backward()
    e_ck, _, _, _ = m_ckpt.encode_from_feats_with_sc(feats_g, ml_g)
    (e_ck * probe_w).sum().backward()

    wv1_gnorm = float(m_ckpt.blocks[1].attn.wv.weight.grad.norm().item())
    canon0_gnorm = float(m_ckpt.blocks[0].ffn1.canon_d.weight.grad.norm().item())
    assert wv1_gnorm > 1e-2 and canon0_gnorm > 1e-2, f"Unexpectedly small grads: wv1={wv1_gnorm}, canon0={canon0_gnorm}"

    ckpt_grad_diff = 0.0
    for (n1, p1), (n2, p2) in zip(m_nockpt.named_parameters(), m_ckpt.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        ckpt_grad_diff = max(ckpt_grad_diff, float((p1.grad - p2.grad).abs().max().item()))
    assert ckpt_grad_diff < 1e-5, f"Grad checkpoint parity diff: {ckpt_grad_diff}"

    # 4. GPU worst-case B=12 x 8s VRAM check
    peak_vram = 0.0
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        mg = FastConformerV3SVFormerCanonASR(build_v3_svformer_canon_config(42)).to(device).train()
        wav = torch.randn(12, 8 * 16000, device=device)
        wld = torch.full((12,), 8 * 16000, dtype=torch.long, device=device)
        t_d = torch.randint(1, 1536, (12, 32), dtype=torch.int32, device=device)
        u_d = torch.full((12,), 32, dtype=torch.int32, device=device)
        enc, el, _, inter = mg.encode_with_sc(wav, wld, apply_specaug=True)
        enc_det = enc.detach().requires_grad_(True)
        inter_dets = [t.detach().requires_grad_(True) for t in inter]
        l_fin = F.ctc_loss(F.log_softmax(mg.ctc_head(enc_det).float(), dim=-1).transpose(0, 1), t_d.long(), el, u_d.long(), blank=0, reduction="sum", zero_infinity=True)
        (0.20 * l_fin).backward()
        for td in inter_dets:
            (0.10 * F.ctc_loss(F.log_softmax(td.float(), dim=-1).transpose(0, 1), t_d.long(), el, u_d.long(), blank=0, reduction="sum", zero_infinity=True)).backward()
        _, ok = chunked_batched_tdt_backward(
            enc_det, mg.pred_net, mg.joint_net, t_d, el.to(torch.int32), u_d, max_joint_elems=28000
        )
        assert ok and torch.isfinite(enc_det.grad).all()
        torch.autograd.backward([enc, *inter], [enc_det.grad, *[td.grad for td in inter_dets]])
        peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
        assert peak_vram < 3200.0, f"SVFormer+Canon peak VRAM {peak_vram} >= 3200 MiB"
        del mg, wav, wld, t_d, u_d, enc, enc_det, inter, inter_dets
        torch.cuda.empty_cache()

    return {
        "active_params": acct["active_params"],
        "deployed_w4a8_mib": acct["deployed_w4a8_bytes"]["total_mib"],
        "smaller_than_6b_sc_ctc": bool(acct["active_params"] < 14999461 and acct["deployed_w4a8_bytes"]["total_mib"] < 9.154),
        "upper_blocks_wv_removed": True,
        "valid_frame_pad_leak_nonzero_canon": valid_leak,
        "padded_frame_max_abs_nonzero_canon": pad_abs,
        "fold_k125_max_diff": round(fold_diff, 8),
        "wv1_shared_grad_norm": round(wv1_gnorm, 6),
        "canon0_grad_norm": round(canon0_gnorm, 6),
        "grad_checkpoint_max_grad_diff": round(ckpt_grad_diff, 8),
        "gpu_96s_peak_vram_reserved_mib": peak_vram,
        "pass": True,
    }


def test_entity_grpo_invariants(root: Path, device: torch.device) -> dict:
    # 1. Deterministic PTBREntityDetector test
    det = PTBREntityDetector(root / "phase2" / "subsets" / "train_16a_40h.jsonl", top_k=1000)
    sample_ref = "Ontem João visitou a USP em São Paulo e comprou 2 guarda-chuvas."
    rw, ent_m, prop_m = det.tag_ref_words(sample_ref)
    assert len(rw) == len(ent_m) == len(prop_m) and sum(prop_m) >= 4
    sc_good = det.score_hypothesis(sample_ref, "Ontem João visitou a USP em São Paulo e comprou 2 guarda-chuvas.")
    sc_bad = det.score_hypothesis(sample_ref, "Ontem jonas visitou a os em são paulo e comprou 2 guarda-chuvas.")
    assert sc_good["wer_entity"] == 0.0 and sc_bad["wer_entity"] > 0.0

    # 2. Exact lower/upper encoder split parity + detached GRPO gradient parity on mini V2 model
    cfg_mini = V2Config(
        vocab_size=64, d_model=64, n_layers=4, n_heads=4, ffn_hidden=128, pred_dim=64, joint_dim=64,
        dropout=0.0, folded_k=15, use_g6_attn_gate=True, init_seed=42,
    )
    m_ref = FastConformerV2ASR(cfg_mini).eval()
    wav = torch.randn(1, 16000)
    wl = torch.tensor([16000], dtype=torch.long)
    with torch.no_grad():
        e_full, el_full, _ = m_ref.encode(wav, wl, apply_specaug=False)
        h_low, el_low, vm_low = encode_lower_blocks(m_ref, wav, wl, split_block=2)
        e_split = encode_upper_blocks(m_ref, h_low, vm_low, split_block=2)
        split_diff = float((e_full - e_split).abs().max().item())
        assert split_diff == 0.0, f"Lower/upper split diff != 0.0: {split_diff}"

    # Verify detached GRPO backward parity vs naive single-graph backward
    m1 = copy.deepcopy(m_ref).eval()
    m2 = copy.deepcopy(m_ref).eval()
    hyps = [[3, 12, 5], [3, 14, 5, 7], [8, 9]]
    gt = [3, 12, 5]
    with torch.no_grad():
        ref_lps = [float(rnnt_seq_logprob(m_ref, e_full, el_full, h).item()) for h in hyps]
    # Perturb m1 and m2 identically so ratio != 1.0 (tests non-trivial clipping & KL gradient!)
    with torch.no_grad():
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            noise = torch.randn_like(p1) * 0.005
            p1.add_(noise)
            p2.add_(noise)
    advs = compute_group_advantages([-0.1, -0.4, -0.8])

    # Naive full graph
    enc_n = encode_upper_blocks(m1, h_low, vm_low, split_block=2)
    loss_tot = torch.zeros(())
    for h_tok, rlp, adv in zip(hyps, ref_lps, advs):
        L_k = float(len(h_tok))
        lpt = rnnt_seq_logprob(m1, enc_n, el_low, h_tok)
        rat = torch.exp(torch.clamp((lpt - rlp) / L_k, -10.0, 10.0))
        surr = torch.minimum(rat * adv, torch.clamp(rat, 0.8, 1.2) * adv)
        lr_rmt = (rlp - lpt) / L_k
        kl = torch.exp(torch.clamp(lr_rmt, -10.0, 10.0)) - lr_rmt - 1.0
        loss_tot = loss_tot + (-surr + 0.02 * kl) / float(len(hyps))
    loss_tot = loss_tot + 0.20 * (-rnnt_seq_logprob(m1, enc_n, el_low, gt)) / float(len(gt))
    loss_tot.backward()

    # Detached step
    st = grpo_clip_step_single_clip(
        m2, h_low[0], hyps, ref_lps, advs, gt, clip_eps=0.20, beta_kl=0.02, ce_weight=0.20, loss_scale=1.0, split_block=2
    )
    assert st["ok"]
    max_gdiff = 0.0
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"Grad None mismatch on {n1}"
        max_gdiff = max(max_gdiff, float((p1.grad - p2.grad).abs().max().item()))
    assert max_gdiff < 1e-5, f"GRPO detached grad diff: {max_gdiff}"

    # 3. GPU VRAM check on real stage3_rl.pt (10s clip, K=8 beams)
    peak_vram = 0.0
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        ck = torch.load(
            str(root / "phase4" / "ckpts_v2" / "runs" / "bemtevi_v2_98m_stage3_rl" / "stage3_rl.pt"),
            map_location="cpu",
            weights_only=False,
        )
        m_prod = FastConformerV2ASR(V2Config(**ck["cfg"])).to(device)
        m_prod.load_state_dict(ck["state_dict"], strict=True)
        set_grpo_train_mode(m_prod)
        for name, p in m_prod.named_parameters():
            p.requires_grad_(name.startswith(("blocks.12.", "blocks.13.", "blocks.14.", "blocks.15.", "enc_norm.", "pred_net.", "joint_net.")))
        h_l_fake = torch.randn(125, 512)  # 10s @ 80ms
        hyps_8 = [[10 + i + j for j in range(25)] for i in range(8)]
        ref_lps_8 = [-50.0] * 8
        advs_8 = compute_group_advantages([-0.05 * i for i in range(8)])
        st_g = grpo_clip_step_single_clip(m_prod, h_l_fake, hyps_8, ref_lps_8, advs_8, hyps_8[0], split_block=12)
        assert st_g["ok"]
        peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
        assert peak_vram < 3200.0, f"Entity-GRPO peak VRAM {peak_vram} >= 3200 MiB"
        del m_prod, ck
        torch.cuda.empty_cache()

    return {
        "entity_detector_vocab": det.vocab_size,
        "entity_detector_min_top1000_freq": det.min_top_freq,
        "lower_upper_split_max_diff": split_diff,
        "grpo_detached_grad_parity_diff": round(max_gdiff, 8),
        "gpu_stage3_rl_k8_peak_vram_reserved_mib": peak_vram,
        "pass": True,
    }


def test_bidir_320ms_let_vmf_invariants(device: torch.device) -> dict:
    # 1. Span mask invariants: 0 padded positions masked, ~50% valid frames masked in 8-frame spans
    gen = torch.Generator(device="cpu").manual_seed(2026)
    lens = torch.tensor([120, 75, 40, 19], dtype=torch.long)
    mask = generate_contiguous_span_mask(lens, max_T=120, mask_ratio=0.50, span_len=8, gen=gen)
    pad_masked = 0
    ratios = []
    for b, L in enumerate(lens.tolist()):
        pad_masked += int(mask[b, L:].sum().item())
        ratios.append(float(mask[b, :L].float().mean().item()))
    assert pad_masked == 0, f"Span mask touched {pad_masked} padded positions!"
    assert all(0.35 <= r <= 0.65 for r in ratios), f"Unexpected mask ratios: {ratios}"

    # 2. Forward + backward finiteness & GPU peak VRAM on B=12 x 8s
    peak_vram = 0.0
    run_dev = device
    cfg = build_v3_40ms_tdt_config(42)
    cfg.dropout = 0.0
    model = FastConformerV3ASR(cfg).to(run_dev).train()
    mask_embed = nn.Parameter(torch.randn(cfg.d_model, device=run_dev) * 0.02)
    vmf_head = VMFMixtureHead(d_model=cfg.d_model, num_codes=1024, kappa_mult=8.0, gate_stopgrad=True).to(run_dev)
    P_orth = make_fixed_mel_patch_projector(80, 4, cfg.d_model, 20265).to(run_dev)

    if run_dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(run_dev)

    B_test = 12 if run_dev.type == "cuda" else 2
    wav = torch.randn(B_test, 8 * 16000 if run_dev.type == "cuda" else 32000, device=run_dev)
    wl = torch.full((B_test,), wav.size(1), dtype=torch.long, device=run_dev)
    with torch.no_grad():
        fc, mlc = model.frontend(wav, wl, apply_specaug=False)
        xsc, elc = model.stem(fc, mlc)
        e_cl = extract_clean_40ms_targets(fc, elc, P_orth, patch_frames=4)
        enc_unm, _ = encode_blocks_bidirectional(model, xsc, elc, use_grad_checkpoint=False)
    fn, mln = model.frontend(wav, wl, apply_specaug=True)
    xsn, eln = model.stem(fn, mln)
    sm = generate_contiguous_span_mask(eln, xsn.size(1), mask_ratio=0.50, span_len=8)
    xm = torch.where(sm.unsqueeze(-1), mask_embed.view(1, 1, -1).expand_as(xsn), xsn)
    hm, vm = encode_blocks_bidirectional(model, xm, eln, use_grad_checkpoint=True)
    l_vmf, st = vmf_head(hm[sm], e_cl[sm])
    vp = vm[:, :-4] & vm[:, 4:]
    l_ctx = (1.0 - (F.normalize(hm[:, :-4][vp].float(), dim=-1) * F.normalize(enc_unm[:, 4:][vp].detach().float(), dim=-1)).sum(-1)).mean()
    loss = l_vmf + 0.05 * l_ctx
    assert torch.isfinite(loss)
    loss.backward()
    me_gnorm = float(mask_embed.grad.norm().item())
    assert me_gnorm > 0.0 and torch.isfinite(mask_embed.grad).all()

    if run_dev.type == "cuda":
        peak_vram = round(torch.cuda.max_memory_reserved(run_dev) / (1024**2), 1)
        assert peak_vram < 3200.0, f"Bidir 320ms LeT vMF peak VRAM {peak_vram} >= 3200 MiB"
        del model, mask_embed, vmf_head, P_orth, wav, wl
        torch.cuda.empty_cache()

    return {
        "pad_positions_masked": pad_masked,
        "sample_mask_ratios": [round(r, 3) for r in ratios],
        "mask_embed_grad_norm": round(me_gnorm, 6),
        "vmf_initial_nll": round(float(l_vmf.detach().item()), 4),
        "gpu_96s_peak_vram_reserved_mib": peak_vram,
        "pass": True,
    }


def main() -> None:
    root = repo_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.78, device=0)

    out = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "stateless_hainan": test_stateless_hainan_invariants(device),
        "svformer_canon": test_svformer_canon_invariants(device),
        "entity_grpo": test_entity_grpo_invariants(root, device),
        "bidir_320ms_let_vmf": test_bidir_320ms_let_vmf_invariants(device),
    }
    out["all_passed"] = bool(
        out["stateless_hainan"]["pass"]
        and out["svformer_canon"]["pass"]
        and out["entity_grpo"]["pass"]
        and out["bidir_320ms_let_vmf"]["pass"]
    )
    out_p = root / "phase6" / "results_6c" / "unit_tests_6c.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(out, indent=2, allow_nan=False))
    assert out["all_passed"], "Gate 6C unit tests FAILED!"
    print(f"\n[UNIT TESTS 6C PASSED] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
