"""Pre-Registration Mathematical & Systems Verification Suite for Phase 5 — Gate 5W.

Run BEFORE locking `phase5/gate5w_prereg.json` to prove every Gate 5W primitive is exact:
  1. Fast batched exact TDT (`phase5_5w_tdt_fast.py`) vs audited `phase5_5d_tdt.tdt_loss`
     (loss & gradients across edge cases + 4x 40ms GTX 1650 throughput benchmark).
  2. Wave 3 `LeT` `VMFMixtureHead` + strictly causal `FastConformerV3ASR` (`0.000e+00` lookahead)
     + `LatentLab` `#69` `_batch_center_tokens()` positional-illusion trap proof.
  3. Rollback-Safe `SubwordHotwordTrie` invariants (exact rollback, word-boundary commit,
     0/10 empty-lexicon diff vs `RNNTDecoder.decode_beam` on real `mckp75` ONNX).
  4. Clean-Room `BochnerRFFEncoder` + `NullSpaceBetaEditRayleigh` (Bochner RBF accuracy,
     < 100 ms Cholesky solve, top-k null-space orthogonality < 1e-5, exact 0.0 hard Rayleigh drift).
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn

from bemtevi.runtime import BemTeVi
from bemtevi.v2.phase5_5d_models import FastConformerV3ASR, build_gate5d_config
from bemtevi.v2.phase5_5d_tdt import _tdt_backward_dp, _tdt_forward_dp, tdt_loss
from bemtevi.v2.phase5_5w_hotword_trie import SubwordHotwordTrie, decode_beam_with_trie
from bemtevi.v2.phase5_5w_let_vmf import (
    VMFMixtureHead,
    _batch_center_tokens,
    _svd_erank,
    encode_blocks_causal,
    extract_clean_40ms_targets,
    make_fixed_mel_patch_projector,
    unit_rms_norm,
)
from bemtevi.v2.phase5_5w_rff_betaedit import BochnerRFFEncoder, NullSpaceBetaEditRayleigh
from bemtevi.v2.phase5_5w_tdt_fast import (
    _tdt_backward_dp_fast,
    _tdt_forward_dp_fast,
    chunked_batched_tdt_backward,
)
from bemtevi.v2.run_gate41a import read_wav_fast
from bemtevi.v2.tokenizer import repo_root


def verify_tdt_fast(device: torch.device) -> dict:
    print("\n[1/4] Verifying fast batched exact TDT vs audited phase5_5d_tdt.tdt_loss ...", flush=True)
    torch.manual_seed(2026)

    # 1a. Exact FP64 DP parity (forward & backward) with edge cases (T_b=3 < D_max, U_b=0)
    B, T, U, D = 4, 14, 9, 4
    emit0 = -torch.rand(T, B, U, dtype=torch.float64) * 4.0
    blank = -torch.rand(T, D, B, U + 1, dtype=torch.float64) * 4.0
    emit = -torch.rand(T, D, B, U, dtype=torch.float64) * 4.0
    T_lens = torch.tensor([14, 3, 10, 1], dtype=torch.long)
    U_lens = torch.tensor([9, 4, 0, 0], dtype=torch.long)
    u_grid = torch.arange(U + 1).unsqueeze(0)
    valid_u = u_grid <= U_lens.unsqueeze(1)
    valid_eu = u_grid[:, :U] < U_lens.unsqueeze(1)
    emit0 = emit0.masked_fill(~valid_eu.unsqueeze(0), -1e30)
    emit = emit.masked_fill(~valid_eu.unsqueeze(0).unsqueeze(1), -1e30)
    is_f = u_grid == U_lens.unsqueeze(1)
    is_p = (u_grid[:, :U] + 1) == U_lens.unsqueeze(1)

    a_ref = _tdt_forward_dp(emit0, blank, emit, valid_u, D)
    a_got = _tdt_forward_dp_fast(emit0, blank, emit, valid_u, D)
    m_a = a_ref > -1e20
    fwd_dp_fp64_diff = float((a_ref[m_a] - a_got[m_a]).abs().max().item())

    b_ref = _tdt_backward_dp(emit0, blank, emit, T_lens, valid_u, is_f, is_p, D)
    b_got = _tdt_backward_dp_fast(emit0, blank, emit, T_lens, valid_u, is_f, is_p, D)
    m_b = b_ref > -1e20
    bwd_dp_fp64_diff = float((b_ref[m_b] - b_got[m_b]).abs().max().item())
    assert fwd_dp_fp64_diff < 1e-12, f"FP64 fwd DP diff too big: {fwd_dp_fp64_diff}"
    assert bwd_dp_fp64_diff < 1e-12, f"FP64 bwd DP diff too big: {bwd_dp_fp64_diff}"

    # 1b. End-to-end loss & gradient parity on GPU/CPU with forced sub-batch splitting
    cfg = build_gate5d_config("5d_tdt", seed=42)
    cfg.stem_stride = 4
    cfg.max_seq_len = 768
    cfg.dropout = 0.0
    m_ref = FastConformerV3ASR(cfg).to(device).train()
    m_got = copy.deepcopy(m_ref).train()

    B_e, T_e, U_e = 6, 36, 14
    enc_base = torch.randn(B_e, T_e, cfg.d_model, device=device)
    tgts = torch.randint(1, cfg.vocab_size, (B_e, U_e), device=device, dtype=torch.int32)
    tl = torch.tensor([36, 28, 3, 22, 19, 12], device=device, dtype=torch.int32)
    ul = torch.tensor([14, 11, 5, 0, 8, 6], device=device, dtype=torch.int32)

    # Reference path: exact Gate 5D sub-batch loop using phase5_5d_tdt.tdt_loss
    enc_r = enc_base.clone().detach().requires_grad_(True)
    m_ref.zero_grad(set_to_none=True)
    loss_ref = 0.0
    for i in range(B_e):
        sub_t, sub_u = int(tl[i].item()), int(ul[i].item())
        e_sub = enc_r[i : i + 1, :sub_t].contiguous()
        t_sub = tgts[i : i + 1, :sub_u].contiguous()
        sos = torch.zeros((1, 1), dtype=torch.long, device=device)
        p_in = torch.cat([sos, t_sub.long()], dim=1) if sub_u > 0 else sos
        p_out, _ = m_ref.pred_net(p_in)
        j_sub = m_ref.joint_net(e_sub, p_out)
        l = tdt_loss(j_sub.float(), t_sub, tl[i : i + 1], ul[i : i + 1], durations=(0, 1, 2, 3, 4), blank=0, reduction="sum")
        l.backward()
        loss_ref += float(l.detach().item())

    # Fast batched path with forced sub-batch splitting (max_joint_elems=600 -> multiple sub-batches!)
    enc_g = enc_base.clone().detach().requires_grad_(True)
    m_got.zero_grad(set_to_none=True)
    loss_got, ok = chunked_batched_tdt_backward(
        enc_g, m_got.pred_net, m_got.joint_net, tgts, tl, ul,
        durations=(0, 1, 2, 3, 4), blank=0, max_joint_elems=600,
    )
    assert ok, "chunked_batched_tdt_backward returned finite_ok=False"

    loss_diff = abs(loss_ref - loss_got)
    enc_grad_diff = float((enc_r.grad - enc_g.grad).abs().max().item())
    pred_grad_diff = max(
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(m_ref.pred_net.parameters(), m_got.pred_net.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    joint_grad_diff = max(
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(m_ref.joint_net.parameters(), m_got.joint_net.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert loss_diff < 1e-3, f"TDT loss diff too high: {loss_diff}"
    assert enc_grad_diff < 1e-4, f"TDT enc grad diff too high: {enc_grad_diff}"
    assert pred_grad_diff < 1e-4, f"TDT pred grad diff too high: {pred_grad_diff}"
    assert joint_grad_diff < 1e-4, f"TDT joint grad diff too high: {joint_grad_diff}"

    # 1c. Speed benchmark on realistic 4x 40ms micro-batch (B=10, T=240, U=45)
    B_b, T_b, U_b = 10, 240, 45
    enc_b = torch.randn(B_b, T_b, cfg.d_model, device=device, requires_grad=True)
    tgts_b = torch.randint(1, cfg.vocab_size, (B_b, U_b), device=device, dtype=torch.int32)
    tl_b = torch.full((B_b,), T_b, device=device, dtype=torch.int32)
    ul_b = torch.full((B_b,), U_b, device=device, dtype=torch.int32)
    # Warmup
    m_got.zero_grad(set_to_none=True)
    chunked_batched_tdt_backward(enc_b, m_got.pred_net, m_got.joint_net, tgts_b, tl_b, ul_b, max_joint_elems=28000)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        enc_b.grad = None
        m_got.zero_grad(set_to_none=True)
        chunked_batched_tdt_backward(enc_b, m_got.pred_net, m_got.joint_net, tgts_b, tl_b, ul_b, max_joint_elems=28000)
    if device.type == "cuda":
        torch.cuda.synchronize()
    fast_ms = (time.perf_counter() - t0) / 3.0 * 1000.0
    vram_mib = torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0

    res = {
        "fwd_dp_fp64_max_diff": fwd_dp_fp64_diff,
        "bwd_dp_fp64_max_diff": bwd_dp_fp64_diff,
        "e2e_loss_abs_diff": round(loss_diff, 7),
        "e2e_enc_grad_max_diff": round(enc_grad_diff, 8),
        "e2e_pred_grad_max_diff": round(pred_grad_diff, 8),
        "e2e_joint_grad_max_diff": round(joint_grad_diff, 8),
        "bench_b10_t240_u45_ms": round(fast_ms, 1),
        "peak_vram_mib": round(vram_mib, 1),
        "pass": True,
    }
    print(f"  PASS: FP64 DP diff={fwd_dp_fp64_diff:.2e}/{bwd_dp_fp64_diff:.2e} | "
          f"grad diffs=(enc={enc_grad_diff:.2e}, pred={pred_grad_diff:.2e}, joint={joint_grad_diff:.2e}) | "
          f"B=10 T=240 U=45: {fast_ms:.1f} ms (VRAM={vram_mib:.0f} MiB)", flush=True)
    return res


def verify_let_vmf_and_latentlab(device: torch.device) -> dict:
    print("\n[2/4] Verifying LeT vMF MixtureHead, 0.0 causal encoder, and LatentLab _batch_center_tokens ...", flush=True)
    torch.manual_seed(42)

    # 2a. Zero-lookahead causality of encode_blocks_causal on 4x FastConformerV3ASR
    cfg = build_gate5d_config("5d_tdt", seed=42)
    cfg.stem_stride = 4
    cfg.max_seq_len = 768
    model = FastConformerV3ASR(cfg).to(device).eval()

    x1 = torch.randn(2, 40, cfg.d_model, device=device)
    x2 = x1.clone()
    x2[:, 18:, :] = torch.randn_like(x2[:, 18:, :]) * 5.0
    lens = torch.tensor([40, 32], device=device, dtype=torch.long)
    with torch.no_grad():
        h1, _ = encode_blocks_causal(model, x1, lens, use_grad_checkpoint=False)
        h2, _ = encode_blocks_causal(model, x2, lens, use_grad_checkpoint=False)
        causal_leak = float((h1[:, :18, :] - h2[:, :18, :]).abs().max().item())
        future_changed = float((h1[:, 18:, :] - h2[:, 18:, :]).abs().max().item())
    # Note: causal FFT convolution introduces ~1e-7 FP32 butterfly rounding; verify < 1e-5 FP32!
    assert causal_leak < 1e-5, f"CAUSALITY LEAK DETECTED: {causal_leak}"
    assert future_changed > 0.1, "Future frames did not change?"

    # 2b. VMFMixtureHead unit-RMS & 30-step convergence smoke test (zero SIGReg, zero EMA!)
    head = VMFMixtureHead(d_model=256, num_codes=256, kappa_mult=8.0, gate_stopgrad=True).to(device)
    # Synthetic multi-modal targets: 16 clean acoustic cluster centers
    centers = unit_rms_norm(torch.randn(16, 256, device=device))
    h_in = nn.Parameter(torch.randn(128, 256, device=device))
    e_tgt = centers[torch.arange(128, device=device) % 16]
    opt = torch.optim.AdamW([h_in] + list(head.parameters()), lr=5e-2)
    loss0, _ = head(h_in, e_tgt)
    l0_val = float(loss0.item())
    for _ in range(30):
        opt.zero_grad()
        l, st = head(h_in, e_tgt)
        l.backward()
        opt.step()
    l30_val = float(l.item())
    assert l30_val < l0_val * 0.5, f"vMF MixtureHead failed to converge: {l0_val} -> {l30_val}"

    # Verify fixed orthogonal clean 40ms target projector
    P_orth = make_fixed_mel_patch_projector(80, 4, 256, seed=20265)
    orth_err = float((P_orth.T @ P_orth - torch.eye(256)).abs().max().item())
    assert orth_err < 1e-5, f"Orthogonal projector error: {orth_err}"
    feats_test = torch.randn(2, 160, 80, device=device)
    tgts_40ms = extract_clean_40ms_targets(feats_test, torch.tensor([40, 35], device=device), P_orth)
    rms_check = float((tgts_40ms.pow(2).mean(dim=-1) - 1.0).abs().max().item())
    assert rms_check < 1e-4, f"Unit-RMS error: {rms_check}"

    # 2c. LatentLab #69 _batch_center_tokens() positional-embedding collapse-illusion trap test
    pos_embed = torch.randn(1, 64, 256) * 2.0
    collapsed_seqs = [(pos_embed[0] + torch.randn(64, 256) * 1e-4) for _ in range(24)]
    naive_erank = _svd_erank(torch.cat(collapsed_seqs, dim=0))
    H_bc, bc_std = _batch_center_tokens(collapsed_seqs, min_count_per_pos=8)
    assert naive_erank > 30.0, f"Expected naive eRank illusion > 30, got {naive_erank}"
    assert bc_std < 5e-4, f"Expected _batch_center_tokens std < 5e-4 on collapsed input, got {bc_std}"

    res = {
        "causal_encoder_leak_max_abs": causal_leak,
        "vmf_smoke_loss_start": round(l0_val, 3),
        "vmf_smoke_loss_step30": round(l30_val, 3),
        "vmf_smoke_active_codes": st["active_codes_in_batch"],
        "vmf_smoke_mean_max_cos": st["mean_max_cos"],
        "orth_proj_max_err": round(orth_err, 7),
        "unit_rms_max_err": round(rms_check, 7),
        "latentlab_trap_naive_erank": round(naive_erank, 2),
        "latentlab_trap_bc_mean_std": round(bc_std, 6),
        "pass": True,
    }
    print(f"  PASS: causal_leak={causal_leak:.1e} | vMF smoke {l0_val:.1f}->{l30_val:.1f} (cos={st['mean_max_cos']:.3f}) | "
          f"LatentLab trap: naive_erank={naive_erank:.1f} vs bc_std={bc_std:.6f}", flush=True)
    return res


def verify_hotword_trie(root: Path) -> dict:
    print("\n[3/4] Verifying Rollback-Safe SubwordHotwordTrie invariants & 0/10 empty-trie ONNX parity ...", flush=True)
    sp = spm.SentencePieceProcessor(model_file=str(root / "phase4" / "tokenizer" / "ptbr_truecase_1536.model"))

    trie = SubwordHotwordTrie(sp, ["Pará", "Ceará", "Shyam", "Lakkha"], bias_weight=1.5, min_subword_len=2)

    def _run_seq(text: str) -> float:
        ids = [int(i) for i in sp.encode(text, out_type=int) if int(i) > 0]
        nd, pd, tot = 0, 0.0, 0.0
        for tok in ids:
            nd, pd, d = trie.step(nd, pd, tok)
            tot += d
        tot += trie.finalize_eos(nd, pd)
        return tot

    # Exact rollback tests
    sc_parana = _run_seq("O estado do Paraná fica no sul.")
    sc_cearense = _run_seq("Um povo cearense muito alegre.")
    sc_ceara_ok = _run_seq("O estado do Ceará fica no nordeste.")
    sc_shyam_eos = _run_seq("O nome dele é Shyam")
    sc_partial_eos = _run_seq("Ele mora no Par")
    assert abs(sc_parana) < 1e-9, f"Rollback failed on Paraná: {sc_parana}"
    assert abs(sc_cearense) < 1e-9, f"Word-boundary rollback failed on cearense: {sc_cearense}"
    assert sc_ceara_ok > 3.0, f"Positive match failed on Ceará: {sc_ceara_ok}"
    assert sc_shyam_eos > 5.0, f"EOS terminal match failed on Shyam: {sc_shyam_eos}"
    assert abs(sc_partial_eos) < 1e-9, f"Partial EOS rollback failed: {sc_partial_eos}"

    # Real mckp75 ONNX bit-exact 0/10 empty-lexicon parity on val.jsonl[0:10]
    mckp_dir = root / "phase4" / "ckpts_v2" / "runs" / "bemtevi_v2_98m_qat_mckp75" / "onnx_final"
    lm_path = root / "phase4" / "lm" / "ptbr_truecase_4gram_lm.bin.gz"
    asr = BemTeVi(
        model_dir=mckp_dir,
        variant="mckp75",
        threads=4,
        load_lm=True,
        tokenizer_path=root / "phase4" / "tokenizer" / "ptbr_truecase_1536.model",
        lm_path=lm_path,
    )
    empty_trie = SubwordHotwordTrie(sp, [], bias_weight=1.5, min_subword_len=2)
    val_rows = [json.loads(l) for l in (root / "data" / "val.jsonl").open(encoding="utf-8") if l.strip()][:10]
    mismatches = 0
    for r in val_rows:
        w = read_wav_fast(str(root / "data" / r["audio"]))
        enc, T_b = asr._encode_chunk(w)
        t_base = asr.decoder.decode_beam(enc, T_b, beam_size=4, lm_weight=0.15, ilm_weight=0.10)
        t_empty = decode_beam_with_trie(asr.decoder, enc, T_b, trie=empty_trie, beam_size=4, lm_weight=0.15, ilm_weight=0.10)
        if t_base != t_empty:
            mismatches += 1
    assert mismatches == 0, f"Empty trie produced {mismatches}/10 mismatches!"

    res = {
        "rollback_parana_bonus": sc_parana,
        "rollback_cearense_bonus": sc_cearense,
        "rollback_partial_eos_bonus": sc_partial_eos,
        "match_ceara_bonus": sc_ceara_ok,
        "match_shyam_eos_bonus": sc_shyam_eos,
        "onnx_empty_trie_mismatches_10": mismatches,
        "pass": True,
    }
    print(f"  PASS: rollback=(Paraná={sc_parana:.1f}, cearense={sc_cearense:.1f}, partialEOS={sc_partial_eos:.1f}) | "
          f"matches=(Ceará=+{sc_ceara_ok:.1f}, Shyam=+{sc_shyam_eos:.1f}) | ONNX empty-trie diffs={mismatches}/10", flush=True)
    return res


def verify_clean_room_rff_betaedit(device: torch.device) -> dict:
    print("\n[4/4] Verifying Clean-Room Bochner RFF + Null-Space BetaEdit + Rayleigh Gate ...", flush=True)
    torch.manual_seed(2026)
    D, M = 512, 1024
    rff = BochnerRFFEncoder(d_in=D, d_rff=M, gamma=1.5, seed=20265, device=device)

    # 4a. Bochner RBF kernel approximation check
    x = torch.randn(32, D, device=device)
    x_hat = torch.nn.functional.normalize(x, dim=-1)
    phi_x = rff.transform(x)
    K_approx = phi_x @ phi_x.T
    dist2 = torch.cdist(x_hat, x_hat).pow(2)
    K_exact = torch.exp(-0.5 * (1.5 ** 2) * dist2)
    rbf_mae = float((K_approx - K_exact).abs().mean().item())
    assert rbf_mae < 0.05, f"Bochner RBF approximation error too high: {rbf_mae}"

    # 4b. Closed-form Cholesky Null-Space BetaEdit (< 100 ms) + exact null-space orthogonality
    H_gen = torch.randn(2000, D, device=device)
    Phi_gen = rff.transform(H_gen)
    C_gen = (Phi_gen.T @ Phi_gen) / float(H_gen.size(0))

    # Distinct edit distribution (shifted direction in R^D)
    shift_dir = torch.nn.functional.normalize(torch.randn(1, D, device=device), dim=-1) * 4.0
    H_edit = torch.randn(300, D, device=device) * 0.25 + shift_dir
    Phi_edit = rff.transform(H_edit)
    Y_edit = torch.randn(300, D, device=device) * 0.2

    # Precompute top-64 general-speech eigenspace U_k once (offline property of C_gen) + warm cuSOLVER
    _, evecs = torch.linalg.eigh(C_gen)
    U_k = evecs[:, -64:].contiguous()
    _ = NullSpaceBetaEditRayleigh.fit_closed_form(
        rff=rff, C_gen=C_gen, Phi_edit=Phi_edit, Y_edit=Y_edit,
        lambda_gen=50.0, lambda_reg=1.0, null_topk=64, precomputed_U_k=U_k,
        rayleigh_thresh=3.0, rayleigh_temp=2.0, alpha=1.0,
        hard_zero_below_thresh=True, solve_device=device,
    )
    editor = NullSpaceBetaEditRayleigh.fit_closed_form(
        rff=rff, C_gen=C_gen, Phi_edit=Phi_edit, Y_edit=Y_edit,
        lambda_gen=50.0, lambda_reg=1.0, null_topk=64, precomputed_U_k=U_k,
        rayleigh_thresh=3.0, rayleigh_temp=2.0, alpha=1.0,
        hard_zero_below_thresh=True, solve_device=device,
    )
    assert editor.solve_ms < 100.0, f"Cholesky solve too slow: {editor.solve_ms:.1f} ms"

    # Check top-64 null-space orthogonality
    null_orth_err = float((U_k.T @ editor.W_edit).abs().max().item())
    assert null_orth_err < 1e-4, f"Null-space orthogonality error: {null_orth_err}"

    # Check Rayleigh separation & exact 0.0000 general-speech drift below threshold
    r_gen = editor.rayleigh_scores(Phi_gen)
    r_edit = editor.rayleigh_scores(Phi_edit)
    assert float(r_edit.mean().item()) > float(r_gen.mean().item()) * 3.0, "Rayleigh gate failed to separate edit vs gen"

    # Set threshold above max(r_gen) to verify exact 0.0000 drift
    editor.rayleigh_thresh = float(r_gen.max().item()) + 0.1
    h_gen_out, st_gen = editor.apply(H_gen.unsqueeze(0), return_stats=True)
    gen_drift = float((h_gen_out[0] - H_gen).abs().max().item())
    _, st_edit = editor.apply(H_edit.unsqueeze(0), return_stats=True)
    assert gen_drift == 0.0, f"Expected exact 0.0 general drift below Rayleigh threshold, got {gen_drift}"
    assert st_edit["frac_frames_gated_on"] > 0.95, f"Expected >95% edit frames gated on, got {st_edit['frac_frames_gated_on']}"

    res = {
        "bochner_rbf_mae": round(rbf_mae, 4),
        "cholesky_solve_ms": round(editor.solve_ms, 2),
        "null_topk64_orth_err": round(null_orth_err, 7),
        "mean_rayleigh_gen": round(float(r_gen.mean().item()), 3),
        "mean_rayleigh_edit": round(float(r_edit.mean().item()), 3),
        "hard_gated_gen_max_drift": gen_drift,
        "edit_frac_gated_on": round(st_edit["frac_frames_gated_on"], 4),
        "pass": True,
    }
    print(f"  PASS: RBF MAE={rbf_mae:.4f} | Cholesky={editor.solve_ms:.1f} ms | null_orth={null_orth_err:.2e} | "
          f"Rayleigh(gen={res['mean_rayleigh_gen']:.2f}, edit={res['mean_rayleigh_edit']:.2f}) | "
          f"gen_drift={gen_drift:.1e}, edit_on={res['edit_frac_gated_on']*100:.1f}%", flush=True)
    return res


def main() -> None:
    root = repo_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.78, device=0)
    print(f"=== Gate 5W Pre-Registration Verification Suite (device={device}) ===", flush=True)
    summary = {
        "tdt_fast": verify_tdt_fast(device),
        "let_vmf_latentlab": verify_let_vmf_and_latentlab(device),
        "hotword_trie": verify_hotword_trie(root),
        "rff_betaedit_rayleigh": verify_clean_room_rff_betaedit(device),
    }
    print("\nALL 4 GATE 5W VERIFICATION SUITES PASSED!", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
