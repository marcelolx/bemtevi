"""Pre-training mathematical, parity, parameter-budget, and GTX 1650 VRAM verification for Gate 5D."""

from __future__ import annotations

import json
import time

import torch
import torch.nn.functional as F
import torchaudio

from bemtevi.v2.model_v2 import FastConformerV2ASR, V2Config
from bemtevi.v2.phase5_5d_models import (
    BidirectionalHybridAttentionV3,
    FastConformerV3ASR,
    build_gate5d_config,
)
from bemtevi.v2.phase5_5d_tdt import tdt_loss


def verify_tdt_rnnt_reduction() -> dict:
    """Verify TDT with D=(0,1) and P_dur_nb(0)->1 reduces identically to torchaudio rnnt_loss (<1e-5)."""
    torch.manual_seed(123)
    B, T, U, V = 3, 11, 5, 17
    z_tok = torch.randn(B, T, U + 1, V, dtype=torch.float32, requires_grad=True)
    # Force P_dur_nb(0) -> 1 (d=0 for non-blank); for blank, D_blank={1} so log_softmax([z_dur[1]]) == 0.0!
    z_dur = torch.zeros(B, T, U + 1, 2, dtype=torch.float32)
    z_dur[..., 0] = 60.0
    z_dur[..., 1] = -60.0
    z_dur.requires_grad_(True)

    targets = torch.randint(1, V, (B, U), dtype=torch.int32)
    T_lens = torch.tensor([11, 8, 5], dtype=torch.int32)
    U_lens = torch.tensor([5, 3, 2], dtype=torch.int32)

    # Reference torchaudio RNN-T loss
    z_ref = z_tok.detach().clone().requires_grad_(True)
    loss_ref = torchaudio.functional.rnnt_loss(z_ref, targets, T_lens, U_lens, blank=0, reduction="sum")
    loss_ref.backward()

    # Our exact TDT loss
    logits_tdt = torch.cat([z_tok, z_dur], dim=-1)
    loss_tdt = tdt_loss(logits_tdt, targets, T_lens, U_lens, durations=(0, 1), blank=0, reduction="sum")
    loss_tdt.backward()

    loss_diff = float((loss_tdt - loss_ref).abs().item())
    grad_diff = float((z_tok.grad - z_ref.grad).abs().max().item())
    assert loss_diff < 1e-5, f"TDT->RNN-T loss mismatch: {loss_diff}"
    assert grad_diff < 1e-5, f"TDT->RNN-T grad mismatch: {grad_diff}"
    return {
        "loss_ref": round(float(loss_ref.item()), 6),
        "loss_tdt": round(float(loss_tdt.item()), 6),
        "loss_abs_diff": loss_diff,
        "grad_max_abs_diff": grad_diff,
    }


def verify_tdt_finite_diff() -> dict:
    """Verify exact analytic TDT gradients via central finite differences in FP64 (<1e-4) AND FP32 (<1e-3)."""
    torch.manual_seed(456)
    B, T, U, V = 2, 7, 4, 6
    durations = (0, 1, 2, 3, 4)
    n_dur = len(durations)
    logits = torch.randn(B, T, U + 1, V + n_dur, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[1, 2, 3, 4], [5, 2, 0, 0]], dtype=torch.int64)
    T_lens = torch.tensor([7, 3], dtype=torch.int64)  # includes T_b=3 < D_max=4 edge case!
    U_lens = torch.tensor([4, 2], dtype=torch.int64)

    loss = tdt_loss(logits, targets, T_lens, U_lens, durations=durations, blank=0, reduction="sum")
    loss.backward()
    analytic = logits.grad.detach().clone()

    # Exact central finite difference over every single element
    eps = 1e-6
    num_grad = torch.zeros_like(analytic)
    with torch.no_grad():
        flat_l = logits.detach().view(-1)
        flat_n = num_grad.view(-1)
        for i in range(flat_l.numel()):
            orig = flat_l[i].item()
            flat_l[i] = orig + eps
            lp = float(tdt_loss(flat_l.view_as(logits), targets, T_lens, U_lens, durations=durations, blank=0, reduction="sum").item())
            flat_l[i] = orig - eps
            lm = float(tdt_loss(flat_l.view_as(logits), targets, T_lens, U_lens, durations=durations, blank=0, reduction="sum").item())
            flat_l[i] = orig
            flat_n[i] = (lp - lm) / (2.0 * eps)

    max_diff_fp64 = float((analytic - num_grad).abs().max().item())
    # Also check FP32 vs FP64 analytic gradient
    l32 = logits.detach().float().requires_grad_(True)
    loss32 = tdt_loss(l32, targets, T_lens, U_lens, durations=durations, blank=0, reduction="sum")
    loss32.backward()
    max_diff_fp32 = float((l32.grad.double() - num_grad).abs().max().item())

    # Check U_b = 0 edge case (empty target sequence)
    l_u0 = torch.randn(1, 5, 1, V + n_dur, dtype=torch.float64, requires_grad=True)
    loss_u0 = tdt_loss(
        l_u0,
        torch.zeros((1, 0), dtype=torch.int64),
        torch.tensor([5]),
        torch.tensor([0]),
        durations=durations,
        blank=0,
        reduction="sum",
    )
    loss_u0.backward()
    assert torch.isfinite(loss_u0) and torch.isfinite(l_u0.grad).all()

    assert max_diff_fp64 < 1e-7, f"TDT FP64 finite-diff grad mismatch: {max_diff_fp64}"
    assert max_diff_fp32 < 1e-4, f"TDT FP32 finite-diff grad mismatch: {max_diff_fp32}"
    return {
        "fp64_central_fd_max_abs_diff": max_diff_fp64,
        "fp32_vs_fp64_fd_max_abs_diff": max_diff_fp32,
        "u0_edge_case_loss": round(float(loss_u0.item()), 6),
    }


def verify_swa_chunked_exactness() -> dict:
    """Verify O(T*W) block-chunked Local-SWA matches dense (T,T) band-masked SDPA to <1e-5 FP32."""
    torch.manual_seed(789)
    attn = BidirectionalHybridAttentionV3(
        dim=256, n_heads=4, dropout=0.0, use_g6_attn_gate=True, use_rope=True, swa_radius=16, swa_chunk_size=32
    ).eval()
    results = {}
    for T, lens in [(25, [25, 12]), (64, [64, 41]), (157, [157, 93]), (375, [375, 200])]:
        B = len(lens)
        x = torch.randn(B, T, 256)
        lens_t = torch.tensor(lens, dtype=torch.long)
        vm = torch.arange(T).unsqueeze(0) < lens_t.unsqueeze(1)
        with torch.no_grad():
            y_chunk = attn(x, vm)

            # Reference dense (T, T) band-masked forward
            h = attn.norm(x)
            q = attn.rope(attn.q_norm(attn.wq(h).view(B, T, 4, 64).transpose(1, 2)))
            k = attn.rope(attn.k_norm(attn.wk(h).view(B, T, 4, 64).transpose(1, 2)))
            v = attn.wv(h).view(B, T, 4, 64).transpose(1, 2)
            idx = torch.arange(T)
            band = (idx[:, None] - idx[None, :]).abs() <= 16
            allowed = band.view(1, 1, T, T) & vm.view(B, 1, 1, T)
            any_ok = allowed.any(dim=-1, keepdim=True)
            allowed = torch.where(any_ok, allowed, F.one_hot(torch.zeros(1, dtype=torch.long), T).bool().view(1, 1, 1, T))
            bias = torch.zeros((B, 1, T, T))
            bias.masked_fill_(~allowed, float("-inf"))
            y_ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False)
            g = torch.sigmoid(attn.g_proj(h)).transpose(1, 2).unsqueeze(-1)
            y_ref = (y_ref * g).transpose(1, 2).contiguous().view(B, T, 256)
            y_ref = attn.wo(y_ref) * vm.unsqueeze(-1).float()

            diff = float((y_chunk - y_ref).abs().max().item())
            assert diff < 1e-5, f"SWA chunked vs dense mismatch at T={T}: {diff}"
            results[f"T={T}"] = diff
    return results


def verify_anchor_v2_parity() -> dict:
    """Verify 5d_anchor_v2 matches FastConformerV2ASR (41a_g6) bit-for-bit at init & forward."""
    v2 = FastConformerV2ASR(V2Config(init_seed=42, use_g6_attn_gate=True)).eval()
    v3 = FastConformerV3ASR(build_gate5d_config("5d_anchor_v2", seed=42)).eval()
    sd2, sd3 = v2.state_dict(), v3.state_dict()
    assert set(sd2.keys()) == set(sd3.keys()), f"Key diff: {set(sd2.keys()) ^ set(sd3.keys())}"
    max_w_diff = max(float((sd2[k] - sd3[k]).abs().max().item()) for k in sd2)
    assert max_w_diff == 0.0, f"Weight init mismatch vs V2: {max_w_diff}"

    torch.manual_seed(99)
    wav = torch.randn(2, 32000)
    wl = torch.tensor([32000, 20000])
    with torch.no_grad():
        e2, l2, _ = v2.encode(wav, wl)
        e3, l3, _ = v3.encode(wav, wl)
    fwd_diff = float((e2 - e3).abs().max().item())
    assert fwd_diff < 1e-6 and torch.equal(l2, l3), f"Forward parity mismatch: {fwd_diff}"
    return {"max_weight_init_diff": max_w_diff, "max_encode_diff": fwd_diff}


def verify_engram_causality_streaming_int4_sparse() -> dict:
    """Verify Engram pred_net causality, streaming parity, packed-INT4 host-RAM parity, and SparseAdam."""
    torch.manual_seed(321)
    model = FastConformerV3ASR(build_gate5d_config("5d_engram_pred", seed=42)).eval()
    pn = model.pred_net
    assert pn.engram is not None

    # Set non-zero out_scale and conv_weight so Engram is strongly active!
    with torch.no_grad():
        pn.engram.out_scale.uniform_(-0.5, 0.5)
        pn.engram.conv_weight.normal_(0.0, 0.2)
        pn.engram.gate_bias.fill_(0.3)

    B, L = 2, 16
    toks = torch.randint(0, 1536, (B, L), dtype=torch.long)
    toks[:, 0] = 0

    # 1. Strict causality: mutate tokens[:, 8:] -> positions 0..7 must have EXACT 0.0 diff!
    toks_mut = toks.clone()
    toks_mut[:, 8:] = (toks_mut[:, 8:] + 77) % 1536
    with torch.no_grad():
        h_orig, _ = pn(toks)
        h_mut, _ = pn(toks_mut)
    causal_diff = float((h_orig[:, :8] - h_mut[:, :8]).abs().max().item())
    assert causal_diff == 0.0, f"Causality leak detected: {causal_diff}"

    # 2. Streaming FP32 parity vs parallel forward
    with torch.no_grad():
        lstm_st, eng_st = None, None
        steps_out = []
        for u in range(L):
            h_u, lstm_st, eng_st = pn.forward_step(toks[:, u : u + 1], lstm_st, eng_st)
            steps_out.append(h_u)
        h_stream_fp32 = torch.cat(steps_out, dim=1)
    stream_fp32_diff = float((h_orig - h_stream_fp32).abs().max().item())
    assert stream_fp32_diff < 1e-5, f"Streaming FP32 parity fail: {stream_fp32_diff}"

    # 3. Real packed-INT4 CPU host-RAM streaming vs parallel fake-quant INT4 parity!
    with torch.no_grad():
        pn.engram.int4_table_fakequant = True
        h_par_int4, _ = pn(toks)

        pn.engram.int4_table_fakequant = False
        packed_tabs = pn.engram.build_cpu_packed_int4_tables()
        packed_bytes = sum(p.numel() * p.element_size() for p, _ in packed_tabs)
        scale_bytes = sum(s.numel() * s.element_size() for _, s in packed_tabs)
        assert packed_bytes == 1048576, f"Expected exact 1.00 MiB packed INT4, got {packed_bytes}"

        lstm_st, eng_st = None, None
        steps_int4 = []
        for u in range(L):
            h_u, lstm_st, eng_st = pn.forward_step(toks[:, u : u + 1], lstm_st, eng_st)
            steps_int4.append(h_u)
        h_stream_int4 = torch.cat(steps_int4, dim=1)
        pn.engram.clear_cpu_packed_int4_tables()

    stream_int4_diff = float((h_par_int4 - h_stream_int4).abs().max().item())
    assert stream_int4_diff < 1e-5, f"Streaming INT4 host-RAM parity fail: {stream_int4_diff}"

    # 4. Engram-On vs Engram-Off check
    with torch.no_grad():
        pn.engram.engram_enabled = False
        h_off, _ = pn(toks)
        pn.engram.engram_enabled = True
    on_off_diff = float((h_orig - h_off).abs().max().item())
    assert on_off_diff > 1e-3, f"Engram had negligible effect even with nonzero scale: {on_off_diff}"

    # 5. SparseAdam untouched-row invariant + gradient scaling
    model.train()
    muon_p, adamw_p, sparse_p = model.split_optimizer_params()
    assert len(sparse_p) == 2
    before_tabs = [p.detach().clone() for p in sparse_p]
    opt_s = torch.optim.SparseAdam(sparse_p, lr=3e-3, betas=(0.9, 0.95))
    h_tr, _ = pn(toks)
    loss_tr = h_tr.pow(2).mean()
    loss_tr.backward()
    for p in sparse_p:
        assert p.grad is not None and p.grad.is_sparse
        p.grad.mul_(0.5)  # verify scalar mul_ works on sparse grad
    # Ensure dense clip_grad_norm_ works without sparse params
    torch.nn.utils.clip_grad_norm_(muon_p + adamw_p, 1.0)
    opt_s.step()
    opt_s.zero_grad(set_to_none=True)

    changed_rows = [int(((p.detach() - b).abs().sum(dim=-1) > 0).sum().item()) for p, b in zip(sparse_p, before_tabs)]
    assert all(0 < c <= B * L for c in changed_rows), f"SparseAdam touched unexpected row count: {changed_rows}"

    return {
        "causality_leak_max_abs_diff": causal_diff,
        "stream_fp32_max_abs_diff": stream_fp32_diff,
        "stream_packed_int4_max_abs_diff": stream_int4_diff,
        "packed_int4_payload_bytes": packed_bytes,
        "packed_int4_scale_bytes": scale_bytes,
        "engram_on_vs_off_max_abs_diff": round(on_off_diff, 5),
        "sparse_adam_changed_rows_out_of_32768": changed_rows,
    }


def verify_params_and_vram() -> dict:
    """Verify all 5 arms satisfy +-3% active params and <3,200 MiB peak VRAM on GTX 1650."""
    arms = ["5d_anchor_v2", "5d_tdt", "5d_stem4x_40ms", "5d_swa_nope_g6", "5d_engram_pred"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.78, device=0)

    # Worst-case synthetic batch matching max_batch_sec=96s (12 clips x 8.0s = 96.0s, U=38 tokens)
    B_sim = 12
    wav_sim = torch.randn(B_sim, int(8.0 * 16000), device=device)
    wl_sim = torch.full((B_sim,), int(8.0 * 16000), dtype=torch.long, device=device)
    tgt_sim = torch.randint(1, 1536, (B_sim, 38), dtype=torch.int32, device=device)
    tl_sim = torch.full((B_sim,), 38, dtype=torch.int32, device=device)
    ctc_sim = tgt_sim.reshape(-1).long()

    anchor_active = None
    report = {}
    for arm in arms:
        cfg = build_gate5d_config(arm, seed=42)
        m = FastConformerV3ASR(cfg).to(device)
        hw = 62 if cfg.stem_stride == 4 else 31
        acct = m.count_params_and_bytes(fold_half_width=hw)
        if anchor_active is None:
            anchor_active = acct["active_params"]
        pct_delta = 100.0 * (acct["active_params"] - anchor_active) / anchor_active
        assert abs(pct_delta) <= 3.0, f"{arm} active params delta {pct_delta:+.2f}% exceeds +-3%!"

        # Check fold parity on a short probe
        m.eval()
        hw = 62 if cfg.stem_stride == 4 else 31
        folded = m.fold_v3_for_export(half_width=hw).to(device).eval()
        pf = torch.randn(2, 240, 80, device=device)
        pml = torch.tensor([240, 180], dtype=torch.long, device=device)
        with torch.no_grad():
            eo, _, _ = m.encode_from_feats(pf, pml)
            ef, _, _ = folded.encode_from_feats(pf, pml)
            fold_diff = float((eo - ef).abs().max().item())
        del folded

        # Training step VRAM & timing smoke test (with exact max_joint_elems=28000 chunking)
        m.train()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        enc, enc_lens, _ = m.encode(wav_sim, wl_sim, apply_specaug=True)
        enc_det = enc.detach().requires_grad_(True)
        ctc_lp = F.log_softmax(m.ctc_head(enc_det).float(), dim=-1).transpose(0, 1)
        ctc_l = F.ctc_loss(ctc_lp, ctc_sim, enc_lens, tl_sim.long(), blank=0, reduction="sum", zero_infinity=True)
        (0.3 * ctc_l).backward()

        enc_lens_cpu = enc_lens.cpu().tolist()
        tl_cpu = tl_sim.cpu().tolist()
        i = 0
        while i < B_sim:
            j = i + 1
            st, su = enc_lens_cpu[i], tl_cpu[i]
            while j < B_sim:
                nt, nu = max(st, enc_lens_cpu[j]), max(su, tl_cpu[j])
                if (j - i + 1) * nt * (nu + 1) > 28000:
                    break
                st, su = nt, nu
                j += 1
            e_sub = enc_det[i:j, :st].contiguous()
            t_sub = tgt_sim[i:j, :su].contiguous()
            el_sub = enc_lens[i:j].to(torch.int32).contiguous()
            tl_sub = tl_sim[i:j].contiguous()
            sos = torch.zeros((j - i, 1), dtype=torch.long, device=device)
            pred_out, _ = m.pred_net(torch.cat([sos, t_sub.long()], dim=1))
            joint_sub = m.joint_net(e_sub, pred_out)
            if cfg.use_tdt:
                r_loss = tdt_loss(joint_sub.float(), t_sub, el_sub, tl_sub, durations=cfg.tdt_durations, blank=0, reduction="sum")
            else:
                r_loss = torchaudio.functional.rnnt_loss(joint_sub.float(), t_sub, el_sub, tl_sub, blank=0, reduction="sum")
            r_loss.backward()
            del joint_sub, pred_out, r_loss
            i = j

        enc.backward(enc_det.grad)
        if device.type == "cuda":
            torch.cuda.synchronize()
            vram_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
            vram_alloc = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        else:
            vram_mib = vram_alloc = 0.0
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        assert vram_mib < 3200.0, f"{arm} exceeded 3200 MiB VRAM cap: {vram_mib}"

        report[arm] = {
            "active_params": acct["active_params"],
            "active_delta_pct": round(pct_delta, 3),
            "engram_table_params": acct["engram_table_params"],
            "deployed_w4a8_mib": acct["deployed_w4a8_bytes"]["total_mib"],
            "engram_ram_mib": acct["deployed_w4a8_bytes"]["engram_ram_mib"],
            "fold_half_width": hw,
            "fold_parity_max_diff": round(fold_diff, 7),
            "smoke_96s_step_ms": dt_ms,
            "smoke_peak_vram_reserved_mib": vram_mib,
            "smoke_peak_vram_alloc_mib": vram_alloc,
        }
        del m, enc, enc_det, ctc_lp, ctc_l
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return report


def main() -> None:
    out = {
        "1_tdt_rnnt_reduction": verify_tdt_rnnt_reduction(),
        "2_tdt_finite_diff": verify_tdt_finite_diff(),
        "3_swa_chunked_exactness": verify_swa_chunked_exactness(),
        "4_anchor_v2_parity": verify_anchor_v2_parity(),
        "5_engram_causality_streaming_int4_sparse": verify_engram_causality_streaming_int4_sparse(),
        "6_params_and_vram_smoke": verify_params_and_vram(),
    }
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
