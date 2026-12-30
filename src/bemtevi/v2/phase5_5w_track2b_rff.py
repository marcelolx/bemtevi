"""Phase 5.5 — Gate 5W Track 5W.2 Arm B: Clean-Room Bochner RFF + Null-Space BetaEdit + Rayleigh Gate.

Strictly Clean-Room First-Principles Implementation (Production 97.9M FP32 `stage3_rl.pt`, read-only):
  1. Verifies `phase5/gate5w_prereg.json` SHA-256 strictly before running.
  2. Accumulates general PT-BR encoder feature covariance `C_gen = (1/N) Phi_gen^T Phi_gen` (1024x1024)
     from 2,000 deterministically sampled clips of `phase2/subsets/train_16a_40h.jsonl`, plus offline
     top-64 general eigenspace `U_64` and general Rayleigh distribution quantiles.
  3. Builds a strictly zero-blind-overlap targeted mistake-correction split from `data/val.jsonl`:
       - Multi-speaker refs (>=2 clips): clip 0 -> `val_adapt_pool`, speakers 1..k -> `val_adapt_holdout`
         (strictly unseen speakers reading the same sentences/entities!).
       - Single-speaker refs: -> `val_clean_untouched` (general-speech drift check during val tuning!).
       - Selects all baseline error clips in `val_adapt_pool` (augmented to >=50 from `dev_multidomain_16a.jsonl`
         if needed -> N=50..100 error clips) and builds `val_spk_retest` (noisy re-recording of those error clips).
  4. Solves closed-form Cholesky `NullSpaceBetaEditRayleigh` (< 100 ms!) from 1-step teacher-forced CTC
     encoder frame targets (`zero backprop through encoder weights, zero replay!`), tuning
     `(lambda_gen, null_topk, rayleigh_quantile_thresh, alpha)` STRICTLY on val splits.
  5. Compares locked Arm B directly head-to-head against Arm A (Rollback-Safe Hotword Trie) on the
     EXACT SAME `val_adapt_holdout` and `val_spk_retest` splits!
  6. Evaluates locked Arm B ONCE on blind `fleurs_test_clean` (909) & `cv_test_clean` (300) (1,209 clips)
     with 10,000-resample paired cluster bootstraps (`seed=2026`) verifying `<= +0.05 pp` general-speech drift!
"""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from bemtevi.runtime import BemTeVi, SAMPLE_RATE, split_audio_at_pauses
from bemtevi.v2.eval_blind_v2 import load_split_waveforms
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, paired_cluster_bootstrap_v2
from bemtevi.v2.model_v2 import FastConformerV2ASR, V2Config
from bemtevi.v2.phase5_5w_hotword_trie import SubwordHotwordTrie, decode_beam_with_trie
from bemtevi.v2.phase5_5w_rff_betaedit import (
    BochnerRFFEncoder,
    NullSpaceBetaEditRayleigh,
    compute_teacher_forced_ctc_frame_targets,
)
from bemtevi.v2.phase5_5w_track2a_trie import (
    build_domain_lexicon,
    build_train_vocab_and_distractor_pool,
)
from bemtevi.v2.run_gate41a import read_wav_fast, verify_prereg_sha256
from bemtevi.v2.text_norm import normalize_ptbr_eval, normalize_ptbr_truecase
from bemtevi.v2.tokenizer import repo_root


def load_production_stage3_rl(ckpt_path: Path, device: torch.device) -> FastConformerV2ASR:
    """Load read-only production 97.9M FP32 `stage3_rl.pt` checkpoint."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg_dict = dict(ck["cfg"])
    cfg = V2Config(**{k: v for k, v in cfg_dict.items() if k in V2Config.__dataclass_fields__})
    model = FastConformerV2ASR(cfg)
    model.load_state_dict(ck["state_dict"], strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device).eval()


@torch.no_grad()
def encode_wav_chunked(
    model: FastConformerV2ASR,
    wav: np.ndarray,
    device: torch.device,
    max_chunk_sec: float = 20.0,
) -> list[tuple[torch.Tensor, int]]:
    """Encode a waveform into pause-split chunk hidden states `(enc (1, T, 512), T)`."""
    chunks = split_audio_at_pauses(wav, SAMPLE_RATE, min_chunk_sec=8.0, max_chunk_sec=max_chunk_sec)
    out = []
    for _, _, seg in chunks:
        if len(seg) < 400:
            seg = np.pad(seg, (0, 400 - len(seg)))
        wt = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0).to(device)
        wl = torch.tensor([len(seg)], dtype=torch.long, device=device)
        enc, el, _ = model.encode(wt, wl, apply_specaug=False)
        T = int(el[0].item())
        out.append((enc[:, :T, :].contiguous(), T))
    return out


@torch.no_grad()
def decode_from_cached_enc(
    model: FastConformerV2ASR,
    enc_chunks: list[tuple[torch.Tensor, int]],
    sp: spm.SentencePieceProcessor,
    editor: NullSpaceBetaEditRayleigh | None = None,
) -> tuple[str, dict]:
    """Greedy RNN-T decode from cached encoder states with optional Rayleigh-gated Null-Space BetaEdit."""
    parts: list[str] = []
    tot_frames = 0
    gated_frames = 0
    max_delta = 0.0
    max_logit_drift = 0.0
    sum_logit_drift = 0.0

    for enc, T in enc_chunks:
        tot_frames += T
        if editor is not None:
            enc_ed, st = editor.apply(enc, return_stats=True)
            gated_frames += int(round(st["frac_frames_gated_on"] * T))
            max_delta = max(max_delta, float(st["max_abs_delta_h"]))
            if st["max_abs_delta_h"] > 0.0:
                l0 = model.ctc_head(enc)
                l1 = model.ctc_head(enc_ed)
                ld = (l1 - l0).abs()
                max_logit_drift = max(max_logit_drift, float(ld.max().item()))
                sum_logit_drift += float(ld.mean().item()) * T
            enc_use = enc_ed
        else:
            enc_use = enc
        el = torch.tensor([T], dtype=torch.long, device=enc_use.device)
        txt = model.decode_rnnt_greedy(enc_use, el, sp, max_sym_per_frame=5)[0]
        if txt:
            parts.append(txt)

    return " ".join(parts).strip(), {
        "total_frames": tot_frames,
        "gated_frames": gated_frames,
        "max_abs_delta_h": max_delta,
        "max_abs_ctc_logit_drift": max_logit_drift,
        "mean_abs_ctc_logit_drift": sum_logit_drift / max(1, tot_frames),
    }


@torch.no_grad()
def accumulate_c_gen(
    model: FastConformerV2ASR,
    rff: BochnerRFFEncoder,
    train_jsonl: Path,
    data_dir: Path,
    num_clips: int,
    sample_seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[torch.Tensor], dict]:
    """Stream `num_clips` disjoint PT-BR training clips to accumulate general covariance C_gen (M x M)."""
    rows = [json.loads(l) for l in train_jsonl.open(encoding="utf-8") if l.strip()]
    rng = random.Random(int(sample_seed))
    rng.shuffle(rows)
    chosen = rows[: min(int(num_clips), len(rows))]

    M = rff.d_rff
    gram_sum = torch.zeros((M, M), dtype=torch.float64, device=device)
    n_frames = 0
    cal_phis: list[torch.Tensor] = []  # keep 200 clips' RFFs to measure general Rayleigh quantiles!

    t0 = time.perf_counter()
    for idx, r in enumerate(chosen):
        w = read_wav_fast(str(data_dir / r["audio"]))
        if len(w) < 400:
            continue
        wt = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).unsqueeze(0).to(device)
        wl = torch.tensor([len(w)], dtype=torch.long, device=device)
        enc, el, _ = model.encode(wt, wl, apply_specaug=False)
        T = int(el[0].item())
        h = enc[0, :T, :]  # (T, D)
        phi = rff.transform(h)  # (T, M)
        gram_sum += (phi.double().T @ phi.double())
        n_frames += T
        if idx < 200:
            cal_phis.append(phi.cpu())
        if (idx + 1) % 500 == 0:
            print(f"  [C_gen] processed {idx+1}/{len(chosen)} clips ({n_frames:,} frames, {time.perf_counter()-t0:.1f}s)", flush=True)

    C_gen = (gram_sum / float(max(1, n_frames))).float()
    return C_gen, cal_phis, {"n_clips": len(chosen), "n_frames": n_frames, "elapsed_sec": round(time.perf_counter() - t0, 1)}


def evaluate_encoded_set(
    model: FastConformerV2ASR,
    enc_list: list[list[tuple[torch.Tensor, int]]],
    refs: list[str],
    sp: spm.SentencePieceProcessor,
    editor: NullSpaceBetaEditRayleigh | None = None,
) -> tuple[dict, list[dict], dict]:
    hyps = []
    tot_f = gated_f = 0
    max_dh = 0.0
    max_ld = 0.0
    sum_ld_f = 0.0
    t0 = time.perf_counter()
    for ec in enc_list:
        txt, st = decode_from_cached_enc(model, ec, sp, editor=editor)
        hyps.append(txt)
        tot_f += st["total_frames"]
        gated_f += st["gated_frames"]
        max_dh = max(max_dh, st["max_abs_delta_h"])
        max_ld = max(max_ld, st["max_abs_ctc_logit_drift"])
        sum_ld_f += st["mean_abs_ctc_logit_drift"] * st["total_frames"]
    wall = time.perf_counter() - t0
    summary, utts = compute_v2_utterance_stats(refs, hyps)
    diag = {
        "frac_frames_gated_on": round(gated_f / max(1, tot_f), 5),
        "max_abs_delta_h": round(max_dh, 6),
        "max_abs_ctc_logit_drift": round(max_ld, 6),
        "mean_abs_ctc_logit_drift": round(sum_ld_f / max(1, tot_f), 6),
        "decode_ms_per_clip": round(wall * 1000.0 / max(1, len(refs)), 2),
    }
    return summary, utts, diag


def main() -> None:
    root = repo_root()
    prereg, prereg_sha = verify_prereg_sha256(
        root / "phase5" / "gate5w_prereg.json",
        root / "phase5" / "gate5w_prereg.sha256",
    )
    print(f"[PREREG LOCKED] gate5w_prereg.json SHA-256 = {prereg_sha}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(prereg["hardware"]["cuda_memory_fraction"]), device=0)
        torch.cuda.reset_peak_memory_stats(device)

    p2 = prereg["track_5w2"]
    assets = p2["production_assets"]
    b_cfg = p2["arm_b_rff_betaedit"]
    data_dir = root / "data"
    sp = spm.SentencePieceProcessor(model_file=str(root / assets["tokenizer"]))

    out_dir = root / "phase5" / "results_5w"
    utts_dir = out_dir / "utts_5w2"
    out_dir.mkdir(parents=True, exist_ok=True)
    utts_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Step 1: Loading Production 97.9M FP32 stage3_rl.pt (read-only) & Accumulating C_gen ===", flush=True)
    model = load_production_stage3_rl(root / assets["fp32_stage3_rl_ckpt"], device)
    rff = BochnerRFFEncoder(
        d_in=int(b_cfg["d_in"]),
        d_rff=int(b_cfg["d_rff"]),
        gamma=float(b_cfg["gamma"]),
        seed=int(b_cfg["rff_seed"]),
        device=device,
    )
    C_gen, cal_phis_cpu, cgen_meta = accumulate_c_gen(
        model, rff, root / b_cfg["c_gen_source"], data_dir,
        num_clips=int(b_cfg["c_gen_num_clips"]),
        sample_seed=int(b_cfg["c_gen_sample_seed"]),
        device=device,
    )
    # Precompute top-64 general speech eigenspace U_64 once offline!
    _, evecs = torch.linalg.eigh(C_gen)
    U_64 = evecs[:, -64:].contiguous()
    cal_phi_all = torch.cat(cal_phis_cpu, dim=0).to(device)  # (~15k general frames)
    print(f"  C_gen ready: {cgen_meta} | cal_frames={cal_phi_all.size(0):,}", flush=True)

    # =========================================================================
    # STEP 2: DISJOINT VAL ADAPTATION SPLIT (ZERO BLIND-TEST OVERLAP!)
    # =========================================================================
    print("\n=== Step 2: Building Disjoint Val Speaker-Holdout & Noisy-Retest Adaptation Splits ===", flush=True)
    vc_wavs, vc_refs, _ = load_split_waveforms(data_dir / "val.jsonl", data_dir, speaker_seed=None)
    vs_wavs, vs_refs, _ = load_split_waveforms(data_dir / "val.jsonl", data_dir, speaker_seed=12345)

    ref_groups: dict[str, list[int]] = defaultdict(list)
    for idx, ref in enumerate(vc_refs):
        ref_groups[normalize_ptbr_eval(ref)].append(idx)

    adapt_pool_idx: list[int] = []
    adapt_holdout_idx: list[int] = []
    untouched_idx: list[int] = []
    for norm_ref in sorted(ref_groups.keys()):
        idxs = ref_groups[norm_ref]
        if len(idxs) >= 2:
            adapt_pool_idx.append(idxs[0])
            adapt_holdout_idx.extend(idxs[1:])
        else:
            untouched_idx.append(idxs[0])

    # Encode val splits once
    vc_encs = [encode_wav_chunked(model, w, device) for w in vc_wavs]
    # Find error clips in adapt_pool
    error_pool_idx: list[int] = []
    for idx in adapt_pool_idx:
        hyp, _ = decode_from_cached_enc(model, vc_encs[idx], sp, editor=None)
        if normalize_ptbr_eval(hyp) != normalize_ptbr_eval(vc_refs[idx]):
            error_pool_idx.append(idx)

    # Keep only holdout clips whose reference had an error in adapt_pool (targeted!) + full holdout
    err_ref_norms = {normalize_ptbr_eval(vc_refs[i]) for i in error_pool_idx}
    targeted_holdout_idx = [i for i in adapt_holdout_idx if normalize_ptbr_eval(vc_refs[i]) in err_ref_norms]

    # Collect adaptation (wav, ref) pairs — augment with dev_multidomain error clips if N_err < 50
    adapt_wavs = [vc_wavs[i] for i in error_pool_idx]
    adapt_refs = [vc_refs[i] for i in error_pool_idx]
    n_val_err = len(adapt_wavs)
    if len(adapt_wavs) < 55:
        dm_wavs, dm_refs, _ = load_split_waveforms(root / "phase2" / "subsets" / "dev_multidomain_16a.jsonl", data_dir, speaker_seed=None)
        for w, ref in zip(dm_wavs, dm_refs):
            if len(adapt_wavs) >= 65:
                break
            ec = encode_wav_chunked(model, w, device)
            hyp, _ = decode_from_cached_enc(model, ec, sp, editor=None)
            if normalize_ptbr_eval(hyp) != normalize_ptbr_eval(ref):
                adapt_wavs.append(w)
                adapt_refs.append(ref)

    print(
        f"  val_adapt_pool={len(adapt_pool_idx)} (errors={n_val_err}) -> total adapt_error_clips={len(adapt_wavs)} | "
        f"val_adapt_holdout={len(adapt_holdout_idx)} (targeted_same_ref={len(targeted_holdout_idx)}) | "
        f"val_clean_untouched={len(untouched_idx)} | val_spk_retest={len(error_pool_idx)}",
        flush=True,
    )

    # Collect 1-step teacher-forced CTC frame deltas on the N targeted adaptation error clips
    phi_edit_list = []
    y_edit_list = []
    for w, ref in zip(adapt_wavs, adapt_refs):
        tc = normalize_ptbr_truecase(ref)
        t_ids = [int(i) for i in sp.encode(tc, out_type=int) if int(i) > 0]
        if len(w) < 400 or not t_ids:
            continue
        wt = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).unsqueeze(0).to(device)
        wl = torch.tensor([len(w)], dtype=torch.long, device=device)
        h0, dh, act = compute_teacher_forced_ctc_frame_targets(
            model, wt, wl, t_ids,
            step_eta=float(b_cfg["ctc_target_step_eta"]),
            max_delta_norm=float(b_cfg["ctc_target_max_delta_norm"]),
        )
        if act.any():
            phi_edit_list.append(rff.transform(h0[act]))
            y_edit_list.append(dh[act])

    Phi_edit = torch.cat(phi_edit_list, dim=0)
    Y_edit = torch.cat(y_edit_list, dim=0)
    print(f"  Extracted targeted edit frames: N_edit={Phi_edit.size(0):,} frames from {len(adapt_wavs)} error clips", flush=True)

    # Precompute edit covariance & general Rayleigh quantiles on cal_phi_all (calibration strictly on train_16a!)
    C_edit_base = (Phi_edit.T @ Phi_edit) / float(max(1, Phi_edit.size(0)))
    # Warm cuSOLVER once
    _ = NullSpaceBetaEditRayleigh.fit_closed_form(
        rff, C_gen, Phi_edit, Y_edit, lambda_gen=50.0, null_topk=64, precomputed_U_k=U_64, solve_device=device
    )
    r_cal = (
        (cal_phi_all * (cal_phi_all @ C_edit_base)).sum(dim=-1).clamp_min(0.0)
        / (cal_phi_all * (cal_phi_all @ C_gen)).sum(dim=-1).clamp_min(1e-6)
    )
    r_edit_self = (
        (Phi_edit * (Phi_edit @ C_edit_base)).sum(dim=-1).clamp_min(0.0)
        / (Phi_edit * (Phi_edit @ C_gen)).sum(dim=-1).clamp_min(1e-6)
    )
    q_map = {q: float(torch.quantile(r_cal, float(q)).item()) for q in b_cfg["val_grid"]["rayleigh_quantile_thresh"]}
    print(
        f"  Rayleigh separation: gen_mean={r_cal.mean().item():.3f} | edit_mean={r_edit_self.mean().item():.3f} | "
        f"gen_quantiles={ {k: round(v, 3) for k, v in q_map.items()} }",
        flush=True,
    )

    # Prepare val evaluation slices
    holdout_encs = [vc_encs[i] for i in adapt_holdout_idx]
    holdout_refs = [vc_refs[i] for i in adapt_holdout_idx]
    untouched_encs = [vc_encs[i] for i in untouched_idx]
    untouched_refs = [vc_refs[i] for i in untouched_idx]
    retest_encs = [encode_wav_chunked(model, vs_wavs[i], device) for i in error_pool_idx]
    retest_refs = [vs_refs[i] for i in error_pool_idx]
    self_encs = [vc_encs[i] for i in error_pool_idx]
    self_refs = [vc_refs[i] for i in error_pool_idx]

    base_hold, base_hold_u, _ = evaluate_encoded_set(model, holdout_encs, holdout_refs, sp, None)
    base_unt, base_unt_u, _ = evaluate_encoded_set(model, untouched_encs, untouched_refs, sp, None)
    base_ret, base_ret_u, _ = evaluate_encoded_set(model, retest_encs, retest_refs, sp, None)
    base_self, _, _ = evaluate_encoded_set(model, self_encs, self_refs, sp, None)
    print(
        f"  [VAL BASE FP32] holdout={base_hold['norm_wer_pct']:.2f}% | spk_retest={base_ret['norm_wer_pct']:.2f}% | "
        f"self_err={base_self['norm_wer_pct']:.2f}% | untouched={base_unt['norm_wer_pct']:.2f}%",
        flush=True,
    )

    # =========================================================================
    # STEP 3: STRICTLY VAL-ONLY GRID SEARCH (ZERO BLIND PEEKING!)
    # =========================================================================
    print("\n=== Step 3: Val-Only Grid Search for Clean-Room RFF-BetaEdit + Rayleigh Gate ===", flush=True)
    val_grid = []
    for lam_g in [float(x) for x in b_cfg["val_grid"]["lambda_gen"]]:
        for ntk in [int(x) for x in b_cfg["val_grid"]["null_topk"]]:
            uk = U_64 if ntk == 64 else None
            editor = NullSpaceBetaEditRayleigh.fit_closed_form(
                rff=rff, C_gen=C_gen, Phi_edit=Phi_edit, Y_edit=Y_edit,
                lambda_gen=lam_g, lambda_reg=1.0, null_topk=ntk, precomputed_U_k=uk,
                rayleigh_thresh=1.0, rayleigh_temp=2.0, alpha=1.0,
                hard_zero_below_thresh=True, solve_device=device,
            )
            solve_ms = round(editor.solve_ms, 2)
            for q in [float(x) for x in b_cfg["val_grid"]["rayleigh_quantile_thresh"]]:
                editor.rayleigh_thresh = q_map[q]
                for alpha in [float(x) for x in b_cfg["val_grid"]["alpha"]]:
                    editor.alpha = alpha
                    s_unt, _, d_unt = evaluate_encoded_set(model, untouched_encs, untouched_refs, sp, editor)
                    s_hld, _, d_hld = evaluate_encoded_set(model, holdout_encs, holdout_refs, sp, editor)
                    s_ret, _, d_ret = evaluate_encoded_set(model, retest_encs, retest_refs, sp, editor)
                    s_slf, _, _ = evaluate_encoded_set(model, self_encs, self_refs, sp, editor)

                    drift_unt = round(s_unt["norm_wer_pct"] - base_unt["norm_wer_pct"], 3)
                    d_hld_pp = round(s_hld["norm_wer_pct"] - base_hold["norm_wer_pct"], 3)
                    d_ret_pp = round(s_ret["norm_wer_pct"] - base_ret["norm_wer_pct"], 3)
                    d_slf_pp = round(s_slf["norm_wer_pct"] - base_self["norm_wer_pct"], 3)
                    avg_gain = round(0.5 * (d_hld_pp + d_ret_pp), 3)
                    row = {
                        "lambda_gen": lam_g,
                        "null_topk": ntk,
                        "rayleigh_quantile": q,
                        "rayleigh_thresh": round(q_map[q], 4),
                        "alpha": alpha,
                        "cholesky_solve_ms": solve_ms,
                        "val_untouched_drift_pp": drift_unt,
                        "val_holdout_wer_pct": s_hld["norm_wer_pct"],
                        "val_holdout_delta_pp": d_hld_pp,
                        "val_spk_retest_wer_pct": s_ret["norm_wer_pct"],
                        "val_spk_retest_delta_pp": d_ret_pp,
                        "val_self_err_wer_pct": s_slf["norm_wer_pct"],
                        "val_self_err_delta_pp": d_slf_pp,
                        "val_avg_holdout_retest_delta_pp": avg_gain,
                        "untouched_frac_gated": d_unt["frac_frames_gated_on"],
                        "holdout_frac_gated": d_hld["frac_frames_gated_on"],
                        "passes_val_drift_guard": drift_unt <= 0.05,
                    }
                    val_grid.append(row)
                    print(
                        f"  [lam={lam_g:5.0f} null={ntk:2d} q={q:.3f} a={alpha:.2f} | {solve_ms:4.1f}ms] "
                        f"hld={d_hld_pp:+5.2f}pp ret={d_ret_pp:+5.2f}pp self={d_slf_pp:+5.2f}pp | "
                        f"untDrift={drift_unt:+5.2f}pp (gated={d_unt['frac_frames_gated_on']*100:.2f}%)",
                        flush=True,
                    )

    eligible = [r for r in val_grid if r["passes_val_drift_guard"]]
    if not eligible:
        eligible = sorted(val_grid, key=lambda r: (r["val_untouched_drift_pp"], r["val_avg_holdout_retest_delta_pp"]))[:1]
    locked = min(eligible, key=lambda r: (r["val_avg_holdout_retest_delta_pp"], r["val_untouched_drift_pp"], r["cholesky_solve_ms"]))
    print(f"\n[LOCKED ARM B WINNER] {json.dumps(locked)}", flush=True)

    # Rebuild locked editor
    uk_lock = U_64 if int(locked["null_topk"]) == 64 else None
    locked_editor = NullSpaceBetaEditRayleigh.fit_closed_form(
        rff=rff, C_gen=C_gen, Phi_edit=Phi_edit, Y_edit=Y_edit,
        lambda_gen=float(locked["lambda_gen"]), lambda_reg=1.0,
        null_topk=int(locked["null_topk"]), precomputed_U_k=uk_lock,
        rayleigh_thresh=float(locked["rayleigh_thresh"]), rayleigh_temp=2.0,
        alpha=float(locked["alpha"]), hard_zero_below_thresh=True, solve_device=device,
    )
    # Re-evaluate val holdout & retest for exact bootstrap comparison
    b_hold_s, b_hold_u, b_hold_d = evaluate_encoded_set(model, holdout_encs, holdout_refs, sp, locked_editor)
    b_ret_s, b_ret_u, b_ret_d = evaluate_encoded_set(model, retest_encs, retest_refs, sp, locked_editor)

    # =========================================================================
    # STEP 4: HEAD-TO-HEAD VS ARM A (HOTWORD TRIE) ON EXACT SAME HOLDOUT/RETEST
    # =========================================================================
    print("\n=== Step 4: Head-to-Head Comparison vs Arm A (Hotword Trie) on Exact Same Val Holdout & Retest ===", flush=True)
    arm_a_summary_path = out_dir / "track5w2_arm_a_trie.json"
    if arm_a_summary_path.exists():
        arm_a_cfg = json.loads(arm_a_summary_path.read_text(encoding="utf-8"))["locked_val_config"]
    else:
        arm_a_cfg = {"beam_size": 4, "min_subword_len": 2, "bias_weight": 1.6}

    excl_jsonls = [root / p for p in p2["arm_a_hotword_trie"]["unrelated_drift_protocol"]["zero_overlap_asserted_against"]]
    train_vocab, distractor_pool, _ = build_train_vocab_and_distractor_pool(root, excl_jsonls)
    adapt_lex, _, n_adapt_pn = build_domain_lexicon(
        adapt_refs, train_vocab, distractor_pool, M=200, max_targets=50, seed=20265
    )
    asr_mc = BemTeVi(
        model_dir=root / assets["onnx_mckp75_dir"], variant="mckp75", threads=4, load_lm=True,
        tokenizer_path=root / assets["tokenizer"], lm_path=root / assets["lm_4gram"],
    )
    trie_h2h = SubwordHotwordTrie(
        asr_mc.sp, adapt_lex,
        bias_weight=float(arm_a_cfg["bias_weight"]),
        min_subword_len=int(arm_a_cfg["min_subword_len"]),
    )

    def _run_arm_a_slice(wavs_s: list[np.ndarray], refs_s: list[str], use_trie: bool) -> tuple[dict, list[dict]]:
        hyps = []
        for w in wavs_s:
            chunks = split_audio_at_pauses(w, SAMPLE_RATE, min_chunk_sec=8.0, max_chunk_sec=20.0)
            parts = []
            for _, _, seg in chunks:
                ep, tb = asr_mc._encode_chunk(seg)
                t_out = decode_beam_with_trie(
                    asr_mc.decoder, ep, tb, trie=(trie_h2h if use_trie else None),
                    beam_size=int(arm_a_cfg["beam_size"]),
                    lm_weight=float(assets["lm_weight"]),
                    ilm_weight=float(assets["ilm_weight"]),
                )
                if t_out:
                    parts.append(t_out)
            hyps.append(" ".join(parts).strip())
        return compute_v2_utterance_stats(refs_s, hyps)

    hold_wavs = [vc_wavs[i] for i in adapt_holdout_idx]
    ret_wavs = [vs_wavs[i] for i in error_pool_idx]
    a_hold_base, a_hold_base_u = _run_arm_a_slice(hold_wavs, holdout_refs, False)
    a_hold_trie, a_hold_trie_u = _run_arm_a_slice(hold_wavs, holdout_refs, True)
    a_ret_base, a_ret_base_u = _run_arm_a_slice(ret_wavs, retest_refs, False)
    a_ret_trie, a_ret_trie_u = _run_arm_a_slice(ret_wavs, retest_refs, True)

    n_boot = int(b_cfg["bootstrap_resamples"])
    b_seed = int(b_cfg["bootstrap_seed"])
    h2h = {
        "n_adapt_proper_nouns_in_trie": n_adapt_pn,
        "arm_b_rff_betaedit": {
            "val_holdout_base_wer": base_hold["norm_wer_pct"],
            "val_holdout_edit_wer": b_hold_s["norm_wer_pct"],
            "val_holdout_bootstrap": paired_cluster_bootstrap_v2(base_hold_u, b_hold_u, metric="wer", n_boot=n_boot, seed=b_seed),
            "val_spk_retest_base_wer": base_ret["norm_wer_pct"],
            "val_spk_retest_edit_wer": b_ret_s["norm_wer_pct"],
            "val_spk_retest_bootstrap": paired_cluster_bootstrap_v2(base_ret_u, b_ret_u, metric="wer", n_boot=n_boot, seed=b_seed),
        },
        "arm_a_hotword_trie": {
            "val_holdout_base_wer": a_hold_base["norm_wer_pct"],
            "val_holdout_trie_wer": a_hold_trie["norm_wer_pct"],
            "val_holdout_bootstrap": paired_cluster_bootstrap_v2(a_hold_base_u, a_hold_trie_u, metric="wer", n_boot=n_boot, seed=b_seed),
            "val_spk_retest_base_wer": a_ret_base["norm_wer_pct"],
            "val_spk_retest_trie_wer": a_ret_trie["norm_wer_pct"],
            "val_spk_retest_bootstrap": paired_cluster_bootstrap_v2(a_ret_base_u, a_ret_trie_u, metric="wer", n_boot=n_boot, seed=b_seed),
        },
    }
    print(
        f"  [H2H val_holdout] Arm B RFF: {base_hold['norm_wer_pct']:.2f}%->{b_hold_s['norm_wer_pct']:.2f}% "
        f"({h2h['arm_b_rff_betaedit']['val_holdout_bootstrap']['diff_b_minus_a']:+.2f}pp, p={h2h['arm_b_rff_betaedit']['val_holdout_bootstrap']['p_value_two_sided']:.4g}) | "
        f"Arm A Trie: {a_hold_base['norm_wer_pct']:.2f}%->{a_hold_trie['norm_wer_pct']:.2f}% "
        f"({h2h['arm_a_hotword_trie']['val_holdout_bootstrap']['diff_b_minus_a']:+.2f}pp, p={h2h['arm_a_hotword_trie']['val_holdout_bootstrap']['p_value_two_sided']:.4g})",
        flush=True,
    )
    print(
        f"  [H2H val_retest ] Arm B RFF: {base_ret['norm_wer_pct']:.2f}%->{b_ret_s['norm_wer_pct']:.2f}% "
        f"({h2h['arm_b_rff_betaedit']['val_spk_retest_bootstrap']['diff_b_minus_a']:+.2f}pp, p={h2h['arm_b_rff_betaedit']['val_spk_retest_bootstrap']['p_value_two_sided']:.4g}) | "
        f"Arm A Trie: {a_ret_base['norm_wer_pct']:.2f}%->{a_ret_trie['norm_wer_pct']:.2f}% "
        f"({h2h['arm_a_hotword_trie']['val_spk_retest_bootstrap']['diff_b_minus_a']:+.2f}pp, p={h2h['arm_a_hotword_trie']['val_spk_retest_bootstrap']['p_value_two_sided']:.4g})",
        flush=True,
    )

    # =========================================================================
    # STEP 5: SINGLE LOCKED BLIND GENERAL-SPEECH DRIFT TEST (1,209 BLIND CLIPS)
    # =========================================================================
    print("\n=== Step 5: Locked Blind General-Speech Drift Verification (fleurs_test_clean + cv_test_clean) ===", flush=True)
    blind_out = {}
    pooled_base_u = []
    pooled_edit_u = []

    for sp_spec in b_cfg["blind_drift_splits"]:
        sp_name = sp_spec["name"]
        wavs_b, refs_b, tot_sec = load_split_waveforms(root / sp_spec["jsonl"], data_dir, speaker_seed=None)
        encs_b = [encode_wav_chunked(model, w, device) for w in wavs_b]
        s_base, u_base, d_base = evaluate_encoded_set(model, encs_b, refs_b, sp, None)
        s_edit, u_edit, d_edit = evaluate_encoded_set(model, encs_b, refs_b, sp, locked_editor)
        bt = paired_cluster_bootstrap_v2(u_base, u_edit, metric="wer", n_boot=n_boot, seed=b_seed)
        bt_tc = paired_cluster_bootstrap_v2(u_base, u_edit, metric="tc_wer", n_boot=n_boot, seed=b_seed)
        n_changed = sum(1 for a, b in zip(u_base, u_edit) if a["hyp_tc"] != b["hyp_tc"])

        blind_out[sp_name] = {
            "n_clips": len(wavs_b),
            "audio_sec": round(tot_sec, 2),
            "baseline": s_base,
            "rff_betaedit": s_edit,
            "rff_diag": d_edit,
            "clips_changed": n_changed,
            "bootstrap_norm_wer": bt,
            "bootstrap_tc_wer": bt_tc,
        }
        pooled_base_u.extend(u_base)
        pooled_edit_u.extend(u_edit)
        (utts_dir / f"arm_b_{sp_name}_utts.json").write_text(
            json.dumps({"baseline": u_base, "rff_betaedit": u_edit}, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        print(
            f"  [BLIND {sp_name}] base={s_base['norm_wer_pct']:.2f}% -> edit={s_edit['norm_wer_pct']:.2f}% "
            f"(drift={bt['diff_b_minus_a']:+.4f}pp, p={bt['p_value_two_sided']:.4g}) | "
            f"changed={n_changed}/{len(wavs_b)} | gated={d_edit['frac_frames_gated_on']*100:.3f}% | "
            f"meanLogitDrift={d_edit['mean_abs_ctc_logit_drift']:.6f}",
            flush=True,
        )

    bt_pooled = paired_cluster_bootstrap_v2(pooled_base_u, pooled_edit_u, metric="wer", n_boot=n_boot, seed=b_seed)
    peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if device.type == "cuda" else 0.0

    h2b = b_cfg["hypothesis_H5W_2b"]
    solve_ok = float(locked_editor.solve_ms) < float(h2b["max_cholesky_solve_ms"])
    drift_ok = (
        blind_out["fleurs_test_clean"]["bootstrap_norm_wer"]["diff_b_minus_a"] <= float(h2b["max_blind_general_drift_pp"])
        and blind_out["cv_test_clean"]["bootstrap_norm_wer"]["diff_b_minus_a"] <= float(h2b["max_blind_general_drift_pp"])
        and bt_pooled["diff_b_minus_a"] <= float(h2b["max_blind_general_drift_pp"])
    )
    recovered_target = (
        h2h["arm_b_rff_betaedit"]["val_holdout_bootstrap"]["diff_b_minus_a"] < -0.10
        or h2h["arm_b_rff_betaedit"]["val_spk_retest_bootstrap"]["diff_b_minus_a"] < -0.10
    )

    summary = {
        "prereg_sha256": prereg_sha,
        "peak_vram_reserved_mib": peak_vram,
        "c_gen_meta": cgen_meta,
        "adapt_split_meta": {
            "val_adapt_pool_clips": len(adapt_pool_idx),
            "val_adapt_pool_error_clips": n_val_err,
            "total_adapt_error_clips": len(adapt_wavs),
            "edit_frames_extracted": int(Phi_edit.size(0)),
            "val_adapt_holdout_clips": len(adapt_holdout_idx),
            "val_clean_untouched_clips": len(untouched_idx),
            "val_spk_retest_clips": len(error_pool_idx),
            "rayleigh_gen_mean": round(float(r_cal.mean().item()), 4),
            "rayleigh_edit_mean": round(float(r_edit_self.mean().item()), 4),
        },
        "val_baselines": {
            "holdout": base_hold,
            "spk_retest": base_ret,
            "self_err": base_self,
            "untouched": base_unt,
        },
        "val_grid": val_grid,
        "locked_val_config": locked,
        "locked_cholesky_solve_ms": round(locked_editor.solve_ms, 2),
        "head_to_head_vs_arm_a": h2h,
        "blind_general_drift": blind_out,
        "blind_pooled_1209_bootstrap_norm_wer": bt_pooled,
        "verdict_H5W_2b": {
            "cholesky_under_100ms": bool(solve_ok),
            "blind_drift_under_0_05pp": bool(drift_ok),
            "recovered_targeted_errors": bool(recovered_target),
            "cholesky_solve_ms": round(locked_editor.solve_ms, 2),
            "blind_fleurs_drift_pp": blind_out["fleurs_test_clean"]["bootstrap_norm_wer"]["diff_b_minus_a"],
            "blind_cv_drift_pp": blind_out["cv_test_clean"]["bootstrap_norm_wer"]["diff_b_minus_a"],
            "blind_pooled_drift_pp": bt_pooled["diff_b_minus_a"],
            "val_holdout_delta_pp": h2h["arm_b_rff_betaedit"]["val_holdout_bootstrap"]["diff_b_minus_a"],
            "val_spk_retest_delta_pp": h2h["arm_b_rff_betaedit"]["val_spk_retest_bootstrap"]["diff_b_minus_a"],
            "verdict": "CONDITIONAL" if (solve_ok and drift_ok and recovered_target) else "DROP",
        },
    }
    out_path = out_dir / "track5w2_arm_b_rff.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\nSaved Track 5W.2 Arm B summary -> {out_path}", flush=True)
    print("H5W.2b:", json.dumps(summary["verdict_H5W_2b"], indent=2), flush=True)


if __name__ == "__main__":
    main()
