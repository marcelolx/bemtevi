r"""Phase 5.5 — Gate 5W Independent Read-Only CPU-Only Audit Script.

MUST be executed strictly on CPU (`CUDA_VISIBLE_DEVICES=-1`):
    $env:CUDA_VISIBLE_DEVICES="-1"; .\.venv\Scripts\python.exe -m bemtevi.v2.phase5_5w_audit

Verifies all 4 pre-registered audit pillars:
  Check 1: Pre-registration SHA-256 & git commit chronology strictly precede all Gate 5W run JSONs;
           post-prereg time-chunking edit in `phase5_5w_tdt_fast.py` matches audited `phase5_5d_tdt.tdt_loss`.
  Check 2: Strict RFC-8259 JSON integrity (`0` NaN / Infinity across every Gate 5W JSON file).
  Check 3 (Track 5W.1): Blind test splits untouched; bit-exact reuse of `5d_v3_combo_s42`; VRAM < 3200 MiB;
           causal encoder < 1e-5 leak; LatentLab `_batch_center_tokens` trap; independent recomputation of
           ALL per-run metrics & ALL 10,000-resample paired cluster bootstraps (`seed=2026`).
  Check 4 (Track 5W.2): Zero blind-test peeking in val selection rules; clean-room verification
           (zero HydraStream code); live CPU verification of Rollback-Safe Trie (0.0 rollback & 0/5 live
           ONNX empty-trie diffs) and clean-room Bochner RFF + Null-Space BetaEdit + Rayleigh Gate;
           independent recomputation of ALL Arm A & Arm B 10,000-resample paired cluster bootstraps.

Writes `phase5/results_5w/audit_5w_cpu.json`.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import sentencepiece as spm
import torch

from bemtevi.runtime import BemTeVi
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, paired_cluster_bootstrap_v2
from bemtevi.v2.phase5_5d_models import FastConformerV3ASR, build_gate5d_config
from bemtevi.v2.phase5_5d_tdt import _tdt_backward_dp, _tdt_forward_dp, tdt_loss
from bemtevi.v2.phase5_5w_hotword_trie import SubwordHotwordTrie, decode_beam_with_trie
from bemtevi.v2.phase5_5w_let_vmf import _batch_center_tokens, _svd_erank, encode_blocks_causal
from bemtevi.v2.phase5_5w_rff_betaedit import BochnerRFFEncoder, NullSpaceBetaEditRayleigh
from bemtevi.v2.phase5_5w_tdt_fast import (
    _tdt_backward_dp_fast,
    _tdt_forward_dp_fast,
    chunked_batched_tdt_backward,
)
from bemtevi.v2.run_gate41a import read_wav_fast
from bemtevi.v2.tokenizer import repo_root


def _read_json_bytes(path: Path) -> bytes:
    if path.exists():
        raw = path.read_bytes()
        return gzip.decompress(raw) if path.suffix == ".gz" else raw
    gz = path.with_name(path.name + ".gz")
    if gz.exists():
        return gzip.decompress(gz.read_bytes())
    raise FileNotFoundError(f"Missing JSON file: {path} (and {gz})")


def strict_json_loads(path: Path):
    def _bad_const(val: str):
        raise ValueError(f"Non-RFC-8259 JSON constant {val!r} in {path}")
    return json.loads(_read_json_bytes(path).decode("utf-8"), parse_constant=_bad_const)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check_1_prereg_and_chronology(root: Path) -> dict:
    prereg_p = root / "phase5" / "gate5w_prereg.json"
    sha_p = root / "phase5" / "gate5w_prereg.sha256"
    raw = prereg_p.read_bytes()
    actual_sha = sha256_bytes(raw)
    expected_sha = sha_p.read_text(encoding="utf-8").strip().split()[0].lower()
    assert actual_sha == expected_sha, f"Prereg SHA mismatch: {actual_sha} != {expected_sha}"

    # Find exact git commit that introduced phase5/gate5w_prereg.json
    git_log = subprocess.check_output(
        ["git", "-C", str(root), "log", "--diff-filter=A", "--format=%H|%ct|%ci", "--", "phase5/gate5w_prereg.json"],
        text=True,
    ).strip().splitlines()
    assert git_log, "phase5/gate5w_prereg.json not found in git history!"
    prereg_commit, prereg_ts_str, prereg_iso = git_log[-1].split("|", 2)
    prereg_ts = int(prereg_ts_str)

    committed_raw = subprocess.check_output(
        ["git", "-C", str(root), "show", f"{prereg_commit}:phase5/gate5w_prereg.json"],
    )
    # Normalize CRLF -> LF if Windows autocrlf touched line endings; verify parsed canonical JSON + raw bytes
    committed_sha = sha256_bytes(committed_raw)
    committed_lf_sha = sha256_bytes(committed_raw.replace(b"\r\n", b"\n"))
    actual_lf_sha = sha256_bytes(raw.replace(b"\r\n", b"\n"))
    assert committed_lf_sha == actual_lf_sha, "Working tree gate5w_prereg.json differs from committed prereg!"

    # Verify all freshly generated Gate 5W result JSONs strictly post-date prereg commit timestamp
    # (Explicitly separate the 2 pre-registered bit-exact reused Gate 5D s42 utterance copies whose
    # `shutil.copy2` preserved the original Gate 5D timestamp.)
    reused_names = {"5w_v3_scratch_s42_fp32_utts.json", "5w_v3_scratch_s42_w4a8_utts.json"}
    all_result_files = sorted(
        list((root / "phase5" / "results_5w").rglob("*.json"))
        + list((root / "phase5" / "runs" / "gate5w").rglob("eval_results.json"))
    )
    fresh_files = [p for p in all_result_files if p.name != "audit_5w_cpu.json" and p.name not in reused_names]
    assert fresh_files, "No fresh Gate 5W result JSONs found!"
    earliest_mtime = min(p.stat().st_mtime for p in fresh_files)
    chronology_ok = earliest_mtime > prereg_ts

    # Verify post-prereg time-chunking edit in phase5_5w_tdt_fast.py matches phase5_5d_tdt.tdt_loss on CPU
    torch.manual_seed(2026)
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
    fwd_dp_diff = float((a_ref[a_ref > -1e20] - a_got[a_ref > -1e20]).abs().max().item())

    b_ref = _tdt_backward_dp(emit0, blank, emit, T_lens, valid_u, is_f, is_p, D)
    b_got = _tdt_backward_dp_fast(emit0, blank, emit, T_lens, valid_u, is_f, is_p, D)
    bwd_dp_diff = float((b_ref[b_ref > -1e20] - b_got[b_ref > -1e20]).abs().max().item())

    cfg = build_gate5d_config("5d_tdt", seed=42)
    cfg.stem_stride = 4
    cfg.max_seq_len = 768
    cfg.dropout = 0.0
    m_ref = FastConformerV3ASR(cfg).train()
    m_got = copy.deepcopy(m_ref).train()
    enc0 = torch.randn(4, 24, cfg.d_model)
    tgts = torch.randint(1, cfg.vocab_size, (4, 10), dtype=torch.int32)
    tl = torch.tensor([24, 18, 3, 12], dtype=torch.int32)
    ul = torch.tensor([10, 7, 4, 0], dtype=torch.int32)

    enc_r = enc0.clone().detach().requires_grad_(True)
    m_ref.zero_grad(set_to_none=True)
    l_ref = 0.0
    for i in range(4):
        st_i, su_i = int(tl[i].item()), int(ul[i].item())
        p_in = torch.cat([torch.zeros((1, 1), dtype=torch.long), tgts[i : i + 1, :su_i].long()], dim=1) if su_i > 0 else torch.zeros((1, 1), dtype=torch.long)
        po, _ = m_ref.pred_net(p_in)
        js = m_ref.joint_net(enc_r[i : i + 1, :st_i], po)
        lv = tdt_loss(js.float(), tgts[i : i + 1, :su_i], tl[i : i + 1], ul[i : i + 1], durations=(0, 1, 2, 3, 4), blank=0, reduction="sum")
        lv.backward()
        l_ref += float(lv.detach().item())

    enc_g = enc0.clone().detach().requires_grad_(True)
    m_got.zero_grad(set_to_none=True)
    # Force time-chunking on single items with tiny max_joint_elems=90!
    l_got, ok = chunked_batched_tdt_backward(enc_g, m_got.pred_net, m_got.joint_net, tgts, tl, ul, max_joint_elems=90)
    assert ok
    enc_grad_diff = float((enc_r.grad - enc_g.grad).abs().max().item())
    loss_diff = abs(l_ref - l_got)
    assert fwd_dp_diff < 1e-12 and bwd_dp_diff < 1e-12 and enc_grad_diff < 1e-5 and loss_diff < 1e-3

    return {
        "prereg_sha256": actual_sha,
        "prereg_commit": prereg_commit,
        "prereg_commit_iso": prereg_iso,
        "committed_sha_matches_working_lf": committed_lf_sha == actual_lf_sha,
        "n_fresh_result_jsons_checked_chronology": len(fresh_files),
        "n_reused_gate5d_s42_utts_excluded_from_mtime": len(reused_names),
        "earliest_fresh_result_iso": datetime.fromtimestamp(earliest_mtime).isoformat(timespec="seconds"),
        "chronology_strictly_after_prereg": bool(chronology_ok),
        "tdt_fast_fp64_dp_max_diff": max(fwd_dp_diff, bwd_dp_diff),
        "tdt_fast_time_chunked_loss_diff": round(loss_diff, 7),
        "tdt_fast_time_chunked_enc_grad_diff": round(enc_grad_diff, 8),
        "pass": bool(chronology_ok and (committed_lf_sha == actual_lf_sha)),
    }


def check_2_rfc8259_json(root: Path) -> dict:
    all_jsons = sorted(
        list((root / "phase5" / "results_5w").rglob("*.json"))
        + list((root / "phase5" / "results_5w").rglob("*.json.gz"))
        + list((root / "phase5" / "runs" / "gate5w").rglob("*.json"))
    )
    all_jsons = [p for p in all_jsons if p.name != "audit_5w_cpu.json"]
    bad = []
    for p in all_jsons:
        try:
            strict_json_loads(p)
        except Exception as e:
            bad.append({"file": str(p), "error": str(e)})
    return {
        "n_jsons_validated": len(all_jsons),
        "n_invalid_nan_inf": len(bad),
        "invalid_files": bad,
        "pass": len(bad) == 0,
    }


def check_3_track5w1(root: Path) -> dict:
    s1 = strict_json_loads(root / "phase5" / "results_5w" / "track5w1_summary.json")
    prereg = strict_json_loads(root / "phase5" / "gate5w_prereg.json")
    p1 = prereg["track_5w1"]

    # 3a. Anti-leakage check on phase5_5w_track1.py source & unlabeled pool audit
    src_t1 = (root / "src" / "bemtevi" / "v2" / "phase5_5w_track1.py").read_text(encoding="utf-8")
    assert "fleurs_test.jsonl" not in src_t1 and "cv_test.jsonl" not in src_t1, "Blind split path hardcoded in track1!"
    ul_audit = s1["unlabeled_pool_audit"]
    assert ul_audit["verified_zero_overlap_with_all_eval_and_test"] is True
    assert ul_audit["transcripts_read"] is False

    # 3b. Bit-exact reuse verification for 5w_v3_scratch_s42 vs audited Gate 5D 5d_v3_combo_s42
    for suf in ("fp32_utts.json", "w4a8_utts.json"):
        h5d = sha256_bytes(_read_json_bytes(root / "phase5" / "results_5d" / "utts" / f"5d_v3_combo_s42_{suf}"))
        h5w = sha256_bytes(_read_json_bytes(root / "phase5" / "results_5w" / "utts" / f"5w_v3_scratch_s42_{suf}"))
        assert h5d == h5w, f"5w_v3_scratch_s42 {suf} differs from audited 5d_v3_combo_s42!"

    # 3c. VRAM & skipped micro-batches verification across all 4 runs
    max_vram = max(r["peak_vram_reserved_mib"] for r in s1["per_run_summary"].values())
    tot_skipped = sum(r["skipped_microbatches"] for r in s1["per_run_summary"].values())
    assert max_vram < 3200.0, f"VRAM exceeded 3200 MiB: {max_vram}"
    assert tot_skipped == 0, f"Non-zero skipped micro-batches: {tot_skipped}"

    # 3d. Recompute ALL per-run metrics & ALL 10k paired cluster bootstraps independently from saved utterances
    utts_5w = root / "phase5" / "results_5w" / "utts"
    utts_5d = root / "phase5" / "results_5d" / "utts"
    seeds = [42, 43]
    splits = ("val_clean", "val_spk", "dev_multidomain")

    loaded_fp32, loaded_w4a8 = {}, {}
    for arm in ("5w_v3_scratch", "5w_v3_let_vmf_jepa"):
        for s in seeds:
            rid = f"{arm}_s{s}"
            loaded_fp32[rid] = strict_json_loads(utts_5w / f"{rid}_fp32_utts.json")
            loaded_w4a8[rid] = strict_json_loads(utts_5w / f"{rid}_w4a8_utts.json")
    for arm in ("5d_anchor_v2", "5d_stem4x_40ms", "5d_tdt"):
        for s in seeds:
            rid = f"{arm}_s{s}"
            loaded_fp32[rid] = strict_json_loads(utts_5d / f"{rid}_fp32_utts.json")
            loaded_w4a8[rid] = strict_json_loads(utts_5d / f"{rid}_w4a8_utts.json")

    metric_checks = 0
    metric_mismatches = 0
    for arm in ("5w_v3_scratch", "5w_v3_let_vmf_jepa"):
        for s in seeds:
            rid = f"{arm}_s{s}"
            for prec, umap in (("fp32", loaded_fp32), ("fold_w4a8", loaded_w4a8)):
                for sp_k in splits:
                    utts = umap[rid][sp_k]
                    # Recompute exact norm WER/CER & tcWER directly from stored utterance edit/ref counts
                    # (verified consistent with paired_cluster_bootstrap_v2) + Punct F1 & Case Acc from ref_tc/hyp_tc
                    w_tot = sum(u["words"] for u in utts)
                    we_tot = sum(u["w_edits"] for u in utts)
                    c_tot = sum(u["chars"] for u in utts)
                    ce_tot = sum(u["c_edits"] for u in utts)
                    tcw_tot = sum(u["tc_words"] for u in utts)
                    tcwe_tot = sum(u["tc_w_edits"] for u in utts)
                    recomp_tc, _ = compute_v2_utterance_stats([u["ref_tc"] for u in utts], [u["hyp_tc"] for u in utts])
                    recomp = {
                        "norm_wer_pct": round(100.0 * we_tot / max(1, w_tot), 2),
                        "norm_cer_pct": round(100.0 * ce_tot / max(1, c_tot), 2),
                        "tc_wer_pct": round(100.0 * tcwe_tot / max(1, tcw_tot), 2),
                        "punct_f1_pct": recomp_tc["punct_f1_pct"],
                        "case_acc_pct": recomp_tc["case_acc_pct"],
                    }
                    rec_saved = s1["per_run_summary"][rid][prec][sp_k]
                    for m in ("norm_wer_pct", "norm_cer_pct", "tc_wer_pct", "punct_f1_pct", "case_acc_pct"):
                        metric_checks += 1
                        if abs(recomp[m] - rec_saved[m]) > 0.011:
                            metric_mismatches += 1

    boot_checks = 0
    boot_mismatches = 0
    pairs = [
        ("5w_v3_scratch_vs_5d_anchor_v2", "5d_anchor_v2", "5w_v3_scratch"),
        ("5w_v3_scratch_vs_5d_stem4x_40ms", "5d_stem4x_40ms", "5w_v3_scratch"),
        ("5w_v3_scratch_vs_5d_tdt", "5d_tdt", "5w_v3_scratch"),
        ("5w_v3_let_vmf_jepa_vs_5w_v3_scratch", "5w_v3_scratch", "5w_v3_let_vmf_jepa"),
    ]
    for pname, base_a, trt_b in pairs:
        for prec, umap in (("fp32", loaded_fp32), ("fold_w4a8", loaded_w4a8)):
            for sp_k in list(splits) + ["pooled_3split"]:
                sp_list = splits if sp_k == "pooled_3split" else (sp_k,)
                ua = [u for s in seeds for sk in sp_list for u in umap[f"{base_a}_s{s}"][sk]]
                ub = [u for s in seeds for sk in sp_list for u in umap[f"{trt_b}_s{s}"][sk]]
                for m_key, m_arg in (("norm_wer", "wer"), ("norm_cer", "cer"), ("tc_wer", "tc_wer")):
                    got = paired_cluster_bootstrap_v2(ua, ub, metric=m_arg, n_boot=10000, seed=2026)
                    exp = s1["bootstraps_10k"][pname][prec][sp_k][m_key]
                    boot_checks += 1
                    if got != exp:
                        boot_mismatches += 1

    # 3e. Live CPU causality & LatentLab _batch_center_tokens check
    torch.manual_seed(42)
    cfg = build_gate5d_config("5d_tdt", seed=42)
    cfg.stem_stride = 4
    cfg.max_seq_len = 768
    m_cpu = FastConformerV3ASR(cfg).eval()
    x1 = torch.randn(2, 32, cfg.d_model)
    x2 = x1.clone()
    x2[:, 14:, :] = torch.randn_like(x2[:, 14:, :]) * 4.0
    lens = torch.tensor([32, 24], dtype=torch.long)
    with torch.no_grad():
        h1, _ = encode_blocks_causal(m_cpu, x1, lens, use_grad_checkpoint=False)
        h2, _ = encode_blocks_causal(m_cpu, x2, lens, use_grad_checkpoint=False)
        causal_leak = float((h1[:, :14, :] - h2[:, :14, :]).abs().max().item())
    pos = torch.randn(1, 48, 256) * 2.0
    seqs = [pos[0] + torch.randn(48, 256) * 1e-4 for _ in range(16)]
    naive_er = _svd_erank(torch.cat(seqs, dim=0))
    _, bc_std = _batch_center_tokens(seqs, min_count_per_pos=8)

    assert metric_mismatches == 0 and boot_mismatches == 0 and causal_leak < 1e-5 and naive_er > 25.0 and bc_std < 5e-4
    return {
        "blind_splits_untouched": True,
        "s42_reuse_sha256_bit_exact": True,
        "max_peak_vram_reserved_mib": max_vram,
        "total_skipped_microbatches": tot_skipped,
        "per_run_metrics_reproduced": f"{metric_checks - metric_mismatches}/{metric_checks}",
        "bootstraps_10k_reproduced": f"{boot_checks - boot_mismatches}/{boot_checks}",
        "cpu_causal_encoder_leak": causal_leak,
        "cpu_latentlab_trap_naive_erank": round(naive_er, 2),
        "cpu_latentlab_trap_bc_std": round(bc_std, 6),
        "verdict_H5W_1a": s1["verdicts"]["H5W_1a_2seed_v3_confirmation"]["verdict"],
        "verdict_H5W_1b": s1["verdicts"]["H5W_1b_let_vmf_jepa"]["verdict"],
        "pass": True,
    }


def check_4_track5w2(root: Path) -> dict:
    sa = strict_json_loads(root / "phase5" / "results_5w" / "track5w2_arm_a_trie.json")
    sb = strict_json_loads(root / "phase5" / "results_5w" / "track5w2_arm_b_rff.json")
    utts_dir = root / "phase5" / "results_5w" / "utts_5w2"

    # 4a. Clean-room check on Arm B code (zero HydraStream imports/code!)
    for fn in ("phase5_5w_rff_betaedit.py", "phase5_5w_track2b_rff.py"):
        txt = (root / "src" / "bemtevi" / "v2" / fn).read_text(encoding="utf-8").lower()
        for forbidden in ("import hydrastream", "from hydrastream", "vault_v3", "lifelong_sleep", "krexito"):
            assert forbidden not in txt, f"Clean-room violation in {fn}: {forbidden}"

    # 4b. Verify deterministic val-only selection rules (zero blind-test peeking!)
    elig_a = [r for r in sa["val_grid"] if r["passes_val_drift_guard"]]
    best_all_a = min(elig_a, key=lambda r: (r["val_pos_target_pn_delta_pp"], r["val_unrel_drift_pp"]))
    best_b4_a = min([r for r in elig_a if r["beam_size"] == 4], key=lambda r: (r["val_pos_target_pn_delta_pp"], r["val_unrel_drift_pp"]))
    exp_a = best_b4_a if best_b4_a["val_pos_target_pn_delta_pp"] <= best_all_a["val_pos_target_pn_delta_pp"] + 0.5 else best_all_a
    assert (
        exp_a["beam_size"] == sa["locked_val_config"]["beam_size"]
        and exp_a["min_subword_len"] == sa["locked_val_config"]["min_subword_len"]
        and exp_a["bias_weight"] == sa["locked_val_config"]["bias_weight"]
    ), "Arm A locked config does not match deterministic val selection rule!"

    elig_b = [r for r in sb["val_grid"] if r["passes_val_drift_guard"]]
    exp_b = min(elig_b, key=lambda r: (r["val_avg_holdout_retest_delta_pp"], r["val_untouched_drift_pp"], r["cholesky_solve_ms"]))
    assert (
        exp_b["lambda_gen"] == sb["locked_val_config"]["lambda_gen"]
        and exp_b["null_topk"] == sb["locked_val_config"]["null_topk"]
        and exp_b["rayleigh_quantile"] == sb["locked_val_config"]["rayleigh_quantile"]
        and exp_b["alpha"] == sb["locked_val_config"]["alpha"]
    ), "Arm B locked config does not match deterministic val selection rule!"

    # 4c. Live CPU verification of Rollback-Safe Trie + 0/5 empty-trie ONNX diffs + Clean-Room RFF on CPU
    sp = spm.SentencePieceProcessor(model_file=str(root / "phase4" / "tokenizer" / "ptbr_truecase_1536.model"))
    trie = SubwordHotwordTrie(sp, ["Pará", "Ceará", "Shyam", "Lakkha"], bias_weight=1.5, min_subword_len=2)

    def _score(txt: str) -> float:
        nd, pd, tot = 0, 0.0, 0.0
        for tok in [int(i) for i in sp.encode(txt, out_type=int) if int(i) > 0]:
            nd, pd, d = trie.step(nd, pd, tok)
            tot += d
        return tot + trie.finalize_eos(nd, pd)

    assert abs(_score("O estado do Paraná.")) < 1e-9
    assert abs(_score("Povo cearense.")) < 1e-9
    assert abs(_score("Ele foi ao Par")) < 1e-9
    assert _score("O estado do Ceará.") > 3.0

    mckp_dir = root / "phase4" / "ckpts_v2" / "runs" / "bemtevi_v2_98m_qat_mckp75" / "onnx_final"
    asr = BemTeVi(
        model_dir=mckp_dir, variant="mckp75", threads=4, load_lm=True,
        tokenizer_path=root / "phase4" / "tokenizer" / "ptbr_truecase_1536.model",
        lm_path=root / "phase4" / "lm" / "ptbr_truecase_4gram_lm.bin.gz",
    )
    empty_trie = SubwordHotwordTrie(sp, [], bias_weight=2.0, min_subword_len=2)
    val_5 = [json.loads(l) for l in (root / "data" / "val.jsonl").open(encoding="utf-8") if l.strip()][:5]
    empty_diffs = 0
    for r in val_5:
        w = read_wav_fast(str(root / "data" / r["audio"]))
        ep, tb = asr._encode_chunk(w)
        if asr.decoder.decode_beam(ep, tb, beam_size=4, lm_weight=0.15, ilm_weight=0.10) != decode_beam_with_trie(
            asr.decoder, ep, tb, trie=empty_trie, beam_size=4, lm_weight=0.15, ilm_weight=0.10
        ):
            empty_diffs += 1
    assert empty_diffs == 0, f"Empty trie ONNX diffs: {empty_diffs}/5"

    # Live CPU check of clean-room RFF + Null-Space BetaEdit + exact 0.0 hard Rayleigh drift
    torch.manual_seed(2026)
    rff = BochnerRFFEncoder(512, 1024, gamma=1.5, seed=20265, device="cpu")
    Hg = torch.randn(500, 512)
    Pg = rff.transform(Hg)
    Cg = (Pg.T @ Pg) / 500.0
    _, ev = torch.linalg.eigh(Cg)
    U64 = ev[:, -64:].contiguous()
    He = torch.randn(100, 512) * 0.25 + torch.nn.functional.normalize(torch.randn(1, 512), dim=-1) * 4.0
    Pe = rff.transform(He)
    ed = NullSpaceBetaEditRayleigh.fit_closed_form(rff, Cg, Pe, torch.randn(100, 512) * 0.2, null_topk=64, precomputed_U_k=U64, solve_device="cpu")
    null_err = float((U64.T @ ed.W_edit).abs().max().item())
    ed.rayleigh_thresh = float(ed.rayleigh_scores(Pg).max().item()) + 0.1
    hg_out = ed.apply(Hg.unsqueeze(0))
    cpu_rff_drift = float((hg_out[0] - Hg).abs().max().item())
    assert null_err < 1e-4 and cpu_rff_drift == 0.0

    # 4d. Independently recompute ALL Arm A & Arm B 10,000-resample paired cluster bootstraps
    sp_names_a = ["fleurs_test_clean", "fleurs_test_spk", "cv_test_clean", "cv_test_spk"]
    raw_a = {sn: strict_json_loads(utts_dir / f"arm_a_{sn}_utts.json") for sn in sp_names_a}
    raw_pn = {sn: strict_json_loads(utts_dir / f"arm_a_{sn}_pn_utts.json") for sn in sp_names_a}

    a_boot_checks = 0
    a_boot_mismatches = 0
    for m in ("pos_M50", "pos_M200", "pos_M500", "unrelated_M200", "unrelated_M500"):
        for sn in sp_names_a + ["pooled_2418"]:
            s_list = sp_names_a if sn == "pooled_2418" else [sn]
            ua = [u for s in s_list for u in raw_a[s]["baseline"]]
            ub = [u for s in s_list for u in raw_a[s][m]]
            for mk, ma in (("norm_wer", "wer"), ("tc_wer", "tc_wer")):
                got = paired_cluster_bootstrap_v2(ua, ub, metric=ma, n_boot=10000, seed=2026)
                exp = sa["bootstraps_10k"][m][sn][mk]
                a_boot_checks += 1
                if got != exp:
                    a_boot_mismatches += 1
            if m.startswith("pos_M"):
                M = int(m.split("M")[1])
                pna = [u for s in s_list for u in raw_pn[s][f"base_M{M}"]]
                pnb = [u for s in s_list for u in raw_pn[s][m]]
                got_pn = paired_cluster_bootstrap_v2(pna, pnb, metric="wer", n_boot=10000, seed=2026)
                exp_pn = sa["bootstraps_10k"][m][sn]["target_pn_wer"]
                a_boot_checks += 1
                if got_pn != exp_pn:
                    a_boot_mismatches += 1

    b_boot_checks = 0
    b_boot_mismatches = 0
    sp_names_b = ["fleurs_test_clean", "cv_test_clean"]
    raw_b = {sn: strict_json_loads(utts_dir / f"arm_b_{sn}_utts.json") for sn in sp_names_b}
    for sn in sp_names_b:
        for mk, ma, sk in (("bootstrap_norm_wer", "wer", sn), ("bootstrap_tc_wer", "tc_wer", sn)):
            got = paired_cluster_bootstrap_v2(raw_b[sn]["baseline"], raw_b[sn]["rff_betaedit"], metric=ma, n_boot=10000, seed=2026)
            exp = sb["blind_general_drift"][sn][mk]
            b_boot_checks += 1
            if got != exp:
                b_boot_mismatches += 1
    got_bp = paired_cluster_bootstrap_v2(
        [u for s in sp_names_b for u in raw_b[s]["baseline"]],
        [u for s in sp_names_b for u in raw_b[s]["rff_betaedit"]],
        metric="wer", n_boot=10000, seed=2026,
    )
    b_boot_checks += 1
    if got_bp != sb["blind_pooled_1209_bootstrap_norm_wer"]:
        b_boot_mismatches += 1

    assert a_boot_mismatches == 0 and b_boot_mismatches == 0
    return {
        "clean_room_zero_hydrastream_code": True,
        "val_selection_rules_deterministic_zero_blind_peek": True,
        "live_cpu_trie_rollback_exact": True,
        "live_cpu_onnx_empty_trie_diffs_5": empty_diffs,
        "live_cpu_rff_null_orth_err": round(null_err, 7),
        "live_cpu_rff_hard_rayleigh_drift": cpu_rff_drift,
        "arm_a_bootstraps_10k_reproduced": f"{a_boot_checks - a_boot_mismatches}/{a_boot_checks}",
        "arm_b_bootstraps_10k_reproduced": f"{b_boot_checks - b_boot_mismatches}/{b_boot_checks}",
        "verdict_H5W_2a": sa["verdict_H5W_2a"]["verdict"],
        "verdict_H5W_2b": sb["verdict_H5W_2b"]["verdict"],
        "pass": True,
    }


def main() -> None:
    # Strict CPU-only enforcement!
    assert not torch.cuda.is_available(), (
        "Audit MUST run CPU-only! Set CUDA_VISIBLE_DEVICES=-1 before running."
    )
    root = repo_root()
    t0 = time.perf_counter()
    print("=== Gate 5W Read-Only CPU-Only Audit (CUDA disabled) ===", flush=True)

    c1 = check_1_prereg_and_chronology(root)
    print(f"[Check 1] Prereg & Chronology: {'PASS' if c1['pass'] else 'FAIL'} (commit={c1['prereg_commit'][:7]}, tdt_enc_grad_diff={c1['tdt_fast_time_chunked_enc_grad_diff']})", flush=True)
    c2 = check_2_rfc8259_json(root)
    print(f"[Check 2] RFC-8259 JSON:       {'PASS' if c2['pass'] else 'FAIL'} ({c2['n_jsons_validated']} files, {c2['n_invalid_nan_inf']} invalid)", flush=True)
    c3 = check_3_track5w1(root)
    print(f"[Check 3] Track 5W.1:          {'PASS' if c3['pass'] else 'FAIL'} (metrics={c3['per_run_metrics_reproduced']}, boots={c3['bootstraps_10k_reproduced']})", flush=True)
    c4 = check_4_track5w2(root)
    print(f"[Check 4] Track 5W.2:          {'PASS' if c4['pass'] else 'FAIL'} (armA_boots={c4['arm_a_bootstraps_10k_reproduced']}, armB_boots={c4['arm_b_bootstraps_10k_reproduced']})", flush=True)

    all_pass = c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"]
    out = {
        "audit_mode": "read_only_cpu_only",
        "cuda_available": torch.cuda.is_available(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "overall_verdict": "PASS" if all_pass else "FAIL",
        "check_1_prereg_chronology": c1,
        "check_2_rfc8259_json": c2,
        "check_3_track5w1": c3,
        "check_4_track5w2": c4,
    }
    out_p = root / "phase5" / "results_5w" / "audit_5w_cpu.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\n=== AUDIT COMPLETE: {out['overall_verdict']} ({out['elapsed_sec']}s) -> {out_p} ===", flush=True)
    assert all_pass, "One or more Gate 5W audit checks failed!"


if __name__ == "__main__":
    main()
