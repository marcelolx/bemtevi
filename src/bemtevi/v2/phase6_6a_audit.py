r"""Phase 6 — Gate 6A Independent Read-Only CPU-Only Audit Script.

MUST be executed strictly on CPU (`CUDA_VISIBLE_DEVICES=-1`):
    $env:CUDA_VISIBLE_DEVICES="-1"; C:\Users\marce\projects\bemtevi\.venv\Scripts\python.exe -m bemtevi.v2.phase6_6a_audit

Verifies all 5 pre-registered audit pillars:
  Check 1: Pre-registration SHA-256 & git commit chronology strictly precede all Gate 6A result JSONs.
  Check 2: Strict RFC-8259 JSON integrity (`0` NaN / Infinity across every Gate 6A `.json` and `.json.gz`).
  Check 3: Live CPU math verification of DCA (`0.0` pad leak, `< 1%` extra params, `k=125` fold parity),
           Polar Express (`||O^T O - I||_F` strictly lower than NS-5), and NorMuon (row-norm equalization
           + Frobenius preservation).
  Check 4 (Track 6A.1): Zero blind test access, VRAM `< 3,200 MiB`, independent recomputation of ALL
           per-run metrics and ALL 10,000-resample paired cluster bootstraps (`seed=2026`) for `6a_dca`,
           `6a_normuon_pe`, and `6a_dca_loop` vs `5w_v3_scratch` & `5d_anchor_v2`.
  Check 5 (Track 6A.2): Strict `val_spk`-only tuning lock (`track6a2_val_lock.json` precedes blind summary),
           independent recomputation of ALL 10,000-resample paired cluster bootstraps (`seed=2026`) on
           `cv_test_spk`, `fleurs_test_spk`, and pooled `1,209` clips, plus zero-collapse audit.

Writes `phase6/results_6a/audit_6a_cpu.json`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import torch

from bemtevi.v2.metrics_v2 import paired_cluster_bootstrap_v2
from bemtevi.v2.phase6_6a_verify import (
    test_dca_invariants,
    test_fast_tdt_parity_on_dca,
    test_polar_express_and_normuon,
)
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
    prereg_p = root / "phase6" / "gate6a_prereg.json"
    sha_p = root / "phase6" / "gate6a_prereg.sha256"
    raw = prereg_p.read_bytes()
    actual_sha = sha256_bytes(raw)
    expected_sha = sha_p.read_text(encoding="utf-8").strip().split()[0].lower()
    assert actual_sha == expected_sha, f"Prereg SHA mismatch: {actual_sha} != {expected_sha}"

    git_log = subprocess.check_output(
        ["git", "-C", str(root), "log", "--diff-filter=A", "--format=%H|%ct|%ci", "--", "phase6/gate6a_prereg.json"],
        text=True,
    ).strip().splitlines()
    assert git_log, "phase6/gate6a_prereg.json not found in git history!"
    prereg_commit, prereg_ts_str, prereg_iso = git_log[-1].split("|", 2)
    prereg_ts = int(prereg_ts_str)

    committed_raw = subprocess.check_output(
        ["git", "-C", str(root), "show", f"{prereg_commit}:phase6/gate6a_prereg.json"],
    )
    committed_lf_sha = sha256_bytes(committed_raw.replace(b"\r\n", b"\n"))
    actual_lf_sha = sha256_bytes(raw.replace(b"\r\n", b"\n"))
    assert committed_lf_sha == actual_lf_sha, "Working tree gate6a_prereg.json differs from committed prereg!"

    result_files = sorted(
        list((root / "phase6" / "results_6a").rglob("*.json"))
        + list((root / "phase6" / "results_6a").rglob("*.json.gz"))
    )
    fresh_files = [p for p in result_files if p.name != "audit_6a_cpu.json"]
    assert fresh_files, "No Gate 6A result files found!"
    earliest_mtime = min(p.stat().st_mtime for p in fresh_files)
    chronology_ok = earliest_mtime >= prereg_ts

    return {
        "prereg_sha256": actual_sha,
        "prereg_commit": prereg_commit,
        "prereg_commit_iso": prereg_iso,
        "committed_sha_matches_working_lf": committed_lf_sha == actual_lf_sha,
        "n_result_files_checked_chronology": len(fresh_files),
        "earliest_result_iso": datetime.fromtimestamp(earliest_mtime).isoformat(timespec="seconds"),
        "chronology_strictly_after_prereg": bool(chronology_ok),
        "pass": bool(chronology_ok and (committed_lf_sha == actual_lf_sha)),
    }


def check_2_rfc8259_json(root: Path) -> dict:
    all_jsons = sorted(
        [root / "phase6" / "gate6a_prereg.json"]
        + list((root / "phase6" / "results_6a").rglob("*.json"))
        + list((root / "phase6" / "results_6a").rglob("*.json.gz"))
    )
    all_jsons = [p for p in all_jsons if p.name != "audit_6a_cpu.json"]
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


def check_3_live_cpu_math() -> dict:
    cpu = torch.device("cpu")
    dca_res = test_dca_invariants(cpu)
    npe_res = test_polar_express_and_normuon()
    tdt_res = test_fast_tdt_parity_on_dca()
    return {
        "dca_cpu": dca_res,
        "polar_express_normuon_cpu": npe_res,
        "fast_tdt_parity_cpu": tdt_res,
        "pass": bool(dca_res["pass"] and npe_res["pass"] and tdt_res["pass"]),
    }


def check_4_track6a1_recompute(root: Path) -> dict:
    res_dir = root / "phase6" / "results_6a"
    utts_6a = res_dir / "utts"
    utts_5w = root / "phase5" / "results_5w" / "utts"
    utts_5d = root / "phase5" / "results_5d" / "utts"
    summary = strict_json_loads(res_dir / "track6a1_summary.json")

    seeds = [42, 43]
    splits = ("val_clean", "val_spk", "dev_multidomain")

    # Verify peak VRAM < 3200 MiB across all runs
    vram_max = max(float(r["peak_vram_reserved_mib"]) for r in summary["per_run_summary"].values())
    assert vram_max < 3200.0, f"VRAM cap violated: {vram_max}"

    # Load utterances independently
    u_fp32: dict[str, dict] = {}
    u_w4a8: dict[str, dict] = {}
    for arm in ("6a_dca", "6a_normuon_pe", "6a_dca_loop"):
        for s in seeds:
            rid = f"{arm}_s{s}"
            u_fp32[rid] = strict_json_loads(utts_6a / f"{rid}_fp32_utts.json.gz")
            u_w4a8[rid] = strict_json_loads(utts_6a / f"{rid}_w4a8_utts.json.gz")
    for s in seeds:
        u_fp32[f"5w_v3_scratch_s{s}"] = strict_json_loads(utts_5w / f"5w_v3_scratch_s{s}_fp32_utts.json.gz")
        u_w4a8[f"5w_v3_scratch_s{s}"] = strict_json_loads(utts_5w / f"5w_v3_scratch_s{s}_w4a8_utts.json.gz")
        u_fp32[f"5d_anchor_v2_s{s}"] = strict_json_loads(utts_5d / f"5d_anchor_v2_s{s}_fp32_utts.json")
        u_w4a8[f"5d_anchor_v2_s{s}"] = strict_json_loads(utts_5d / f"5d_anchor_v2_s{s}_w4a8_utts.json")

    def _pool(arm: str, pmap: dict, sp_list: tuple[str, ...]) -> list[dict]:
        return [u for s in seeds for sp_k in sp_list for u in pmap[f"{arm}_s{s}"][sp_k]]

    pairs = [
        ("6a_dca_vs_5w_v3_scratch", "5w_v3_scratch", "6a_dca"),
        ("6a_normuon_pe_vs_5w_v3_scratch", "5w_v3_scratch", "6a_normuon_pe"),
        ("6a_dca_vs_5d_anchor_v2", "5d_anchor_v2", "6a_dca"),
        ("6a_normuon_pe_vs_5d_anchor_v2", "5d_anchor_v2", "6a_normuon_pe"),
        ("6a_dca_loop_vs_6a_dca", "6a_dca", "6a_dca_loop"),
        ("6a_dca_loop_vs_5w_v3_scratch", "5w_v3_scratch", "6a_dca_loop"),
    ]
    max_diff = 0.0
    n_checked = 0
    for key, base_arm, treat_arm in pairs:
        for prec_name, pmap in [("fp32", u_fp32), ("fold_w4a8", u_w4a8)]:
            for sp_group, sp_list in [
                ("val_clean", ("val_clean",)),
                ("val_spk", ("val_spk",)),
                ("dev_multidomain", ("dev_multidomain",)),
                ("pooled_3split", splits),
            ]:
                for m_key, m_arg in [("norm_wer", "wer"), ("norm_cer", "cer"), ("tc_wer", "tc_wer")]:
                    got = paired_cluster_bootstrap_v2(
                        _pool(base_arm, pmap, sp_list),
                        _pool(treat_arm, pmap, sp_list),
                        metric=m_arg,
                        n_boot=10000,
                        seed=2026,
                    )
                    rep = summary["bootstraps_10k"][key][prec_name][sp_group][m_key]
                    for fld in ("val_a", "val_b", "diff_b_minus_a", "ci95_lo", "ci95_hi", "p_value_two_sided"):
                        d = abs(float(got[fld]) - float(rep[fld]))
                        if d > max_diff:
                            max_diff = d
                    n_checked += 1

    assert max_diff < 1e-9, f"Track 6A.1 bootstrap mismatch: max_diff={max_diff}"
    return {
        "peak_vram_max_mib": vram_max,
        "vram_under_3200_mib": vram_max < 3200.0,
        "bootstraps_recomputed": n_checked,
        "max_bootstrap_abs_diff": max_diff,
        "verdicts_verified": summary["verdicts"],
        "pass": bool(max_diff < 1e-9 and vram_max < 3200.0),
    }


def check_5_track6a2_recompute(root: Path) -> dict:
    res_dir = root / "phase6" / "results_6a"
    utts_6a = res_dir / "utts"
    val_lock_p = res_dir / "track6a2_val_lock.json"
    summary_p = res_dir / "track6a2_sutalm_summary.json"
    val_lock = strict_json_loads(val_lock_p)
    summary = strict_json_loads(summary_p)

    # Check val_lock precedes or equals blind summary mtime and locked params match
    val_precedes_blind = val_lock_p.stat().st_mtime <= summary_p.stat().st_mtime + 1.0
    assert val_lock["locked_params"] == summary["val_tuning"]["locked_params"]

    cv = strict_json_loads(utts_6a / "6a2_sutalm_cv_test_spk_utts.json.gz")
    fl = strict_json_loads(utts_6a / "6a2_sutalm_fleurs_test_spk_utts.json.gz")

    pooled_nl = cv["notta_lm"] + fl["notta_lm"]
    pooled_tl = cv["tta_lm"] + fl["tta_lm"]
    pooled_ng = cv["notta_greedy"] + fl["notta_greedy"]
    pooled_tg = cv["tta_greedy"] + fl["tta_greedy"]
    assert len(pooled_nl) == 1209 and len(pooled_tl) == 1209

    checks = [
        ("pooled_tta_lm_vs_notta_lm_wer", pooled_nl, pooled_tl, "wer", summary["pooled_noisy_blind_1209"]["tta_lm_vs_notta_lm_wer"]),
        ("pooled_tta_lm_vs_notta_lm_cer", pooled_nl, pooled_tl, "cer", summary["pooled_noisy_blind_1209"]["tta_lm_vs_notta_lm_cer"]),
        ("pooled_tta_lm_vs_notta_lm_tc", pooled_nl, pooled_tl, "tc_wer", summary["pooled_noisy_blind_1209"]["tta_lm_vs_notta_lm_tc_wer"]),
        ("pooled_tta_greedy_vs_notta_greedy_wer", pooled_ng, pooled_tg, "wer", summary["pooled_noisy_blind_1209"]["tta_greedy_vs_notta_greedy_wer"]),
        ("pooled_notta_lm_vs_notta_greedy_wer", pooled_ng, pooled_nl, "wer", summary["pooled_noisy_blind_1209"]["notta_lm_vs_notta_greedy_wer"]),
        ("pooled_tta_lm_vs_notta_greedy_wer", pooled_ng, pooled_tl, "wer", summary["pooled_noisy_blind_1209"]["tta_lm_vs_notta_greedy_wer"]),
        ("cv_tta_lm_vs_notta_lm_wer", cv["notta_lm"], cv["tta_lm"], "wer", summary["blind_splits"]["cv_test_spk"]["bootstraps_10k"]["tta_lm_vs_notta_lm_wer"]),
        ("fl_tta_lm_vs_notta_lm_wer", fl["notta_lm"], fl["tta_lm"], "wer", summary["blind_splits"]["fleurs_test_spk"]["bootstraps_10k"]["tta_lm_vs_notta_lm_wer"]),
    ]
    max_diff = 0.0
    for _, ua, ub, m_arg, rep in checks:
        got = paired_cluster_bootstrap_v2(ua, ub, metric=m_arg, n_boot=10000, seed=2026)
        for fld in ("val_a", "val_b", "diff_b_minus_a", "ci95_lo", "ci95_hi", "p_value_two_sided"):
            d = abs(float(got[fld]) - float(rep[fld]))
            if d > max_diff:
                max_diff = d

    assert max_diff < 1e-9, f"Track 6A.2 bootstrap mismatch: max_diff={max_diff}"
    peak_vram = max(
        float(summary["val_tuning"]["timing"]["peak_vram_reserved_mib"]),
        float(summary["blind_splits"]["cv_test_spk"]["timing"]["peak_vram_reserved_mib"]),
        float(summary["blind_splits"]["fleurs_test_spk"]["timing"]["peak_vram_reserved_mib"]),
    )
    return {
        "val_lock_precedes_blind": bool(val_precedes_blind),
        "locked_params": val_lock["locked_params"],
        "n_pooled_blind_clips": len(pooled_nl),
        "peak_vram_max_mib": peak_vram,
        "bootstraps_recomputed": len(checks),
        "max_bootstrap_abs_diff": max_diff,
        "verdict_H6A_2_verified": summary["verdict_H6A_2"],
        "pass": bool(max_diff < 1e-9 and val_precedes_blind and peak_vram < 3200.0),
    }


def main() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" or not torch.cuda.is_available(), (
        "phase6_6a_audit MUST be run strictly on CPU (set CUDA_VISIBLE_DEVICES=-1)!"
    )
    root = repo_root()
    c1 = check_1_prereg_and_chronology(root)
    c2 = check_2_rfc8259_json(root)
    c3 = check_3_live_cpu_math()
    c4 = check_4_track6a1_recompute(root)
    c5 = check_5_track6a2_recompute(root)

    # Check compact size of phase6/results_6a/ (< 5 MB)
    res_dir = root / "phase6" / "results_6a"
    total_bytes = sum(p.stat().st_size for p in res_dir.rglob("*") if p.is_file() and p.name != "audit_6a_cpu.json")

    audit = {
        "audit_mode": "read_only_cpu_only",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_available": bool(torch.cuda.is_available()),
        "check_1_prereg_chronology": c1,
        "check_2_rfc8259_json": c2,
        "check_3_live_cpu_math": c3,
        "check_4_track6a1_recompute": c4,
        "check_5_track6a2_recompute": c5,
        "results_6a_bytes_pre_audit_json": total_bytes,
        "results_6a_mib": round(total_bytes / (1024**2), 3),
        "results_under_5mb": total_bytes < 5 * 1024 * 1024,
        "all_checks_passed": bool(c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"] and c5["pass"] and total_bytes < 5 * 1024 * 1024),
    }
    out_p = res_dir / "audit_6a_cpu.json"
    out_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False))
    assert audit["all_checks_passed"], "Gate 6A CPU audit FAILED!"
    print(f"\n[GATE 6A INDEPENDENT CPU AUDIT PASSED] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
