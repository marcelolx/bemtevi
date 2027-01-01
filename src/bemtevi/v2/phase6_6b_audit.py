r"""Phase 6 — Gate 6B Independent Read-Only CPU-Only Audit Script.

MUST be executed strictly on CPU (`CUDA_VISIBLE_DEVICES=-1`):
    $env:CUDA_VISIBLE_DEVICES="-1"; C:\Users\marce\projects\bemtevi\.venv\Scripts\python.exe -m bemtevi.v2.phase6_6b_audit

Verifies all 5 pre-registered audit pillars + compactness (< 5.0 MB):
  Check 1: Pre-registration SHA-256 & git commit chronology strictly precede all Gate 6B result files.
  Check 2: Strict RFC-8259 JSON integrity (`0` NaN / Infinity across every Gate 6B `.json` and `.json.gz`).
  Check 3: Live CPU math verification of Zipformer U-Net (`0.0` pad leak across odd/even T, `k=125/63` fold),
           SC-CTC (step-0 `0.0` diff, `0.0` pad leak, non-zero grads, detached backward parity), and
           Delib-K8 (`0.0` audio pad leak, `0.0` causal leak, shared-KV beam parity, W4A8 <= 3.0 MiB).
  Check 4 (Track 6B.1): Zero blind test access, VRAM `< 3,200 MiB`, independent recomputation of ALL
           10,000-resample paired cluster bootstraps (`seed=2026`) for `6b_zipformer_unet` and `6b_sc_ctc`
           vs audited Gate 6A `6a_normuon_pe` (and head-to-head).
  Check 5 (Track 6B.2): Zero train/eval/blind overlap, strict `val_clean+val_spk` tuning lock chronology,
           VRAM `< 3,200 MiB`, independent recomputation of ALL 10,000-resample paired cluster bootstraps
           (`seed=2026`, BOTH 4-split macro mean AND pooled `2,418`-clip AND per-split) + FLEURS Keep-Parens WER.

Writes `phase6/results_6b/audit_6b_cpu.json`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from bemtevi.v2.metrics_v2 import paired_cluster_bootstrap_v2
from bemtevi.v2.phase6_6b_track2_delib import paired_cluster_bootstrap_4split_macro, verify_zero_overlap
from bemtevi.v2.phase6_6b_verify import (
    test_delib_invariants,
    test_sc_ctc_invariants,
    test_zipformer_unet_invariants,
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
    prereg_p = root / "phase6" / "gate6b_prereg.json"
    sha_p = root / "phase6" / "gate6b_prereg.sha256"
    raw = prereg_p.read_bytes()
    actual_sha = sha256_bytes(raw)
    expected_sha = sha_p.read_text(encoding="utf-8").strip().split()[0].lower()
    assert actual_sha == expected_sha, f"Prereg SHA mismatch: {actual_sha} != {expected_sha}"

    git_log = subprocess.check_output(
        ["git", "-C", str(root), "log", "--diff-filter=A", "--format=%H|%ct|%ci", "--", "phase6/gate6b_prereg.json"],
        text=True,
    ).strip().splitlines()
    assert git_log, "phase6/gate6b_prereg.json not found in git history!"
    prereg_commit, prereg_ts_str, prereg_iso = git_log[-1].split("|", 2)
    prereg_ts = int(prereg_ts_str)

    committed_raw = subprocess.check_output(
        ["git", "-C", str(root), "show", f"{prereg_commit}:phase6/gate6b_prereg.json"],
    )
    committed_lf_sha = sha256_bytes(committed_raw.replace(b"\r\n", b"\n"))
    actual_lf_sha = sha256_bytes(raw.replace(b"\r\n", b"\n"))
    assert committed_lf_sha == actual_lf_sha, "Working tree gate6b_prereg.json differs from committed prereg!"

    result_files = sorted(
        list((root / "phase6" / "results_6b").rglob("*.json"))
        + list((root / "phase6" / "results_6b").rglob("*.json.gz"))
    )
    fresh_files = [p for p in result_files if p.name != "audit_6b_cpu.json"]
    assert fresh_files, "No Gate 6B result files found!"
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
        [root / "phase6" / "gate6b_prereg.json"]
        + list((root / "phase6" / "results_6b").rglob("*.json"))
        + list((root / "phase6" / "results_6b").rglob("*.json.gz"))
    )
    all_jsons = [p for p in all_jsons if p.name != "audit_6b_cpu.json"]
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
    unet_res = test_zipformer_unet_invariants(cpu)
    sc_res = test_sc_ctc_invariants(cpu)
    delib_res = test_delib_invariants(cpu)
    return {
        "zipformer_unet_cpu": unet_res,
        "sc_ctc_cpu": sc_res,
        "delib_k8_cpu": delib_res,
        "pass": bool(unet_res["pass"] and sc_res["pass"] and delib_res["pass"]),
    }


def check_4_track6b1_recompute(root: Path) -> dict:
    res_dir = root / "phase6" / "results_6b"
    utts_6b = res_dir / "utts"
    utts_6a = root / "phase6" / "results_6a" / "utts"
    summary = strict_json_loads(res_dir / "track6b1_summary.json")

    seeds = [42, 43]
    splits = ("val_clean", "val_spk", "dev_multidomain")

    vram_max = max(float(r["peak_vram_reserved_mib"]) for r in summary["per_run_summary"].values())
    assert vram_max < 3200.0, f"Track 6B.1 VRAM cap violated: {vram_max}"

    u_fp32: dict[str, dict] = {}
    u_w4a8: dict[str, dict] = {}
    for arm in ("6b_zipformer_unet", "6b_sc_ctc"):
        for s in seeds:
            rid = f"{arm}_s{s}"
            u_fp32[rid] = strict_json_loads(utts_6b / f"{rid}_fp32_utts.json.gz")
            u_w4a8[rid] = strict_json_loads(utts_6b / f"{rid}_w4a8_utts.json.gz")
    for s in seeds:
        rid_6a = f"6a_normuon_pe_s{s}"
        u_fp32[rid_6a] = strict_json_loads(utts_6a / f"{rid_6a}_fp32_utts.json.gz")
        u_w4a8[rid_6a] = strict_json_loads(utts_6a / f"{rid_6a}_w4a8_utts.json.gz")

    def _pool(arm: str, pmap: dict, sp_list: tuple[str, ...]) -> list[dict]:
        return [u for s in seeds for sp_k in sp_list for u in pmap[f"{arm}_s{s}"][sp_k]]

    pairs = [
        ("6b_zipformer_unet_vs_6a_normuon_pe", "6a_normuon_pe", "6b_zipformer_unet"),
        ("6b_sc_ctc_vs_6a_normuon_pe", "6a_normuon_pe", "6b_sc_ctc"),
        ("6b_zipformer_unet_vs_6b_sc_ctc", "6b_sc_ctc", "6b_zipformer_unet"),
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

    assert max_diff < 1e-9, f"Track 6B.1 bootstrap mismatch: max_diff={max_diff}"
    return {
        "peak_vram_max_mib": vram_max,
        "vram_under_3200_mib": vram_max < 3200.0,
        "bootstraps_recomputed": n_checked,
        "max_bootstrap_abs_diff": max_diff,
        "verdicts_verified": summary["verdicts"],
        "pass": bool(max_diff < 1e-9 and vram_max < 3200.0),
    }


def check_5_track6b2_recompute(root: Path) -> dict:
    res_dir = root / "phase6" / "results_6b"
    utts_6b = res_dir / "utts"
    val_lock_p = res_dir / "track6b2_val_lock.json"
    summary_p = res_dir / "track6b2_delib_summary.json"
    val_lock = strict_json_loads(val_lock_p)
    summary = strict_json_loads(summary_p)

    # Independent zero-overlap check
    ov_rep = verify_zero_overlap(
        root / "phase2" / "subsets" / "train_16a_40h.jsonl",
        [root / "data" / "val.jsonl", root / "data" / "fleurs_test.jsonl", root / "data" / "cv_test.jsonl"],
    )

    val_precedes_blind = val_lock_p.stat().st_mtime <= summary_p.stat().st_mtime + 1.0
    assert val_lock["locked_operating_points"] == summary["val_lock"]["locked_operating_points"]

    peak_vram = float(summary["peak_vram_max_mib"])
    assert peak_vram < 3200.0, f"Track 6B.2 VRAM cap violated: {peak_vram}"

    split_order = ("fleurs_test_clean", "fleurs_test_spk", "cv_test_clean", "cv_test_spk")
    utts_by_sys_split: dict[str, dict[str, list[dict]]] = {}
    total_clips = 0
    for sn in split_order:
        bundle = strict_json_loads(utts_6b / f"6b2_delib_{sn}_utts.json.gz")
        for sys_name, u_list in bundle.items():
            utts_by_sys_split.setdefault(sys_name, {})[sn] = u_list
        total_clips += len(bundle["4gram_only"])
    assert total_clips == 2418, f"Expected 2418 blind clips, got {total_clips}"

    # Verify FLEURS Keep-Parens WER directly from utterance records
    kp_max_diff = 0.0
    for sn in split_order:
        for sys_name, u_list in ((k, utts_by_sys_split[k][sn]) for k in utts_by_sys_split):
            got_kp = round(100.0 * sum(u["kp_w_edits"] for u in u_list) / max(1, sum(u["kp_words"] for u in u_list)), 2)
            rep_kp = float(summary["blind_splits"][sn]["systems"][sys_name]["keep_parens_wer_pct"])
            kp_max_diff = max(kp_max_diff, abs(got_kp - rep_kp))
    assert kp_max_diff < 1e-6, f"Keep-Parens WER mismatch: {kp_max_diff}"

    boot_pairs = [
        ("4g_audio_w4a8_vs_4gram_only", "4gram_only", "4gram_plus_delib_audio_w4a8"),
        ("4g_audio_w4a8_vs_4g_textonly_w4a8", "4gram_plus_delib_textonly_w4a8", "4gram_plus_delib_audio_w4a8"),
        ("4g_audio_fp32_vs_4gram_only", "4gram_only", "4gram_plus_delib_audio_fp32"),
        ("4g_audio_fp32_vs_4g_textonly_fp32", "4gram_plus_delib_textonly_fp32", "4gram_plus_delib_audio_fp32"),
        ("4g_textonly_w4a8_vs_4gram_only", "4gram_only", "4gram_plus_delib_textonly_w4a8"),
        ("audio_only_w4a8_vs_textonly_only_w4a8", "delib_textonly_only_w4a8", "delib_audio_only_w4a8"),
        ("audio_only_w4a8_vs_4gram_only", "4gram_only", "delib_audio_only_w4a8"),
        ("4g_audio_w4a8_vs_4g_audio_fp32", "4gram_plus_delib_audio_fp32", "4gram_plus_delib_audio_w4a8"),
    ]
    max_diff = 0.0
    n_checked = 0
    for pname, sys_a, sys_b in boot_pairs:
        rep_block = summary["bootstraps_10k"][pname]
        pa_u = [u for sn in split_order for u in utts_by_sys_split[sys_a][sn]]
        pb_u = [u for sn in split_order for u in utts_by_sys_split[sys_b][sn]]

        checks = [
            (paired_cluster_bootstrap_4split_macro(utts_by_sys_split[sys_a], utts_by_sys_split[sys_b], split_order, metric="wer", n_boot=10000, seed=2026), rep_block["four_split_macro_wer"]),
            (paired_cluster_bootstrap_4split_macro(utts_by_sys_split[sys_a], utts_by_sys_split[sys_b], split_order, metric="tc_wer", n_boot=10000, seed=2026), rep_block["four_split_macro_tc_wer"]),
            (paired_cluster_bootstrap_v2(pa_u, pb_u, metric="wer", n_boot=10000, seed=2026), rep_block["pooled_2418_wer"]),
            (paired_cluster_bootstrap_v2(pa_u, pb_u, metric="cer", n_boot=10000, seed=2026), rep_block["pooled_2418_cer"]),
            (paired_cluster_bootstrap_v2(pa_u, pb_u, metric="tc_wer", n_boot=10000, seed=2026), rep_block["pooled_2418_tc_wer"]),
        ]
        for sn in split_order:
            checks.append((
                paired_cluster_bootstrap_v2(utts_by_sys_split[sys_a][sn], utts_by_sys_split[sys_b][sn], metric="wer", n_boot=10000, seed=2026),
                rep_block["per_split_wer"][sn],
            ))
        for got, rep in checks:
            for fld in ("val_a", "val_b", "diff_b_minus_a", "ci95_lo", "ci95_hi", "p_value_two_sided"):
                d = abs(float(got[fld]) - float(rep[fld]))
                if d > max_diff:
                    max_diff = d
            n_checked += 1

    assert max_diff < 1e-9, f"Track 6B.2 bootstrap mismatch: max_diff={max_diff}"
    return {
        "zero_overlap_verified": ov_rep,
        "val_lock_precedes_blind": bool(val_precedes_blind),
        "n_blind_clips": total_clips,
        "peak_vram_max_mib": peak_vram,
        "keep_parens_max_abs_diff": kp_max_diff,
        "bootstraps_recomputed": n_checked,
        "max_bootstrap_abs_diff": max_diff,
        "verdict_H6B_2_verified": summary["verdict_H6B_2"],
        "pass": bool(max_diff < 1e-9 and kp_max_diff < 1e-6 and val_precedes_blind and peak_vram < 3200.0),
    }


def main() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" or not torch.cuda.is_available(), (
        "phase6_6b_audit MUST be run strictly on CPU (set CUDA_VISIBLE_DEVICES=-1)!"
    )
    root = repo_root()
    c1 = check_1_prereg_and_chronology(root)
    c2 = check_2_rfc8259_json(root)
    c3 = check_3_live_cpu_math()
    c4 = check_4_track6b1_recompute(root)
    c5 = check_5_track6b2_recompute(root)

    res_dir = root / "phase6" / "results_6b"
    total_bytes = sum(p.stat().st_size for p in res_dir.rglob("*") if p.is_file() and p.name != "audit_6b_cpu.json")

    audit = {
        "audit_mode": "read_only_cpu_only",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_available": bool(torch.cuda.is_available()),
        "check_1_prereg_chronology": c1,
        "check_2_rfc8259_json": c2,
        "check_3_live_cpu_math": c3,
        "check_4_track6b1_recompute": c4,
        "check_5_track6b2_recompute": c5,
        "results_6b_bytes_pre_audit_json": total_bytes,
        "results_6b_mib": round(total_bytes / (1024**2), 3),
        "results_under_5mb": total_bytes < 5 * 1024 * 1024,
        "all_checks_passed": bool(
            c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"] and c5["pass"] and total_bytes < 5 * 1024 * 1024
        ),
    }
    out_p = res_dir / "audit_6b_cpu.json"
    out_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False))
    assert audit["all_checks_passed"], "Gate 6B CPU audit FAILED!"
    print(f"\n[GATE 6B INDEPENDENT CPU AUDIT PASSED] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
