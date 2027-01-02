r"""Phase 6 — Gate 6C Independent Read-Only CPU-Only Audit Script.

MUST be executed strictly on CPU (`CUDA_VISIBLE_DEVICES=-1`):
    $env:CUDA_VISIBLE_DEVICES="-1"; C:\Users\marce\projects\bemtevi\.venv\Scripts\python.exe -m bemtevi.v2.phase6_6c_audit

Verifies all 6 pre-registered audit pillars + compactness (< 5.0 MB):
  Check 1: Pre-registration SHA-256 & git commit chronology strictly precede all Gate 6C result files.
  Check 2: Strict RFC-8259 JSON integrity (`0` NaN / Infinity across every Gate 6C `.json` and `.json.gz`).
  Check 3: Live CPU math verification of Stateless HAINAN-TDT (`0.0` FP64 stream-vs-par, `0.0` causal leak,
           `0.0` encoder pad leak, `k=125` fold), SVFormer + Canon-D (`0.0` pad leak with non-zero Canon-D,
           `< 15.00M` params, `< 9.154 MiB` W4A8, `V_shared` grad flow, `k=125` fold), Entity-GRPO
           (`0.0` split diff, `< 1e-5` detached grad parity), and Bidir 320ms LeT vMF (`0` pad masked).
  Check 4 (Track 6C.1): VRAM `< 3,200 MiB`, independent recomputation of ALL 10,000-resample paired
           cluster bootstraps (`seed=2026`) for `6c_stateless_hainan`, `6c_svformer_canon`, and
           `6c_hainan_nar` vs reused audited Gate 6B `6b_sc_ctc`.
  Check 5 (Track 6C.2a): Zero train/eval/blind overlap, strict `val_clean+val_spk` lock chronology,
           `2,418` blind clips, VRAM `< 3,200 MiB`, independent recomputation of ALL 10,000-resample
           paired cluster bootstraps (`seed=2026`) for Norm WER, Blind Entity WER, Strict Proper WER,
           TC-WER, and FLEURS Keep-Parens WER.
  Check 6 (Track 6C.2b): Unlabeled pretraining (`transcripts_read=False`), VRAM `< 3,200 MiB`,
           exact match of loaded Gate 5W.1 reference metrics, and independent recomputation of `H6C.2b`.

Writes `phase6/results_6c/audit_6c_cpu.json`.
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
from bemtevi.v2.phase6_6b_track2_delib import paired_cluster_bootstrap_4split_macro, verify_zero_overlap
from bemtevi.v2.phase6_6c_entity_grpo import (
    paired_cluster_bootstrap_4split_macro_custom,
    paired_cluster_bootstrap_custom,
)
from bemtevi.v2.phase6_6c_verify import (
    test_bidir_320ms_let_vmf_invariants,
    test_entity_grpo_invariants,
    test_stateless_hainan_invariants,
    test_svformer_canon_invariants,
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
    prereg_p = root / "phase6" / "gate6c_prereg.json"
    sha_p = root / "phase6" / "gate6c_prereg.sha256"
    raw = prereg_p.read_bytes()
    actual_sha = sha256_bytes(raw)
    expected_sha = sha_p.read_text(encoding="utf-8").strip().split()[0].lower()
    assert actual_sha == expected_sha, f"Prereg SHA mismatch: {actual_sha} != {expected_sha}"

    git_log = subprocess.check_output(
        ["git", "-C", str(root), "log", "--diff-filter=A", "--format=%H|%ct|%ci", "--", "phase6/gate6c_prereg.json"],
        text=True,
    ).strip().splitlines()
    assert git_log, "phase6/gate6c_prereg.json not found in git history!"
    prereg_commit, prereg_ts_str, prereg_iso = git_log[-1].split("|", 2)
    prereg_ts = int(prereg_ts_str)

    committed_raw = subprocess.check_output(
        ["git", "-C", str(root), "show", f"{prereg_commit}:phase6/gate6c_prereg.json"],
    )
    committed_lf_sha = sha256_bytes(committed_raw.replace(b"\r\n", b"\n"))
    actual_lf_sha = sha256_bytes(raw.replace(b"\r\n", b"\n"))
    assert committed_lf_sha == actual_lf_sha, "Working tree gate6c_prereg.json differs from committed prereg!"

    result_files = sorted(
        list((root / "phase6" / "results_6c").rglob("*.json"))
        + list((root / "phase6" / "results_6c").rglob("*.json.gz"))
    )
    fresh_files = [p for p in result_files if p.name != "audit_6c_cpu.json"]
    assert fresh_files, "No Gate 6C result files found!"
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
        [root / "phase6" / "gate6c_prereg.json"]
        + list((root / "phase6" / "results_6c").rglob("*.json"))
        + list((root / "phase6" / "results_6c").rglob("*.json.gz"))
    )
    all_jsons = [p for p in all_jsons if p.name != "audit_6c_cpu.json"]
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


def check_3_live_cpu_math(root: Path) -> dict:
    cpu = torch.device("cpu")
    r_sh = test_stateless_hainan_invariants(cpu)
    r_sv = test_svformer_canon_invariants(cpu)
    r_gr = test_entity_grpo_invariants(root, cpu)
    r_lv = test_bidir_320ms_let_vmf_invariants(cpu)
    return {
        "stateless_hainan_cpu": r_sh,
        "svformer_canon_cpu": r_sv,
        "entity_grpo_cpu": r_gr,
        "bidir_320ms_let_vmf_cpu": r_lv,
        "pass": bool(r_sh["pass"] and r_sv["pass"] and r_gr["pass"] and r_lv["pass"]),
    }


def check_4_track6c1_recompute(root: Path) -> dict:
    res_dir = root / "phase6" / "results_6c"
    utts_6c = res_dir / "utts"
    utts_6b = root / "phase6" / "results_6b" / "utts"
    summary = strict_json_loads(res_dir / "track6c1_summary.json")

    seeds = [42, 43]
    splits = ("val_clean", "val_spk", "dev_multidomain")

    vram_max = max(float(r["peak_vram_reserved_mib"]) for r in summary["per_run_summary"].values())
    assert vram_max < 3200.0, f"Track 6C.1 VRAM cap violated: {vram_max}"

    u_fp32: dict[str, dict] = {}
    u_w4a8: dict[str, dict] = {}
    for arm in ("6c_stateless_hainan", "6c_svformer_canon", "6c_hainan_nar"):
        for s in seeds:
            rid = f"{arm}_s{s}"
            u_fp32[rid] = strict_json_loads(utts_6c / f"{rid}_fp32_utts.json.gz")
            u_w4a8[rid] = strict_json_loads(utts_6c / f"{rid}_w4a8_utts.json.gz")
    for s in seeds:
        rid_6b = f"6b_sc_ctc_s{s}"
        u_fp32[rid_6b] = strict_json_loads(utts_6b / f"{rid_6b}_fp32_utts.json.gz")
        u_w4a8[rid_6b] = strict_json_loads(utts_6b / f"{rid_6b}_w4a8_utts.json.gz")

    def _pool(arm: str, pmap: dict, sp_list: tuple[str, ...]) -> list[dict]:
        return [u for s in seeds for sp_k in sp_list for u in pmap[f"{arm}_s{s}"][sp_k]]

    pairs = [
        ("6c_stateless_hainan_vs_6b_sc_ctc", "6b_sc_ctc", "6c_stateless_hainan"),
        ("6c_svformer_canon_vs_6b_sc_ctc", "6b_sc_ctc", "6c_svformer_canon"),
        ("6c_stateless_hainan_vs_6c_svformer_canon", "6c_svformer_canon", "6c_stateless_hainan"),
        ("6c_hainan_nar_vs_6c_stateless_hainan", "6c_stateless_hainan", "6c_hainan_nar"),
        ("6c_hainan_nar_vs_6b_sc_ctc", "6b_sc_ctc", "6c_hainan_nar"),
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

    assert max_diff < 1e-9, f"Track 6C.1 bootstrap mismatch: max_diff={max_diff}"
    return {
        "peak_vram_max_mib": vram_max,
        "vram_under_3200_mib": vram_max < 3200.0,
        "bootstraps_recomputed": n_checked,
        "max_bootstrap_abs_diff": max_diff,
        "verdicts_verified": summary["verdicts"],
        "pass": bool(max_diff < 1e-9 and vram_max < 3200.0),
    }


def check_5_track6c2a_recompute(root: Path) -> dict:
    res_dir = root / "phase6" / "results_6c"
    utts_6c = res_dir / "utts"
    val_lock_p = res_dir / "track6c2a_val_lock.json"
    summary_p = res_dir / "track6c2a_grpo_summary.json"
    val_lock = strict_json_loads(val_lock_p)
    summary = strict_json_loads(summary_p)

    ov_rep = verify_zero_overlap(
        root / "phase2" / "subsets" / "train_16a_40h.jsonl",
        [root / "data" / "val.jsonl", root / "data" / "fleurs_test.jsonl", root / "data" / "cv_test.jsonl"],
    )

    val_precedes_blind = val_lock_p.stat().st_mtime <= summary_p.stat().st_mtime + 1.0
    assert val_lock["locked_checkpoints"] == summary["val_lock"]["locked_checkpoints"]

    peak_vram = float(summary["peak_vram_max_mib"])
    assert peak_vram < 3200.0, f"Track 6C.2a VRAM cap violated: {peak_vram}"

    split_order = ("fleurs_test_clean", "fleurs_test_spk", "cv_test_clean", "cv_test_spk")
    utts_by_sys_split: dict[str, dict[str, list[dict]]] = {}
    total_clips = 0
    for sn in split_order:
        bundle = strict_json_loads(utts_6c / f"6c2a_grpo_{sn}_utts.json.gz")
        for sys_name, u_list in bundle.items():
            utts_by_sys_split.setdefault(sys_name, {})[sn] = u_list
        total_clips += len(bundle["stage3_rl_beam4_lm"])
    assert total_clips == 2418, f"Expected 2418 blind clips, got {total_clips}"

    # Verify FLEURS Keep-Parens WER and Blind Entity WER directly from utterance records
    kp_max_diff = 0.0
    ent_max_diff = 0.0
    for sn in split_order:
        for sys_name in utts_by_sys_split:
            u_list = utts_by_sys_split[sys_name][sn]
            got_kp = round(100.0 * sum(u["kp_w_edits"] for u in u_list) / max(1, sum(u["kp_words"] for u in u_list)), 2)
            rep_kp = float(summary["blind_splits"][sn]["systems"][sys_name]["keep_parens_wer_pct"])
            kp_max_diff = max(kp_max_diff, abs(got_kp - rep_kp))

            got_ent = round(100.0 * sum(u["ent_errors"] for u in u_list) / max(1, sum(u["ent_words"] for u in u_list)), 2)
            rep_ent = float(summary["blind_splits"][sn]["systems"][sys_name]["entity_wer_pct"])
            ent_max_diff = max(ent_max_diff, abs(got_ent - rep_ent))

    assert kp_max_diff < 1e-6 and ent_max_diff < 1e-6

    boot_pairs = [
        ("entity_vs_stage3_beam4_lm", "stage3_rl_beam4_lm", "6c_grpo_entity_beam4_lm"),
        ("uniform_vs_stage3_beam4_lm", "stage3_rl_beam4_lm", "6c_grpo_uniform_beam4_lm"),
        ("entity_vs_uniform_beam4_lm", "6c_grpo_uniform_beam4_lm", "6c_grpo_entity_beam4_lm"),
        ("entity_vs_stage3_greedy", "stage3_rl_greedy", "6c_grpo_entity_greedy"),
        ("uniform_vs_stage3_greedy", "stage3_rl_greedy", "6c_grpo_uniform_greedy"),
        ("entity_vs_uniform_greedy", "6c_grpo_uniform_greedy", "6c_grpo_entity_greedy"),
    ]
    max_diff = 0.0
    n_checked = 0
    for pname, sys_a, sys_b in boot_pairs:
        rep_block = summary["bootstraps_10k"][pname]
        pa_u = [u for sn in split_order for u in utts_by_sys_split[sys_a][sn]]
        pb_u = [u for sn in split_order for u in utts_by_sys_split[sys_b][sn]]

        checks = [
            (paired_cluster_bootstrap_4split_macro(utts_by_sys_split[sys_a], utts_by_sys_split[sys_b], split_order, metric="wer", n_boot=10000, seed=2026), rep_block["four_split_macro_wer"]),
            (paired_cluster_bootstrap_4split_macro_custom(utts_by_sys_split[sys_a], utts_by_sys_split[sys_b], split_order, "ent_errors", "ent_words", "entity_wer", n_boot=10000, seed=2026), rep_block["four_split_macro_entity_wer"]),
            (paired_cluster_bootstrap_4split_macro_custom(utts_by_sys_split[sys_a], utts_by_sys_split[sys_b], split_order, "prop_errors", "prop_words", "strict_proper_wer", n_boot=10000, seed=2026), rep_block["four_split_macro_strict_proper_wer"]),
            (paired_cluster_bootstrap_4split_macro(utts_by_sys_split[sys_a], utts_by_sys_split[sys_b], split_order, metric="tc_wer", n_boot=10000, seed=2026), rep_block["four_split_macro_tc_wer"]),
            (paired_cluster_bootstrap_v2(pa_u, pb_u, metric="wer", n_boot=10000, seed=2026), rep_block["pooled_2418_wer"]),
            (paired_cluster_bootstrap_custom(pa_u, pb_u, "ent_errors", "ent_words", "entity_wer", n_boot=10000, seed=2026), rep_block["pooled_2418_entity_wer"]),
            (paired_cluster_bootstrap_custom(pa_u, pb_u, "prop_errors", "prop_words", "strict_proper_wer", n_boot=10000, seed=2026), rep_block["pooled_2418_strict_proper_wer"]),
            (paired_cluster_bootstrap_v2(pa_u, pb_u, metric="tc_wer", n_boot=10000, seed=2026), rep_block["pooled_2418_tc_wer"]),
        ]
        for sn in split_order:
            checks.append((
                paired_cluster_bootstrap_v2(utts_by_sys_split[sys_a][sn], utts_by_sys_split[sys_b][sn], metric="wer", n_boot=10000, seed=2026),
                rep_block["per_split"][sn]["norm_wer"],
            ))
            checks.append((
                paired_cluster_bootstrap_custom(utts_by_sys_split[sys_a][sn], utts_by_sys_split[sys_b][sn], "ent_errors", "ent_words", "entity_wer", n_boot=10000, seed=2026),
                rep_block["per_split"][sn]["entity_wer"],
            ))
        for got, rep in checks:
            for fld in ("val_a", "val_b", "diff_b_minus_a", "ci95_lo", "ci95_hi", "p_value_two_sided"):
                d = abs(float(got[fld]) - float(rep[fld]))
                if d > max_diff:
                    max_diff = d
            n_checked += 1

    assert max_diff < 1e-9, f"Track 6C.2a bootstrap mismatch: max_diff={max_diff}"
    return {
        "zero_overlap_verified": ov_rep,
        "val_lock_precedes_blind": bool(val_precedes_blind),
        "n_blind_clips": total_clips,
        "peak_vram_max_mib": peak_vram,
        "keep_parens_max_abs_diff": kp_max_diff,
        "entity_wer_max_abs_diff": ent_max_diff,
        "bootstraps_recomputed": n_checked,
        "max_bootstrap_abs_diff": max_diff,
        "verdict_H6C_2a_verified": summary["verdict_H6C_2a"],
        "pass": bool(max_diff < 1e-9 and kp_max_diff < 1e-6 and ent_max_diff < 1e-6 and val_precedes_blind and peak_vram < 3200.0),
    }


def check_6_track6c2b_verify(root: Path) -> dict:
    res_dir = root / "phase6" / "results_6c"
    summary = strict_json_loads(res_dir / "track6c2b_let_vmf_probe_summary.json")
    ref_5w1 = strict_json_loads(root / "phase5" / "results_5w" / "track5w1_summary.json")

    assert summary["pretrain_summary"]["transcripts_read"] is False
    peak_vram = float(summary["peak_vram_max_mib"])
    assert peak_vram < 3200.0, f"Track 6C.2b VRAM cap violated: {peak_vram}"

    got_5w1_wer = float(summary["comparisons"]["gate5w1_causal_80ms_let_vmf_loaded"]["s42_step300_val_clean"]["norm_wer_pct"])
    ref_5w1_wer = float(ref_5w1["pre_ft_diagnostics"]["5w_v3_let_vmf_jepa_s42"]["frozen_linear_ctc_probe"]["val_clean"]["norm_wer_pct"])
    assert abs(got_5w1_wer - ref_5w1_wer) < 1e-9

    v = summary["verdict_H6C_2b"]
    recomp_pass = bool(
        (v["bidir_320ms_ep1_val_clean_wer_pct"] - ref_5w1_wer <= -10.0)
        and (v["bc_erank_clean"] >= 15.0)
        and (v["empty_hyp_pct_ep1"] < 5.0)
        and (v["blank_frame_pct_ep1"] < 95.0)
    )
    assert recomp_pass == bool(v["passed"])
    return {
        "transcripts_read_during_pretrain": False,
        "peak_vram_max_mib": peak_vram,
        "gate5w1_ref_exact_match": True,
        "verdict_H6C_2b_verified": v,
        "pass": bool(peak_vram < 3200.0 and recomp_pass == bool(v["passed"])),
    }


def main() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" or not torch.cuda.is_available(), (
        "phase6_6c_audit MUST be run strictly on CPU (set CUDA_VISIBLE_DEVICES=-1)!"
    )
    root = repo_root()
    c1 = check_1_prereg_and_chronology(root)
    c2 = check_2_rfc8259_json(root)
    c3 = check_3_live_cpu_math(root)
    c4 = check_4_track6c1_recompute(root)
    c5 = check_5_track6c2a_recompute(root)
    c6 = check_6_track6c2b_verify(root)

    res_dir = root / "phase6" / "results_6c"
    total_bytes = sum(p.stat().st_size for p in res_dir.rglob("*") if p.is_file() and p.name != "audit_6c_cpu.json")

    audit = {
        "audit_mode": "read_only_cpu_only",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_available": bool(torch.cuda.is_available()),
        "check_1_prereg_chronology": c1,
        "check_2_rfc8259_json": c2,
        "check_3_live_cpu_math": c3,
        "check_4_track6c1_recompute": c4,
        "check_5_track6c2a_recompute": c5,
        "check_6_track6c2b_verify": c6,
        "results_6c_bytes_pre_audit_json": total_bytes,
        "results_6c_mib": round(total_bytes / (1024**2), 3),
        "results_under_5mb": total_bytes < 5 * 1024 * 1024,
        "all_checks_passed": bool(
            c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"] and c5["pass"] and c6["pass"] and total_bytes < 5 * 1024 * 1024
        ),
    }
    out_p = res_dir / "audit_6c_cpu.json"
    out_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False))
    assert audit["all_checks_passed"], "Gate 6C CPU audit FAILED!"
    print(f"\n[GATE 6C INDEPENDENT CPU AUDIT PASSED] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
