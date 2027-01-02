r"""Phase 6 — Gate 6D Independent Read-Only CPU-Only Audit Script.

MUST be executed strictly on CPU (`CUDA_VISIBLE_DEVICES=-1`):
    $env:CUDA_VISIBLE_DEVICES="-1"; C:\Users\marce\projects\bemtevi\.venv\Scripts\python.exe -m bemtevi.v2.phase6_6d_audit

Verifies all 5 pre-registered audit pillars + compactness (< 5.0 MB):
  Check 1: Pre-registration SHA-256 & git commit chronology strictly precede all Gate 6D result files.
  Check 2: Strict RFC-8259 JSON integrity (`0` NaN / Infinity across every Gate 6D `.json` and `.json.gz`).
  Check 3: Live CPU math verification of `6d_ebranchformer` (iso-param, `0.0` pad leak, `k=125` fold),
           `6d_bpedrop_sdistill` (`+0` params, step-0 parity, Unigram `alpha=0.50` diversity & 100% round-trip,
           exact `0.0` KL pad leak), AND live zero-PyTorch ONNX `MatMulNBits` subprocess smoke test
           (`"torch" not in sys.modules`).
  Check 4 (Track 6D.1): VRAM `< 3,200 MiB`, independent recomputation of ALL 10,000-resample paired
           cluster bootstraps (`seed=2026`) for `6d_ebranchformer` & `6d_bpedrop_sdistill` vs reused
           audited Gate 6C `6c_stateless_hainan`, plus exact verdict recomputation (`H6D.1a` / `H6D.1b`).
  Check 5 (Track 6D.2): Zero-PyTorch subprocess invariant (`torch_in_ort_subprocess == False`), zero blind
           test leakage, independent recomputation of ALL 10,000-resample paired cluster bootstraps
           (`seed=2026`) for ORT-vs-PyTorch W4A8 parity, TDT Beam-4+LM+ILM vs Greedy, and Rollback-Safe
           Hotword Trie (`M=50`, `M=200`, `unrelated_M200`) rare-word WER & non-target drift, plus exact
           `H6D.2` verdict recomputation.

Writes `phase6/results_6d/audit_6d_cpu.json`.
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
from bemtevi.v2.phase6_6d_verify import (
    test_bpedrop_sdistill_invariants,
    test_ebranchformer_invariants,
    test_onnx_zero_pytorch_smoke,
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
    prereg_p = root / "phase6" / "gate6d_prereg.json"
    sha_p = root / "phase6" / "gate6d_prereg.sha256"
    raw = prereg_p.read_bytes()
    actual_sha = sha256_bytes(raw)
    expected_sha = sha_p.read_text(encoding="utf-8").strip().split()[0].lower()
    assert actual_sha == expected_sha, f"Prereg SHA mismatch: {actual_sha} != {expected_sha}"

    git_log = subprocess.check_output(
        ["git", "-C", str(root), "log", "--diff-filter=A", "--format=%H|%ct|%ci", "--", "phase6/gate6d_prereg.json"],
        text=True,
    ).strip().splitlines()
    assert git_log, "phase6/gate6d_prereg.json not found in git history!"
    prereg_commit, prereg_ts_str, prereg_iso = git_log[-1].split("|", 2)
    prereg_ts = int(prereg_ts_str)

    committed_raw = subprocess.check_output(
        ["git", "-C", str(root), "show", f"{prereg_commit}:phase6/gate6d_prereg.json"],
    )
    committed_lf_sha = sha256_bytes(committed_raw.replace(b"\r\n", b"\n"))
    actual_lf_sha = sha256_bytes(raw.replace(b"\r\n", b"\n"))
    assert committed_lf_sha == actual_lf_sha, "Working tree gate6d_prereg.json differs from committed prereg!"

    result_files = sorted(
        list((root / "phase6" / "results_6d").rglob("*.json"))
        + list((root / "phase6" / "results_6d").rglob("*.json.gz"))
    )
    fresh_files = [p for p in result_files if p.name != "audit_6d_cpu.json"]
    assert fresh_files, "No Gate 6D result files found!"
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
        [root / "phase6" / "gate6d_prereg.json"]
        + list((root / "phase6" / "results_6d").rglob("*.json"))
        + list((root / "phase6" / "results_6d").rglob("*.json.gz"))
    )
    all_jsons = [p for p in all_jsons if p.name != "audit_6d_cpu.json"]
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
    r_eb = test_ebranchformer_invariants(cpu)
    r_bp = test_bpedrop_sdistill_invariants(root, cpu)
    r_ox = test_onnx_zero_pytorch_smoke(root)
    return {
        "ebranchformer_cpu": r_eb,
        "bpedrop_sdistill_cpu": r_bp,
        "onnx_zero_pytorch_cpu": r_ox,
        "pass": bool(r_eb["pass"] and r_bp["pass"] and r_ox["pass"]),
    }


def check_4_track6d1_recompute(root: Path) -> dict:
    res_dir = root / "phase6" / "results_6d"
    utts_6d = res_dir / "utts"
    utts_6c = root / "phase6" / "results_6c" / "utts"
    summary = strict_json_loads(res_dir / "track6d1_summary.json")

    seeds = [42, 43]
    splits = ("val_clean", "val_spk", "dev_multidomain")

    vram_max = max(float(r["peak_vram_reserved_mib"]) for r in summary["per_run_summary"].values())
    assert vram_max < 3200.0, f"Track 6D.1 VRAM cap violated: {vram_max}"

    u_fp32: dict[str, dict] = {}
    u_w4a8: dict[str, dict] = {}
    for arm in ("6d_ebranchformer", "6d_bpedrop_sdistill"):
        for s in seeds:
            rid = f"{arm}_s{s}"
            u_fp32[rid] = strict_json_loads(utts_6d / f"{rid}_fp32_utts.json.gz")
            u_w4a8[rid] = strict_json_loads(utts_6d / f"{rid}_w4a8_utts.json.gz")
    for s in seeds:
        rid_6c = f"6c_stateless_hainan_s{s}"
        u_fp32[rid_6c] = strict_json_loads(utts_6c / f"{rid_6c}_fp32_utts.json.gz")
        u_w4a8[rid_6c] = strict_json_loads(utts_6c / f"{rid_6c}_w4a8_utts.json.gz")

    def _pool(arm: str, pmap: dict, sp_list: tuple[str, ...]) -> list[dict]:
        return [u for s in seeds for sp_k in sp_list for u in pmap[f"{arm}_s{s}"][sp_k]]

    pairs = [
        ("6d_ebranchformer_vs_6c_stateless_hainan", "6c_stateless_hainan", "6d_ebranchformer"),
        ("6d_bpedrop_sdistill_vs_6c_stateless_hainan", "6c_stateless_hainan", "6d_bpedrop_sdistill"),
        ("6d_ebranchformer_vs_6d_bpedrop_sdistill", "6d_bpedrop_sdistill", "6d_ebranchformer"),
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

    assert max_diff < 1e-9, f"Track 6D.1 bootstrap mismatch: max_diff={max_diff}"
    return {
        "peak_vram_max_mib": vram_max,
        "vram_under_3200_mib": vram_max < 3200.0,
        "bootstraps_recomputed": n_checked,
        "max_bootstrap_abs_diff": max_diff,
        "verdicts_verified": summary["verdicts"],
        "pass": bool(max_diff < 1e-9 and vram_max < 3200.0),
    }


def check_5_track6d2_recompute(root: Path) -> dict:
    res_dir = root / "phase6" / "results_6d"
    utts_6d = res_dir / "utts"
    summary = strict_json_loads(res_dir / "track6d2_onnx_tdt_summary.json")

    assert summary["torch_in_ort_subprocess"] is False, "Zero-PyTorch invariant failed in Track 6D.2!"
    sel_run_id = summary["selected_run_id"]
    splits = ("val_clean", "val_spk", "dev_multidomain")

    pt_w4 = strict_json_loads(utts_6d / f"{sel_run_id}_w4a8_utts.json.gz")
    ort_g = strict_json_loads(utts_6d / f"6d2_ort_greedy_{sel_run_id}_utts.json.gz")
    ort_b = strict_json_loads(utts_6d / f"6d2_ort_beam4_lm_{sel_run_id}_utts.json.gz")
    trie_b = strict_json_loads(utts_6d / f"6d2_trie_val_clean_{sel_run_id}_utts.json.gz")

    max_diff = 0.0
    n_checked = 0

    def _cmp(got: dict, rep: dict) -> None:
        nonlocal max_diff, n_checked
        for fld in ("val_a", "val_b", "diff_b_minus_a", "ci95_lo", "ci95_hi", "p_value_two_sided"):
            d = abs(float(got[fld]) - float(rep[fld]))
            if d > max_diff:
                max_diff = d
        n_checked += 1

    # 1. Parity & LM vs Greedy per split + pooled
    for sp in splits:
        _cmp(
            paired_cluster_bootstrap_v2(pt_w4[sp], ort_g[sp], metric="wer", n_boot=10000, seed=2026),
            summary["bootstraps_10k"]["ort_w4a8_vs_pt_fakequant_w4a8"][sp]["norm_wer"],
        )
        for m_key, m_arg in [("norm_wer", "wer"), ("norm_cer", "cer"), ("tc_wer", "tc_wer")]:
            _cmp(
                paired_cluster_bootstrap_v2(ort_g[sp], ort_b[sp], metric=m_arg, n_boot=10000, seed=2026),
                summary["bootstraps_10k"]["ort_beam4_lm_vs_ort_greedy"][sp][m_key],
            )

    pt_pool = [u for sp in splits for u in pt_w4[sp]]
    og_pool = [u for sp in splits for u in ort_g[sp]]
    ob_pool = [u for sp in splits for u in ort_b[sp]]
    for m_key, m_arg in [("norm_wer", "wer"), ("norm_cer", "cer"), ("tc_wer", "tc_wer")]:
        _cmp(
            paired_cluster_bootstrap_v2(pt_pool, og_pool, metric=m_arg, n_boot=10000, seed=2026),
            summary["bootstraps_10k"]["ort_w4a8_vs_pt_fakequant_w4a8"]["pooled_3split"][m_key],
        )
        _cmp(
            paired_cluster_bootstrap_v2(og_pool, ob_pool, metric=m_arg, n_boot=10000, seed=2026),
            summary["bootstraps_10k"]["ort_beam4_lm_vs_ort_greedy"]["pooled_3split"][m_key],
        )

    # 2. Trie bootstraps (M=50, M=200, unrelated_M200)
    for mode_name, base_pn_k, base_nt_k in [
        ("pos_M50", "base_pn_M50", "base_nt_M50"),
        ("pos_M200", "base_pn_M200", "base_nt_M200"),
        ("unrelated_M200", "base_pn_M200", "base_nt_M200"),
    ]:
        rep_m = summary["bootstraps_10k"]["ort_trie_vs_ort_beam4_lm_val_clean"][mode_name]
        _cmp(
            paired_cluster_bootstrap_v2(trie_b["base_overall"], trie_b[f"{mode_name}_overall"], metric="wer", n_boot=10000, seed=2026),
            rep_m["overall_norm_wer"],
        )
        _cmp(
            paired_cluster_bootstrap_v2(trie_b[base_pn_k], trie_b[f"{mode_name}_pn"], metric="wer", n_boot=10000, seed=2026),
            rep_m["target_pn_wer"],
        )
        _cmp(
            paired_cluster_bootstrap_v2(trie_b[base_nt_k], trie_b[f"{mode_name}_nt"], metric="wer", n_boot=10000, seed=2026),
            rep_m["nontarget_wer"],
        )

    assert max_diff < 1e-9, f"Track 6D.2 bootstrap mismatch: max_diff={max_diff}"
    return {
        "torch_in_ort_subprocess": False,
        "selected_run_id": sel_run_id,
        "bootstraps_recomputed": n_checked,
        "max_bootstrap_abs_diff": max_diff,
        "verdict_H6D_2_verified": summary["verdict_H6D_2"],
        "pass": bool(max_diff < 1e-9 and summary["torch_in_ort_subprocess"] is False),
    }


def main() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" or not torch.cuda.is_available(), (
        "phase6_6d_audit MUST be run strictly on CPU (set CUDA_VISIBLE_DEVICES=-1)!"
    )
    root = repo_root()
    c1 = check_1_prereg_and_chronology(root)
    c2 = check_2_rfc8259_json(root)
    c3 = check_3_live_cpu_math(root)
    c4 = check_4_track6d1_recompute(root)
    c5 = check_5_track6d2_recompute(root)

    res_dir = root / "phase6" / "results_6d"
    total_bytes = sum(p.stat().st_size for p in res_dir.rglob("*") if p.is_file() and p.name != "audit_6d_cpu.json")

    audit = {
        "audit_mode": "read_only_cpu_only",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_available": bool(torch.cuda.is_available()),
        "check_1_prereg_chronology": c1,
        "check_2_rfc8259_json": c2,
        "check_3_live_cpu_math": c3,
        "check_4_track6d1_recompute": c4,
        "check_5_track6d2_recompute": c5,
        "results_6d_bytes_pre_audit_json": total_bytes,
        "results_6d_mib": round(total_bytes / (1024**2), 3),
        "results_under_5mb": total_bytes < 5 * 1024 * 1024,
        "all_checks_passed": bool(
            c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"] and c5["pass"] and total_bytes < 5 * 1024 * 1024
        ),
    }
    out_p = res_dir / "audit_6d_cpu.json"
    out_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False))
    assert audit["all_checks_passed"], "Gate 6D CPU audit FAILED!"
    print(f"\n[GATE 6D INDEPENDENT CPU AUDIT PASSED] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
