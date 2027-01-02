# Phase 6 — Gate 6D Independent Read-Only CPU-Only Audit (`REVIEW_6D.md`)

- **Audit Command:** `$env:CUDA_VISIBLE_DEVICES="-1"; .\.venv\Scripts\python.exe -m bemtevi.v2.phase6_6d_audit`
- **Audit Mode:** `read_only_cpu_only` (`cuda_available: false`)
- **Audit Artifact:** [`phase6/results_6d/audit_6d_cpu.json`](results_6d/audit_6d_cpu.json)
- **Overall Result:** **`PASS` (5 / 5 Pillars + Compact Size Check Passed)**

---

## Audit Pillar Verification

| Pillar | Scope Checked | Result | Key Verified Metrics |
|---|---|---|---|
| **Check 1 — Pre-Reg & Chronology** | SHA-256 of `phase6/gate6d_prereg.json` vs `phase6/gate6d_prereg.sha256` & git commit history | **PASS** | SHA-256 `9997b72a6d1f538e264a32fd49b365c6175b87c33d6b6ac09b32f021348e9d8f`; committed at `c3db0a9` (`2027-01-02 00:02:48 -0300`), strictly preceding all `14` Gate 6D result files (earliest `2027-01-02T00:09:31`). |
| **Check 2 — Strict RFC-8259 JSON** | Every `.json` and `.json.gz` under `phase6/gate6d_prereg.json` and `phase6/results_6d/` parsed with `parse_constant` rejecting `NaN`/`Infinity` | **PASS** | `15 / 15` JSON/JSON.GZ files valid (`0` NaN/Infinity constants). |
| **Check 3 — Live CPU Math & Zero-PyTorch ONNX Audit** | Independent CPU execution of all Gate 6D module invariant suites (`phase6_6d_verify.py`) + fresh zero-PyTorch ONNX subprocess smoke test on BOTH v3 architectures | **PASS** | **E-Branchformer:** `14,732,069` active params (`-0.80%` vs `14,850,853`, within `±2.0%`), `100%` `QATLinear` `in_features % 128 == 0`, `8.575 MiB` W4A8, valid-frame pad leak **`0.0`**, padded-frame max abs **`0.0`**, `k=125` STU fold diff **`9.5e-7`**.<br>**Unigram SubwordReg + SC-CTC Self-Distill:** exact **`+0`** extra params (`14,850,853`, `8.616 MiB`), step-0 forward diff **`0.0`**, Unigram `alpha=0.50` diversity `99.5%` (`1.0905×` len), `200/200` exact `sp.decode` round-trip, pickle-safe, KL pad loss/grad leak **`0.0`**, detached teacher grad `None`.<br>**Zero-PyTorch ONNX Smoke:** BOTH `stateless_hainan` (`108+2+1` `MatMulNBits`) and `ebranchformer` (`116+2+1` `MatMulNBits`) ran in fresh subprocess with `torch_in_subprocess = false`, `joint_max_abs_diff = 0.0`, `beam_no_trie == empty_trie`. |
| **Check 4 — Track 6D.1 Recomputation** | Zero blind test access, VRAM `< 3,200 MiB`, independent recomputation of ALL 10,000-resample paired cluster bootstraps (`seed=2026`, 447 clusters) from gzipped utterances vs reused audited Gate 6C `6c_stateless_hainan` | **PASS** | **`72 / 72`** bootstraps matched with **`0.0`** max abs diff; max peak VRAM **`3,180.0 MiB`** (`< 3,200 MiB`). |
| **Check 5 — Track 6D.2 Recomputation** | Zero-PyTorch subprocess invariant (`torch_in_ort_subprocess == false`), zero blind test access, independent recomputation of ALL 10k bootstraps (`seed=2026`) for ORT-vs-PyTorch W4A8 parity, TDT Beam-4+LM+ILM vs Greedy, and Rollback-Safe Hotword Trie (`M=50`, `M=200`, `unrelated_M200`) | **PASS** | `torch_in_ort_subprocess = false`; **`27 / 27`** bootstraps matched with **`0.0`** max abs diff; all `H6D.2` criteria verified honestly. |
| **Compactness & Hygiene** | Total size of `phase6/results_6d/` + temporary `.pt`/`.onnx` cleanup | **PASS** | `phase6/results_6d/` = **`1.722 MiB`** pre-audit (`< 5.0 MB` limit); all temporary `.pt` and `.onnx` files under `phase6/runs/gate6d/` deleted post-audit. |

---

## Audited Verdicts Sign-Off

1. **`H6D.1a` (`6d_ebranchformer` — Iso-Param E-Branchformer Parallel `Attn || Hankel-STU` + Depthwise Merge on `6c_stateless_hainan`): `DROP`**
   - Pooled 3-split Norm WER regressed vs `6c_stateless_hainan`: **`+1.640 pp`** FP32 (`52.622% → 54.262%`, CI `[+1.046, +2.239]`, `p < 2e-4`) and **`+2.795 pp`** Folded W4A8 (`54.327% → 57.122%`, CI `[+2.184, +3.403]`, `p < 2e-4`), widening the FP32→W4A8 gap from `+1.70 pp` to `+2.86 pp` at `140.28 ms/clip` (`+3.0%`).
2. **`H6D.1b` (`6d_bpedrop_sdistill` — `+0 B / +0 ms` Unigram `alpha=0.50` Subword Regularization + `0.05` `SC-CTC` Frame-Level KL Self-Distillation): `DROP`**
   - Pooled 3-split Norm WER vs `6c_stateless_hainan`: **`+0.574 pp`** FP32 (`52.622% → 53.196%`, CI `[-0.043, +1.202]`, `p = 0.0674`) and **`+1.775 pp`** Folded W4A8 (`54.327% → 56.102%`, CI `[+1.085, +2.451]`, `p < 2e-4`).
   - Notably, FP32 Pooled 3-Split **CER** significantly *improved* by **`-0.471 pp`** (`25.850% → 25.379%`, `p = 0.0142`; `val_clean` CER `-0.719 pp`, `p = 0.0088`), confirming better phonetic spelling fidelity even though whole-word WER and W4A8 quantization robustness regressed at 40h scale.
   - **`6c_stateless_hainan` remains the undisputed `bemtevi v3` architecture champion.**
3. **`H6D.2` (First-Ever Zero-PyTorch ONNX `MatMulNBits` W4A8 + Stateless TDT Beam-4 / 4-Gram LM / Zero-Encoder ILM / Rollback-Safe Hotword Trie Proof on `6d_ebranchformer_s42`): `NEEDS_ATTENTION` (4 / 6 Checks Passed Strongly; Pre-Cloud Pipeline Proven)**
   - **Zero-PyTorch Subprocess:** **PASS** (`"torch" not in sys.modules` = `True`, ORT `1.32.0`, real binary bundle **`12.269 MiB`**: `enc 10.787 + pred 1.271 + joint 0.211 MiB`).
   - **Real ORT W4A8 vs PyTorch Fake-Quant W4A8 Parity:** **PASS** (**`-0.029 pp`** pooled 3-split diff, `55.971% → 55.943%`, CI `[-0.219, +0.157]`, `p = 0.7846` — 14× tighter than the `±0.40 pp` gate!).
   - **Real ORT CPU `B=1` Throughput:** **PASS** (`4T`: **`146.91 ms/clip`**, `enc 128.54 + dec 18.37 ms`, **`82.12× RT`** `≥ 80× RT`; `1T`: `226.01 ms/clip`, `dec 10.49 ms`, `53.38× RT`).
   - **Stateless `HAINAN-TDT` Beam-4 + `5.13 MiB` 4-Gram LM + Zero-Encoder ILM:** **PASS** (**`-7.597 pp`** pooled 3-split WER vs ORT Greedy, `55.943% → 48.346%`, CI `[-8.537, -6.670]`, **`p < 2e-4`**; Punct F1 boosted `+11.4 pp` on `val_clean` `26.58% → 37.99%`!).
   - **Rollback-Safe Hotword Trie (`bw=1.2`) on 40h TDT:** Directional significant gain on `pos_M200` (**`-3.200 pp`** targeted proper-noun WER `96.80% → 93.60%`, **`p = 0.0354`**) with near-zero collateral drift (**`+0.135 pp`** non-target, **`+0.012 pp`** unrelated `M=200`), and `-3.448 pp` on `pos_M50` (`p = 0.7248`, `+0.291 pp` non-target drift), zero crashes; fell short of the `-10.0 pp` bar because baseline ultra-rare OOV proper-noun WER on a 40h model is `96.8%–100.0%` (most OOV subwords fall below the strict zero-drift acoustic gate `root_floor = 3.5` that worked on 8,237h `v2.0.1`).
