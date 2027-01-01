# Phase 6 — Gate 6A Independent Read-Only CPU-Only Audit (`REVIEW_6A.md`)

- **Audit Command:** `$env:CUDA_VISIBLE_DEVICES="-1"; .\.venv\Scripts\python.exe -m bemtevi.v2.phase6_6a_audit`
- **Audit Mode:** `read_only_cpu_only` (`cuda_available: false`)
- **Audit Artifact:** [`phase6/results_6a/audit_6a_cpu.json`](results_6a/audit_6a_cpu.json)
- **Overall Result:** **`PASS` (5 / 5 Pillars + Compact Size Check Passed)**

---

## Audit Pillar Verification

| Pillar | Scope Checked | Result | Key Verified Metrics |
|---|---|---|---|
| **Check 1 — Pre-Reg & Chronology** | SHA-256 of `phase6/gate6a_prereg.json` vs `phase6/gate6a_prereg.sha256` & git commit history | **PASS** | SHA-256 `4b7d4c629880fc0c80f629f2582a67ec2b44cfd5350c74b550dae2a6c7c28b14`; committed at `77bafdf` (`2026-12-31 14:47:00 -0300`), strictly preceding all `18` Gate 6A result files (earliest `2026-12-31T14:48:08`). |
| **Check 2 — Strict RFC-8259 JSON** | Every `.json` and `.json.gz` under `phase6/` parsed with `parse_constant` rejecting `NaN`/`Infinity` | **PASS** | `19 / 19` JSON/JSON.GZ files valid (`0` NaN/Infinity constants). |
| **Check 3 — Live CPU Math Audit** | Independent CPU execution of DCA, Polar Express, NorMuon, and fast batched TDT parity tests | **PASS** | DCA: `248/248` bit-identical shared tensors, `+142,120` params (`+0.99996%`), `0.0` pad leak, `9.5e-7` fold `k=125` diff. Polar Express vs NS-5: `2.739×` tighter (`512×512`), `8.615×` tighter (`640×256`), `1.529×` tighter (`κ=100`). NorMuon: post-norm row-RMS CV `0.0`, Frobenius rel diff `≤ 2.9e-7`. Fast TDT enc grad max diff `1.4e-7`. |
| **Check 4 — Track 6A.1 Recomputation** | Independent recomputation of ALL 10,000-resample paired cluster bootstraps (`seed=2026`, 447 clusters) from gzipped per-utterance files + VRAM check | **PASS** | **`144 / 144`** bootstraps matched with **`0.0`** max abs diff; max peak VRAM **`3,132.0 MiB`** (`< 3,200 MiB`); zero blind test access. |
| **Check 5 — Track 6A.2 Recomputation** | Strict `val_spk` tuning lock chronology + independent recomputation of ALL 10k paired cluster bootstraps on `cv_test_spk`, `fleurs_test_spk`, and pooled `1,209` blind noisy clips | **PASS** | `track6a2_val_lock.json` precedes blind summary (`alpha_lm=0.20, beta_ilm=0.20`); **`8 / 8`** bootstraps matched with **`0.0`** max abs diff; peak VRAM **`828.0 MiB`**; **`0.0%`** blank collapse. |
| **Compactness & Hygiene** | Total size of `phase6/results_6a/` + temporary checkpoint cleanup | **PASS** | `phase6/results_6a/` = **`2.317 MiB`** (`< 5.0 MB` limit); all temporary `.pt` checkpoints under `phase6/runs/gate6a/` removed post-audit. |

---

## Audited Verdicts Sign-Off

1. **`H6A.1b` (`6a_normuon_pe` — `NorMuon + Polar Express`): `PROMOTE`**
   - 2-seed pooled 3-split FP32 Norm WER vs `5w_v3_scratch`: **`-1.235 pp`** (`56.820% → 55.586%`, `p = 0.0004`)
   - 2-seed pooled 3-split Folded W4A8 Norm WER vs `5w_v3_scratch`: **`-0.970 pp`** (`59.563% → 58.593%`, `p = 0.0072`)
   - Zero inference overhead (`+0 B`, `83.4× RT` CPU).
2. **`H6A.1a` (`6a_dca` — Deep Cross-Layer Attention): `CONDITIONAL`**
   - Statistically significant Folded W4A8 gain (**`-0.837 pp`**, `p = 0.0164`, shrinking FP32→W4A8 quantization gap by `0.52 pp`) at `82.4× RT` CPU, but FP32 pooled gain (`-0.311 pp`, `p = 0.3848`) did not clear the pre-registered `-0.50 pp` / `p < 0.05` FP32 bar.
3. **Diagnostic 6A.1c (`6a_dca_loop` — Zero-Train Confidence-Gated Looping): `DROP`**
   - Untrained extra passes of `[L-2, L-1]` degraded pooled WER by **`+4.551 pp`** FP32 / **`+4.119 pp`** W4A8 (`p < 2e-4`) and added `+17.89 ms/clip`.
4. **`H6A.2` (`SUTA-LM` — Episodic `5C.2` TTA + `5.133 MiB` 4-gram LM + Zero-Encoder ILM): `PROMOTE`**
   - Pooled blind `1,209` noisy clips (`TTA + LM` vs `No-TTA + LM`): **`-0.335 pp`** (`10.322% → 9.988%`, CI `[-0.471, -0.203]`, **`p < 2e-4`**), **`0.0%` collapse**, **`92.8%` additivity retention**; clearly notes 4-gram LM + Zero-Encoder ILM was used because the Mac-trained `5p_ptbr_15m_100mtok` neural ONNX bundle is absent on local Windows.

### Audit Notes & Minor Post-Prereg Code Tweaks
- `src/bemtevi/v2/phase6_6a_normuon_pe.py`: `POLAR_EXPRESS_5_COEFFS` constants updated from 6-digit printed values to exact 16-digit float64 output of `compute_polar_express_coeffs(5, 0.002, 1.005)` (`diff = 6.49e-7 → 0.0`) before any training run.
- `src/bemtevi/v2/phase6_6a_verify.py`: switched NorMuon Frobenius norm check from absolute `1e-4` to relative `1e-5` (because skewed test tensor had `||O||_F ≈ 900`, where FP32 ULP is `~2e-4`; observed relative diff `≤ 2.9e-7`).
- Zero edits to `phase6/gate6a_prereg.json` after commit `77bafdf`.
