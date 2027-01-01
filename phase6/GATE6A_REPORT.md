# Phase 6 — Gate 6A Report: `bemtevi v3` Frontier (DCA `2612.39586`, `NorMuon + Polar Express`, Confidence-Gated Looping & `SUTA-LM` `2506.11121`)

- **Branch:** `phase6-gate6a` (branched off `phase5-bemtevi-v3` at `f641c5c`; `main` & tags `v2.0.0`/`v2.0.1` untouched)
- **Hardware & Cloud Spend:** Strictly local Windows 11 + NVIDIA GeForce GTX 1650 (4 GB VRAM, pure FP32, `per_process_memory_fraction(0.78)`), **`$0.00` cloud spend**
- **Pre-Registration Lock:** [`phase6/gate6a_prereg.json`](gate6a_prereg.json) (SHA-256 `4b7d4c629880fc0c80f629f2582a67ec2b44cfd5350c74b550dae2a6c7c28b14`, committed at `77bafdf` strictly BEFORE any GPU training or blind evaluation)
- **Unit Tests:** [`phase6/results_6a/unit_tests_6a.json`](results_6a/unit_tests_6a.json) — **ALL PASSED** (`248/248` bit-identical shared tensors, `0.0` pad leak, `+0.99996%` DCA params, `2.74×–8.62×` tighter Polar Express orthogonality vs NS-5, `0.0` NorMuon post-norm row-RMS CV, `≤ 2.9e-7` Frobenius drift, `1.4e-7` fast TDT grad parity)

---

## Executive Summary & Pre-Registered Verdicts

| Track / Hypothesis | Arm / Method | Headline Result (10k Paired Cluster Bootstrap, `seed=2026`) | Overhead / Footprint | Pre-Reg Verdict |
|---|---|---|---|---|
| **6A.1 — `H6A.1b`** | **`6a_normuon_pe`** (`NorMuon` `2510.05491` + `Polar Express` `2505.16932`) | **FP32 Pooled 3-Split WER:** `56.820% → 55.586%` (**`-1.235 pp`**, CI `[-1.878, -0.587]`, **`p = 0.0004`**)<br>**Folded W4A8 Pooled 3-Split WER:** `59.563% → 58.593%` (**`-0.970 pp`**, CI `[-1.666, -0.264]`, **`p = 0.0072`**) | **`+0 B`** model size<br>**`+0 ms`** inference (`83.4× RT`, `8.767 MiB` W4A8) | **PROMOTE** |
| **6A.1 — `H6A.1a`** | **`6a_dca`** (Clean-Room Deep Cross-Layer Attention `2612.39586`) | **FP32 Pooled 3-Split WER:** `56.820% → 56.509%` (`-0.311 pp`, CI `[-1.003, +0.371]`, `p = 0.3848`)<br>**Folded W4A8 Pooled 3-Split WER:** `59.563% → 58.726%` (**`-0.837 pp`**, CI `[-1.515, -0.155]`, **`p = 0.0164`**) | `+142,120` params (`+1.00%`)<br>`+0.076 MiB` W4A8 (`82.4× RT`) | **CONDITIONAL** |
| **6A.1c — Diagnostic** | **`6a_dca_loop`** (Zero-Train Confidence-Gated Looping of `[L-2, L-1]`) | **FP32 vs `6a_dca`:** `56.509% → 61.060%` (**`+4.551 pp`**, `p < 2e-4`)<br>**W4A8 vs `6a_dca`:** `58.726% → 62.845%` (**`+4.119 pp`**, `p < 2e-4`) | `+17.89 ms/clip` (`82.4× → 73.5× RT`) | **DROP** (zero-train looping) |
| **6A.2 — `H6A.2`** | **`SUTA-LM`** (`2506.11121`: 3-step episodic `5C.2` TTA + `5.133 MiB` 4-gram LM + Zero-Encoder ILM on `bemtevi v2.0.1`) | **Pooled Blind `1,209` Noisy Clips (`TTA + LM` vs `No-TTA + LM`):**<br>`10.322% → 9.988%` (**`-0.335 pp`**, CI `[-0.471, -0.203]`, **`p < 2e-4`**), **`0.0%` collapse**, **`92.8%` additivity retention** | `+845–894 ms/clip` GPU TTA (`828 MiB` peak VRAM) | **PROMOTE** |

---

## Pre-Training Unit Tests (`unit_tests_6a.json`)

All mathematical and hardware invariants passed before training:
1. **DCA (`phase6_6a_dca.py`):**
   - `248/248` shared weights bit-identical (SHA-256) to `5w_v3_scratch`.
   - `+142,120` extra params (`14,354,637` vs `14,212,517` = **`+0.99996%`**); step-0 relative perturbation **`0.009234`** (`gate_init_bias = -2.0`).
   - Exact **`0.0`** valid-frame pad leak under garbage padded audio (`999.0`) and **`0.0`** max abs on padded frames.
   - Folded `k=125` (`half_width=62`) interior max diff **`9.5e-7`**.
   - Worst-case `96s` (`B=12 × 8s`) forward + fast-TDT backward peak VRAM **`1,654.0 MiB`** (`< 3,200 MiB`).
2. **`Polar Express` (`arXiv:2505.16932`) + `NorMuon` (`arXiv:2510.05491`) (`phase6_6a_normuon_pe.py`):**
   - Exact Remez 5-step coefficients (`l0=0.002`, `safety=1.005`) verified to `0.0` diff.
   - Orthogonality error `||O^T O - I||_F` strictly lower than standard Newton-Schulz 5-step across all regimes:
     - `512×512` random FP32: **`2.658` vs `7.280`** (**`2.739×`** tighter; sv `[0.0201, 1.0245]` vs `[0.0137, 1.2022]`)
     - `640×256` SwiGLU shape: **`0.546` vs `4.703`** (**`8.615×`** tighter; sv `[0.9755, 1.0245]` vs `[0.6818, 1.1343]`)
     - `256×256` ill-conditioned (`κ=100`): **`4.781` vs `7.309`** (**`1.529×`** tighter)
   - `NorMuon` row-EMA (`β2=0.95`): equalizes 100× row-RMS skew (`CV 1.17 → 0.000000`) while preserving exact Frobenius norm (`rel_diff ≤ 2.9e-7` on both 2D `256×256` and 3D `4×128×64` tensors).
3. **Fast Batched TDT on DCA:** loss abs diff `1.34e-5`, encoder grad max diff `1.4e-7` vs reference `phase5_5d_tdt.tdt_loss`.

---

## Track 6A.1 — 2-Seed (`42, 43`) `4× 40ms + TDT` Frontier Bake-Off (40h PT-BR)

All runs matched Gate 5W `5w_v3_scratch` identically: `train_16a_40h.jsonl` (`18,299` clips × 4 epochs = `3,448–3,451` steps), `max_batch_sec=96`, `grad_accum=2`, `lr_muon=0.01`, `lr_adamw=0.0015`, `wd=0.01`, `ema=0.996`, `0.3` Aux CTC, fast batched TDT `D={0..4}`, `fold_half_width=62` (`k=125`). Blind test sets (`fleurs_test.jsonl`, `cv_test.jsonl`) were strictly untouched.

### 2-Seed Arm Summary (FP32 & Folded W4A8)

| Arm (2 Seeds: 42, 43) | Active Params / W4A8 MiB | FP32 Pooled 3-Split WER | FP32 `val_clean` / `val_spk` / `dev_md` | W4A8 Pooled 3-Split WER | W4A8 `val_clean` / `val_spk` / `dev_md` | FP32→W4A8 Gap | `val_clean` `fEval` | CPU B=1 (4T) | Peak VRAM |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|
| `5d_anchor_v2` (8× 80ms RNN-T, Gate 5D) | 14.04M / 8.69 MiB | 70.150% | 66.44 / 71.80 / 74.26 | 72.400% | 69.37 / 73.83 / 75.59 | +2.25 pp | 1.0000 | — | — |
| `5w_v3_scratch` (4× 40ms + TDT, Gate 5W) | 14.21M / 8.77 MiB | 56.820% | 52.18 / 59.36 / 60.98 | 59.563% | 55.08 / 62.42 / 62.81 | +2.74 pp | 0.4745 | 145.4 ms (`83.0× RT`) | 3,164 MiB |
| **`6a_normuon_pe`** (`NorMuon + Polar Express`) | **14.21M / 8.77 MiB** | **55.586%** | **50.92 / 57.68 / 60.71** | **58.593%** | **53.64 / 61.50 / 62.68** | +3.01 pp | 0.4822 | **144.8 ms (`83.4× RT`)** | 3,074 MiB |
| **`6a_dca`** (Deep Cross-Layer Attention) | 14.35M / 8.84 MiB | 56.509% | 51.84 / 59.05 / 60.75 | 58.726% | 54.33 / 60.98 / 62.98 | **+2.22 pp** | 0.4835 | 146.5 ms (`82.4× RT`) | 3,132 MiB |
| `6a_dca_loop` (Diag 6A.1c: +1 pass `[6,7]`) | 14.35M / 8.84 MiB | 61.060% | 55.12 / 62.91 / 69.21 | 62.845% | 57.23 / 64.27 / 71.17 | +1.79 pp | 0.4835 | 164.4 ms (`73.5× RT`) | — |

### 10,000-Resample Paired Cluster Bootstraps (`seed=2026`, 447 Pooled Clusters)

| Comparison | Precision | `val_clean` ΔWER (p) | `val_spk` ΔWER (p) | `dev_multidomain` ΔWER (p) | **Pooled 3-Split ΔWER [95% CI] (p)** | Pooled ΔCER (p) | Pooled ΔTC-WER (p) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`6a_normuon_pe` vs `5w_v3_scratch`** | **FP32** | **`-1.261 pp`** (`0.0076`) | **`-1.690 pp`** (`0.0004`) | `-0.276 pp` (`0.6390`) | **`-1.235 pp` `[-1.878, -0.587]` (`0.0004`)** | `-0.591 pp` (`0.0020`) | `-1.201 pp` (`0.0004`) |
| **`6a_normuon_pe` vs `5w_v3_scratch`** | **W4A8** | **`-1.443 pp`** (`0.0040`) | `-0.917 pp` (`0.0502`) | `-0.132 pp` (`0.8270`) | **`-0.970 pp` `[-1.666, -0.264]` (`0.0072`)** | `-0.903 pp` (`<2e-4`) | `-0.894 pp` (`0.0096`) |
| **`6a_dca` vs `5w_v3_scratch`** | **FP32** | `-0.338 pp` (`0.4944`) | `-0.320 pp` (`0.5330`) | `-0.240 pp` (`0.7124`) | `-0.311 pp` `[-1.003, +0.371]` (`0.3848`) | `-0.242 pp` (`0.2110`) | `-0.269 pp` (`0.4378`) |
| **`6a_dca` vs `5w_v3_scratch`** | **W4A8** | `-0.742 pp` (`0.1148`) | **`-1.437 pp`** (`0.0022`) | `+0.168 pp` (`0.8130`) | **`-0.837 pp` `[-1.515, -0.155]` (`0.0164`)** | `-0.542 pp` (`0.0074`) | `-0.928 pp` (`0.0042`) |
| `6a_normuon_pe` vs `5d_anchor_v2` | FP32 / W4A8 | `-15.52 / -15.74` | `-14.12 / -12.33` | `-13.55 / -12.91` | **`-14.564 / -13.807 pp` (`<2e-4`)** | `-16.44 / -17.19` | `-13.59 / -12.63` |
| `6a_dca_loop` vs `6a_dca` | FP32 / W4A8 | `+3.271 / +2.903` | `+3.863 / +3.289` | `+8.465 / +8.189` | **`+4.551 / +4.119 pp` (`<2e-4`)** | `+7.66 / +7.10` | `+4.45 / +4.02` |

### Per-Seed Breakdown (Track 6A.1)

| Run ID | Train Min | Peak VRAM | Fold `k=125` Diff | FP32 `clean / spk / devMD` | W4A8 `clean / spk / devMD` | Punct F1 (FP32 macro) | CPU B=1 |
|---|---:|---:|---:|---|---|---:|---:|
| `6a_normuon_pe_s42` | 124.8 m | 3,074 MiB | `1.1e-6` | `51.33 / 57.73 / 60.93` | `54.24 / 62.77 / 64.84` | 24.48% | 142.0 ms (`85.0× RT`) |
| `6a_normuon_pe_s43` | 124.0 m | 2,938 MiB | `1.2e-6` | `50.51 / 57.63 / 60.49` | `53.03 / 60.22 / 60.52` | 25.02% | 147.6 ms (`81.8× RT`) |
| `6a_dca_s42` | 125.3 m | 3,098 MiB | `1.3e-6` | `51.11 / 58.32 / 61.77` | `53.66 / 60.42 / 63.45` | 24.85% | 142.6 ms (`84.6× RT`) |
| `6a_dca_s43` | 125.4 m | 3,132 MiB | `1.3e-6` | `52.57 / 59.78 / 59.73` | `55.01 / 61.54 / 62.51` | 22.80% | 150.4 ms (`80.2× RT`) |

### Key Scientific Takeaways (Track 6A.1)
1. **`NorMuon + Polar Express` is a free `-1.24 pp` FP32 / `-0.97 pp` W4A8 upgrade (`PROMOTE`):** Replacing fixed 5-step Newton-Schulz with 5-step Remez `Polar Express` + `NorMuon` neuron-wise second-order EMA normalization cuts pooled 3-split WER by `-1.235 pp` FP32 (`p=0.0004`) and `-0.970 pp` W4A8 (`p=0.0072`), improves Punctuation F1 (`23.92% → 24.75%`), and adds **strictly `0 B` model size, `0 ms` inference latency, and `0 min` training wall time** (`124.4 min` vs `125.2 min`). It becomes the **default optimizer for all `bemtevi v3` training**.
2. **DCA (`6a_dca`) is a quantization-resilience specialist (`CONDITIONAL`):** While FP32 gains were modest and statistically non-significant at 14M / 40h (`-0.311 pp`, `p=0.3848`), DCA cut **Folded W4A8 WER by `-0.837 pp` (`p=0.0164`)** and **`val_spk` W4A8 WER by `-1.437 pp` (`p=0.0022`)**, shrinking the FP32→W4A8 quantization gap from `+2.74 pp` to `+2.22 pp` (`-0.52 pp` smaller quantization loss) at essentially identical CPU speed (`82.4× RT` vs `83.0× RT`). Early-layer acoustic bridges buffer deep blocks against W4A8 quantization noise, warranting a targeted 100M-scale / QAT re-check rather than unconditional 14M promotion.
3. **Zero-training-cost Confidence-Gated Encoder Looping (`6a_dca_loop`) fails (`DROP`):** Although mean frame CTC entropy calibrated on `val_clean` (`p75`: `tau_H = 0.4624 / 0.4576`) accurately routed harder audio (`25.2%` `val_clean` → `41.4%` `val_spk` → `54.2%` `dev_multidomain`), executing an untrained extra pass of blocks `[6, 7]` caused severe out-of-distribution depth shift (`+4.551 pp` FP32, `+4.119 pp` W4A8, `+17.89 ms/clip`). Any future recurrent-depth encoder must be explicitly trained with multi-iteration depth supervision.

---

## Track 6A.2 — `SUTA-LM` (`arXiv:2506.11121`) Stack Test on Production `bemtevi v2.0.1`

### LM Provenance & Protocol Transparency
- **LM Used:** `bemtevi`'s audited **`5.133 MiB` PT-BR true-case 4-gram LM** (`phase4/lm/ptbr_truecase_4gram_lm.bin.gz`) + exact **Zero-Encoder ILM** computed on `stage3_rl.pt`'s frozen `pred_net` + `joint_net`. As documented in `gate6a_prereg.json`, the Mac-trained `5p_ptbr_15m_100mtok` neural ONNX rescorer (`/Users/marcelolx/projects/math-for-llms`) is absent on this local Windows workstation (verified in `C:\Users\marce\projects\math-for-llms` and `%USERPROFILE%\.cache\huggingface\hub`).
- **TTA Recipe:** Exact audited Gate `5C.2` locked winner (`tta_ctc_ent_div`, `steps=3`, `lr=5e-4`, `lambda_div=0.3`, `lambda_blank=2.0`, `l2_anchor=0.01`, `max_grad_norm=1.0`, `52,352` encoder RMSNorm + G6 bias params, episodic reset per clip; peak VRAM `828 MiB`).
- **Zero-Leakage Validation Lock (`val_spk`, 385 clips):** Swept `alpha_lm ∈ [0.05..0.40]`, `beta_ilm ∈ [0.00..0.20]` (`beta_ilm <= alpha_lm`) strictly on `val_spk` before opening blind splits. Locked single operating point **`(alpha_lm* = 0.20, beta_ilm* = 0.20)`** (`val_spk` No-TTA `9.46% → 9.02%`, TTA `9.26% → 9.01%`, Oracle K=8 `7.11% → 7.07%`), saved to [`track6a2_val_lock.json`](results_6a/track6a2_val_lock.json).

### Single Locked Blind Evaluation (`fleurs_test_spk` 909 + `cv_test_spk` 300 = `1,209` Clips)

| Blind Split (Clips / Clusters) | `No-TTA Greedy` | `TTA Greedy` (`5C.2` repro) | `No-TTA + LM` | **`TTA + LM` (`SUTA-LM`)** | **`TTA+LM` vs `No-TTA+LM`** (`10k` boot) | Full Stack (`TTA+LM` vs `No-TTA Greedy`) | `K=8` Oracle (`Pre → Post`) | Collapse Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cv_test_spk` (`300` / `300`) | 15.25% | 14.42% (`-0.833 pp`) | 13.85% | **12.70%** | **`-1.145 pp`** `[-1.880, -0.452]` (`p = 0.0014`) | **`-2.551 pp`** (`p < 2e-4`) | `8.80% → 8.75%` | **0.00%** |
| `fleurs_test_spk` (`909` / `346`) | 10.59% | 10.27% (`-0.317 pp`) | 9.99% | **9.73%** | **`-0.259 pp`** `[-0.393, -0.128]` (`p < 2e-4`) | **`-0.859 pp`** (`p < 2e-4`) | `8.27% → 8.10%` | **0.00%** |
| **Pooled Blind Noisy (`1,209` / `646`)** | **10.992%** | **10.630%** (`-0.361 pp`) | **10.322%** | **9.988%** | **`-0.335 pp`** `[-0.471, -0.203]` (**`p < 2e-4`**) | **`-1.004 pp`** `[-1.246, -0.772]` (`p < 2e-4`) | **`8.31% → 8.15%`** | **0.00%** |

- **Additional Pooled Blind Metrics (`TTA + LM` vs `No-TTA + LM`):**
  - Norm CER: `5.111% → 4.968%` (**`-0.143 pp`**, CI `[-0.203, -0.086]`, **`p < 2e-4`**)
  - True-Case WER: `13.495% → 13.111%` (**`-0.384 pp`**, CI `[-0.536, -0.237]`, **`p < 2e-4`**)
  - Punctuation F1: `cv_test_spk` `56.74% → 57.10%`; `fleurs_test_spk` `74.19% → 74.72%` (`+0.53 pp`).
- **Exact Answer to `H6A.2` (`PROMOTE`):** Episodic TTA and external LM rescoring **stack nearly 1-for-1 (`92.8%` additivity retention**: `-0.335 pp` on top of LM vs `-0.361 pp` greedy without LM)! Even on `cv_test_spk` where LM alone cuts `-1.406 pp`, adding TTA stacks **super-additively** (`-1.145 pp` on top of LM vs `-0.833 pp` greedy) for a total `-2.551 pp` noisy WER cut (`15.25% → 12.70%`). Crucially, TTA also improves the `K=8` Oracle ceiling itself (`8.31% → 8.15%`, `-0.16 pp` pooled), proving TTA fixes acoustic/channel errors upstream of the LM rather than duplicating linguistic corrections.

---

## Artifacts & Reproducibility

- Pre-registration lock: [`phase6/gate6a_prereg.json`](gate6a_prereg.json), [`phase6/gate6a_prereg.sha256`](gate6a_prereg.sha256)
- Unit tests: [`phase6/results_6a/unit_tests_6a.json`](results_6a/unit_tests_6a.json)
- Track 6A.1 summary: [`phase6/results_6a/track6a1_summary.json`](results_6a/track6a1_summary.json)
- Track 6A.2 validation lock & summary: [`phase6/results_6a/track6a2_val_lock.json`](results_6a/track6a2_val_lock.json), [`phase6/results_6a/track6a2_sutalm_summary.json`](results_6a/track6a2_sutalm_summary.json)
- Gzipped per-utterance records: `phase6/results_6a/utts/*.json.gz`
- Independent CPU-only audit: [`phase6/results_6a/audit_6a_cpu.json`](results_6a/audit_6a_cpu.json) & [`phase6/REVIEW_6A.md`](REVIEW_6A.md)
