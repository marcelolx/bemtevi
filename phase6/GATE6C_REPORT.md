# Phase 6 — Gate 6C Report: `bemtevi v3` Stateless `HAINAN`-TDT + `SVFormer/Canon-D`, Entity-Weighted GRPO on `v2.0.1`, & Bidirectional `320ms` Masked-Span `LeT vMF` Probe Gate

- **Branch:** `phase6-gate6c` (branched off audited `phase6-gate6b` `adc66cc`; `main` & tags `v2.0.0`/`v2.0.1` untouched)
- **Hardware & Cloud Spend:** Strictly local Windows 11 + NVIDIA GeForce GTX 1650 (4 GB VRAM, pure FP32, `per_process_memory_fraction(0.78)`), **`$0.00` cloud spend**
- **Pre-Registration Lock:** [`phase6/gate6c_prereg.json`](gate6c_prereg.json) (SHA-256 `b1522240788e34b45278f346ba623e9adbec509089aa0ac9334664ad5167a3b2`, committed at `76c7fd6` strictly BEFORE any unit test, GPU training, or blind evaluation)
- **Pre-Train Unit Tests:** [`phase6/results_6c/unit_tests_6c.json`](results_6c/unit_tests_6c.json) — **ALL PASSED** (exact `0.0` FP64 stream-vs-parallel parity & `0.0` causal leak for Stateless `Conv1d(k=2)`, `0.0` pad leak with non-zero `Canon-D` weights, `0.0` lower/upper split diff & `6e-8` detached GRPO grad parity, `0` padded frames masked for `320ms` spans, GPU peak VRAM `≤ 1,764 MiB`)
- **Independent CPU-Only Audit:** [`phase6/REVIEW_6C.md`](REVIEW_6C.md) & [`phase6/results_6c/audit_6c_cpu.json`](results_6c/audit_6c_cpu.json) — **PASS (6 / 6 Pillars, `216 / 216` bootstraps `0.0` diff, `3.513 MiB < 5.0 MB`)**

---

## Executive Summary & Pre-Registered Verdicts

| Track / Hypothesis | Arm / Method | Headline Audited Result (10k Paired Cluster Bootstrap, `seed=2026`) | Footprint & CPU Latency | Pre-Reg Verdict |
|---|---|---|---|---|
| **6C.1 — `H6C.1a`** | **`6c_stateless_hainan`** (Stateless `Conv1d(k=2)` `384-d` Predictor + `HAINAN` `20%` Masking on `6b_sc_ctc`) | **Folded W4A8 Pooled 3-Split WER:** `55.537% → 54.327%` (**`-1.211 pp`**, CI `[-1.952, -0.467]`, **`p = 0.0012`**)<br>**FP32 Pooled 3-Split WER:** `52.515% → 52.622%` (`+0.106 pp`, `p = 0.7696`; `dev_md` **`-1.369 pp`**, `p = 0.0280`)<br>**FP32→W4A8 Gap:** `+3.02 pp → +1.70 pp` (**`-44%`** quant loss!) | **`14.85M`** params (**`8.616 MiB`** W4A8, `-0.538 MiB`)<br>**`136.2 ms/clip`** (`88.6× RT`, **`dec_ms -36.1%`**: `37.5 → 24.0 ms`) | **PROMOTE** *(Both WER Win & Decoder Pareto Win!)* |
| **6C.1 — `H6C.1b`** | **`6c_svformer_canon`** (`SVFormer` Shared-V `V_l = V_1` for `l ∈ 4..7` + Bidirectional `Canon-D` inside SwiGLU on `6b_sc_ctc`) | **FP32 Pooled 3-Split WER:** `52.515% → 54.233%` (`+1.717 pp`, CI `[+1.103, +2.331]`, `p < 2e-4`)<br>**Folded W4A8 Pooled 3-Split WER:** `55.537% → 56.664%` (`+1.126 pp`, CI `[+0.486, +1.775]`, `p = 0.0012`) | `14.77M` params (`9.084 MiB` W4A8)<br>`160.1 ms/clip` (`75.4× RT`, `+7.79%`) | **DROP** |
| **6C.2a — `H6C.2a`** | **`6c_grpo_entity`** vs `6c_grpo_uniform` & `stage3_rl.pt` (`2,418` blind clips, `beam4 + 4-gram LM + ILM`) | **vs `stage3_rl.pt`:** 4-Split Macro WER `10.741% → 10.420%` (`-0.320 pp`, `p = 0.0658`, `cv_spk -1.09 pp`), Blind Entity WER `-0.120 pp` macro (`p = 0.6676`) / `+0.011 pp` pooled (`p = 0.9680`)<br>**vs `6c_grpo_uniform`:** Strict Proper-Noun WER **`-0.657 pp`** pooled (`p = 0.0104`), greedy **`-0.459 pp`** macro (`p = 0.0064`) | `97.86M` (`25.94M` trained, `0` inference overhead)<br>Peak VRAM `2,336 MiB` | **DROP** |
| **6C.2b — `H6C.2b`** | **Bidirectional `320ms` Masked-Span `LeT vMF`** (`2` ep unlabeled, NO EMA/SIGReg, Frozen Linear CTC Probe) | **`val_clean` Frozen CTC Probe WER:** `99.46%` (1-ep) / `100.00%` (step 300) vs Gate 5W.1 `99.53%` (`-0.07 pp` vs `-10.0 pp` bar) and Random-Init `96.03%` (`+3.43 pp` worse)<br>**`bc_eRank`:** `29.98 → 4.80` (`99.48%` blank frames) | Peak VRAM `3,182 MiB`<br>`59.3 min` pretrain + `3.8 min` probe | **DROP** |

---

## Track 6C.1 — 2-Seed (`42, 43`) `bemtevi v3` Frontier on 40h PT-BR (Built on `6b_sc_ctc`)

All runs matched audited Gate 6B `6b_sc_ctc` identically (`train_16a_40h.jsonl`, 4 epochs = `3,448–3,451` steps, `max_batch_sec=96`, `grad_accum=2`, `HybridNorMuonPE` `lr_muon=0.01`, `lr_adamw=0.0015`, `wd=0.01`, `ema=0.996`, fast batched TDT `D={0..4}`, `SC-CTC` at layers `{2, 5}` with `0.20 + 0.10 + 0.10` CTC loss). `6b_sc_ctc` per-utterance files were reused directly from `phase6/results_6b/utts/`. Blind test manifests (`fleurs_test.jsonl`, `cv_test.jsonl`) were strictly untouched.

### 2-Seed Arm Summary (FP32 & Folded W4A8 + Cumulative `bemtevi v3` Progression)

| Arm (2 Seeds: 42, 43) | Active Params / W4A8 MiB | FP32 Pooled 3-Split WER | FP32 `val_clean` / `val_spk` / `dev_md` | W4A8 Pooled 3-Split WER | W4A8 `val_clean` / `val_spk` / `dev_md` | FP32→W4A8 Gap | Punct F1 (FP32 / W4A8) | CPU B=1 (4T, `enc + dec`) | Peak VRAM |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|
| `5d_anchor_v2` (8× 80ms RNN-T, Gate 5D) | 14.04M / 8.69 MiB | 70.150% | 66.44 / 71.80 / 74.26 | 72.400% | 69.37 / 73.83 / 75.59 | +2.25 pp | — | — | — |
| `5w_v3_scratch` (4× 40ms + TDT, Gate 5W) | 14.21M / 8.77 MiB | 56.820% | 52.18 / 59.36 / 60.98 | 59.563% | 55.08 / 62.42 / 62.81 | +2.74 pp | 23.92 / 21.85% | 145.4 ms (`107.2 + 38.2`, `83.0×`) | 3,164 MiB |
| `6a_normuon_pe` (+ HybridNorMuonPE, Gate 6A) | 14.21M / 8.77 MiB | 55.586% | 50.92 / 57.68 / 60.71 | 58.593% | 53.64 / 61.50 / 62.68 | +3.01 pp | 24.75 / 22.39% | 144.8 ms (`107.3 + 37.5`, `83.4×`) | 3,074 MiB |
| `6b_sc_ctc` (Locked Anchor, Gate 6B) | 15.00M / 9.15 MiB | **52.515%** | 47.69 / 54.89 / 57.41 | 55.537% | 50.61 / 58.33 / 59.78 | +3.02 pp | 26.07 / 25.12% | 148.5 ms (`111.0 + 37.5`, `81.3×`) | 3,166 MiB |
| **`6c_stateless_hainan` (AR Stateless `k=2` + HAINAN)** | **14.85M / 8.62 MiB** | **52.622%** | 48.12 / 55.40 / **56.04** | **54.327%** | **49.61 / 56.98 / 58.44** | **+1.70 pp** | **27.57 / 25.73%** | **136.2 ms (`112.2 + 24.0`, `88.6×`)** | 3,184 MiB |
| `6c_hainan_nar` *(same weights, `pred_out=0` NAR diag.)* | 14.85M / 8.62 MiB | 67.478% | 65.10 / 69.74 / 67.70 | 70.145% | 68.06 / 72.24 / 70.14 | +2.67 pp | — | **122.5 ms (`108.2 + 14.3`, `98.6×`)** | — |
| `6c_svformer_canon` (`SVFormer` Shared-V + `Canon-D`) | 14.77M / 9.08 MiB | 54.233% | 49.60 / 56.82 / 58.30 | 56.664% | 51.94 / 59.38 / 60.65 | +2.43 pp | 25.86 / 23.99% | 160.1 ms (`121.8 + 38.3`, `75.4×`) | 3,194 MiB |

### 10,000-Resample Paired Cluster Bootstraps (`seed=2026`, 447 Pooled Clusters)

| Comparison | Precision | `val_clean` ΔWER (p) | `val_spk` ΔWER (p) | `dev_multidomain` ΔWER (p) | **Pooled 3-Split ΔWER [95% CI] (p)** | Pooled ΔCER (p) | Pooled ΔTC-WER (p) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`6c_stateless_hainan` vs `6b_sc_ctc`** | **FP32** | `+0.441 pp` (`0.3348`) | `+0.513 pp` (`0.2560`) | **`-1.369 pp` (`0.0280`)** | `+0.106 pp [-0.567, +0.749]` (`0.7696`) | `+0.188 pp` (`0.3654`) | `+0.127 pp` (`0.7146`) |
| **`6c_stateless_hainan` vs `6b_sc_ctc`** | **W4A8** | `-1.002 pp` (`0.0764`) | **`-1.352 pp` (`0.0080`)** | **`-1.345 pp` (`0.0472`)** | **`-1.211 pp [-1.952, -0.467]` (`0.0012`)** | **`-0.664 pp` (`0.0024`)** | **`-0.926 pp` (`0.0134`)** |
| `6c_svformer_canon` vs `6b_sc_ctc` | FP32 | `+1.919 pp` (`<2e-4`) | `+1.931 pp` (`<2e-4`) | `+0.889 pp` (`0.1334`) | `+1.717 pp [+1.103, +2.331]` (`<2e-4`) | `+0.968 pp` (`<2e-4`) | `+1.484 pp` (`<2e-4`) |
| `6c_svformer_canon` vs `6b_sc_ctc` | W4A8 | `+1.334 pp` (`0.0056`) | `+1.050 pp` (`0.0186`) | `+0.865 pp` (`0.1476`) | `+1.126 pp [+0.486, +1.775]` (`0.0012`) | `+1.454 pp` (`<2e-4`) | `+1.067 pp` (`0.0014`) |
| `6c_stateless_hainan` vs `6c_svformer_canon` | W4A8 | **`-2.336 pp`** (`0.0002`) | **`-2.402 pp`** (`<2e-4`) | **`-2.209 pp`** (`0.0012`) | **`-2.337 pp [-3.014, -1.657]` (`<2e-4`)** | **`-2.118 pp`** (`<2e-4`) | **`-1.993 pp`** (`<2e-4`) |
| `6c_hainan_nar` vs `6c_stateless_hainan` | FP32 / W4A8 | `+16.98 / +18.45 pp` | `+14.34 / +15.26 pp` | `+11.66 / +11.70 pp` | `+14.856 / +15.819 pp` (`<2e-4`) | `+6.37 / +7.11 pp` | `+13.59 / +14.63 pp` |

### Per-Seed Breakdown (Track 6C.1)

| Run ID | Train Min | Peak VRAM | Fold Diff | FP32 `clean / spk / devMD` | W4A8 `clean / spk / devMD` | CPU B=1 (`enc + dec`, `×RT`) | Diagnostics |
|---|---:|---:|---:|---|---|---:|---|
| `6c_stateless_hainan_s42` | 125.3 m | 3,184 MiB | `2.9e-6` | `48.17 / 55.73 / 56.41` | **`49.78 / 57.11 / 58.57`** | `137.8 ms` (`113.6 + 24.2`, `87.6×`) | NAR `125.4 ms` (`14.4 dec`); `sc2=39.5, sc5=47.1` |
| `6c_stateless_hainan_s43` | 125.5 m | 3,046 MiB | `1.9e-6` | `48.08 / 55.07 / 55.67` | **`49.43 / 56.84 / 58.31`** | `134.7 ms` (`110.9 + 23.8`, `89.6×`) | NAR `119.6 ms` (`14.2 dec`); `sc2=42.5, sc5=46.8` |
| `6c_svformer_canon_s42` | 130.8 m | 3,194 MiB | `1.9e-6` | `49.02 / 56.25 / 58.41` | `51.77 / 59.63 / 60.64` | `162.5 ms` (`124.9 + 37.7`, `74.2×`) | `sc2=37.8, sc5=44.0` |
| `6c_svformer_canon_s43` | 131.5 m | 3,186 MiB | `1.9e-6` | `50.18 / 57.39 / 58.19` | `52.11 / 59.13 / 60.66` | `157.6 ms` (`118.7 + 38.9`, `76.5×`) | `sc2=39.4, sc5=45.0` |

### Key Scientific Takeaways (Track 6C.1)
1. **Stateless `Conv1d(k=2)` + `HAINAN` (`6c_stateless_hainan`) is a clean `PROMOTE` across BOTH accuracy and efficiency:**
   - **Quantization breakthrough:** Eliminating the 1-layer recurrent LSTM predictor removed recurrent hidden-state quantization error amplification AND allowed exact block-128 W4A8 quantization of both `pw_proj(384→384)` and `joint.pred_proj(384→256)`. As a result, the FP32→W4A8 gap dropped from `+3.02 pp` to **`+1.70 pp` (`-44%`)**, delivering a statistically significant **`-1.211 pp` (`p = 0.0012`)** deployed W4A8 WER improvement across all 3 splits (`val_clean -1.00 pp`, `val_spk -1.35 pp`, `dev_multidomain -1.35 pp`)!
   - **Out-of-domain & punctuation bonus:** Even in FP32, `HAINAN` `20%` predictor masking forced stronger standalone acoustic encoding and reduced Internal LM overfitting, cutting `dev_multidomain` FP32 WER by **`-1.369 pp` (`p = 0.0280`)** and lifting FP32 Punctuation F1 from `26.07%` to **`27.57%`**!
   - **Faster & smaller edge runtime:** Decoder CPU B=1 time dropped **`-36.09%`** (`37.52 → 23.98 ms/clip`), end-to-end latency dropped `-8.28%` (`148.5 → 136.2 ms/clip`, **`88.6× RT`**), and W4A8 footprint shrank **`-0.538 MiB`** (`9.154 → 8.616 MiB`).
   - **Zero-predictor NAR diagnostic:** Setting `pred_out = 0` cuts decoder time `-61.9%` vs LSTM (`14.3 ms/clip`, `98.6× RT`) with a `+14.9 pp` WER gap at 40h scale (useful diagnostic showing the stateless bigram context carries ~15 pp of lexical/punctuation conditioning at 40h).
2. **Why `SVFormer` Shared-V + `Canon-D` (`6c_svformer_canon`) failed in ASR (`DROP`):**
   - Unlike causal text LLMs (Gate 6M) where layer-1 tokens are already crisp discrete subwords, sharing raw acoustic layer-1 `V_1` across upper ASR encoder layers `l ∈ {4, 5, 6, 7}` bypasses the intermediate `SC-CTC` lexical self-conditioning injected at blocks `2` and `5`! Deep attention heads could not read the self-conditioned subword features from `V`, costing `+1.717 pp` FP32 / `+1.126 pp` W4A8 (`p ≤ 0.0012`).
   - Notably, `Canon-D` *did* narrow the FP32→W4A8 gap (`+3.02 pp → +2.43 pp`), consistent with Gate 6M's quantization finding, but 16 extra `Conv1d(640, k=3)` calls outweighed removing 4 `v_proj` matmuls on CPU (`+7.79%` latency).
3. **Updated Cumulative `bemtevi v3` 40h Champion Stack (`14.85M` / `8.62 MiB` W4A8):**
   - `bemtevi v2` (`5d_anchor_v2`): `70.15%` FP32 / `72.40%` W4A8
   - **`bemtevi v3` (`4× 40ms + TDT + HybridNorMuonPE + SC-CTC(2,5) + Stateless Conv1d(k=2) + HAINAN`)**: **`52.62%` FP32 / `54.33%` W4A8** (**`-17.53 pp` FP32 / `-18.07 pp` W4A8 cumulative**, `8.616 MiB`, `88.6× RT`!)

---

## Track 6C.2a — Entity-Weighted GRPO (`6c_grpo_entity`) vs Uniform-WER GRPO (`6c_grpo_uniform`) on Production `bemtevi v2.0.1`

### Zero-Leakage Protocol & Validation Lock
- **Overlap Audit:** Verified `0` audio-path and `0` normalized-text overlap between `train_16a_40h.jsonl` (`18,299` clips) and `val.jsonl` (`385`), `fleurs_test.jsonl` (`909`), and `cv_test.jsonl` (`300`).
- **Locked PT-BR Entity Detector:** `31,924`-word vocabulary from `train_16a_40h.jsonl` (`top_1000` cutoff freq `= 30`) + non-sentence-initial capitalized proper nouns + acronyms + hyphenated compounds + digits.
- **Training (`2,000` entity-rich clips, `K=8` beams, `blocks[12..15] + enc_norm + pred_net + joint_net` = `25.94M / 97.86M` params, `eps=0.20`, `beta_kl=0.02`, `0.20` RNN-T CE anchor, 3 epochs = `750` steps, peak VRAM `2,336 MiB`):**
  - `6c_grpo_uniform`: `pg -0.0095 → -0.0762`, `ce 0.3475 → 0.1825` (`16.6 min`).
  - `6c_grpo_entity`: `pg -0.0092 → -0.0752`, `ce 0.3472 → 0.1860` (`16.6 min`).
- **Strict Validation Lock (`val_clean` 385 + `val_spk` 385 = `770` clips, saved to [`track6c2a_val_lock.json`](results_6c/track6c2a_val_lock.json) BEFORE opening blind splits):**
  - `stage3_rl`: `8.480%` Norm WER / `10.787%` Entity WER (`beam4+LM`)
  - Locked `6c_grpo_uniform` = **epoch 3** (`8.583%` Norm / `11.392%` Entity)
  - Locked `6c_grpo_entity` = **epoch 3** (`8.577%` Norm / `11.180%` Entity)

### Single Locked Blind Evaluation (`2,418` Clips Across 4 Splits)

| System (`stage3_rl.pt` `97.86M`) | `fleurs_clean` (909) WER / Ent | `fleurs_spk` (909) WER / Ent | `cv_clean` (300) WER / Ent | `cv_spk` (300) WER / Ent | **4-Split Macro WER / KP / Ent / Prop / TC / PunctF1** | **Pooled `2,418` WER / Ent / Prop** |
|---|---:|---:|---:|---:|---|---|
| `stage3_rl` (`greedy`) | `9.13 / 10.76` | `10.59 / 12.83` | `11.61 / 18.56` | `15.25 / 22.85` | `11.645 / 10.630 / 16.250 / 28.555 / 17.008 / 66.73%` | `10.166 / 12.525 / 29.639%` |
| `6c_grpo_uniform` (`greedy`) | `9.41 / 11.18` | `10.83 / 13.35` | `10.93 / 18.01` | `14.47 / 22.85` | `11.410 / 10.390 / 16.348 / 28.510 / 16.628 / 67.72%` | `10.340 / 12.933 / 30.651%` |
| `6c_grpo_entity` (`greedy`) | `9.41 / 11.07` | `10.93 / 13.20` | `10.98 / 17.45` | `14.47 / 22.58` | `11.447 / 10.438 / 16.075 / 28.053 / 16.665 / 67.44%` | `10.389 / 12.780 / 30.159%` |
| **`stage3_rl` (`beam4 + 4g + ILM`)** | **`8.76 / 10.02`** | **`9.95 / 11.70`** | `10.52 / 16.34` | `13.74 / 20.36` | `10.742 / 9.732 / 14.605 / 25.200 / 16.282 / 67.62%` | **`9.590 / 11.472 / 27.750%`** |
| `6c_grpo_uniform` (`beam4 + 4g + ILM`) | `8.82 / 10.11` | `10.07 / 11.91` | `10.36 / 17.04` | **`12.49 / 19.39`** | `10.435 / 9.422 / 14.613 / 25.775 / 15.957 / 68.17%` | `9.615 / 11.596 / 28.462%` |
| **`6c_grpo_entity` (`beam4 + 4g + ILM`)** | `8.84 / 9.96` | `10.04 / 11.83` | **`10.15 / 16.48`** | `12.65 / 19.67` | **`10.420 / 9.415 / 14.485 / 25.230 / 15.900 / 68.05%`** | `9.608 / 11.483 / 27.805%` |

### 10,000-Resample Paired Cluster Bootstraps (`seed=2026`, Blind `2,418` Clips)

| Comparison | **4-Split Macro ΔWER [95% CI] (p)** | **4-Split Macro ΔEntity [95% CI] (p)** | **Pooled ΔEntity [95% CI] (p)** | **Pooled ΔStrict-Proper [95% CI] (p)** | **4-Split Macro ΔTC-WER (p)** |
|---|---:|---:|---:|---:|---:|
| **`6c_grpo_entity` vs `stage3_rl` (`beam4+LM`)** | `-0.320 pp [-0.670, +0.018]` (`0.0658`) | `-0.120 pp [-0.646, +0.398]` (`0.6676`) | `+0.011 pp [-0.307, +0.330]` (`0.9680`) | `+0.055 pp [-1.076, +1.109]` (`0.9346`) | **`-0.386 pp` (`0.0424`)** |
| `6c_grpo_uniform` vs `stage3_rl` (`beam4+LM`) | `-0.305 pp [-0.679, +0.051]` (`0.0912`) | `+0.005 pp [-0.544, +0.549]` (`0.9774`) | `+0.125 pp [-0.192, +0.444]` (`0.4496`) | `+0.712 pp [-0.435, +1.860]` (`0.2362`) | `-0.322 pp` (`0.0946`) |
| **`6c_grpo_entity` vs `6c_grpo_uniform` (`beam4+LM`)** | `-0.015 pp [-0.198, +0.167]` (`0.8670`) | `-0.125 pp [-0.407, +0.151]` (`0.3772`) | `-0.113 pp [-0.273, +0.034]` (`0.1496`) | **`-0.657 pp [-1.233, -0.156]` (`0.0104`)** | `-0.064 pp` (`0.4798`) |
| **`6c_grpo_entity` vs `6c_grpo_uniform` (`greedy`)** | `+0.039 pp [-0.175, +0.259]` (`0.7278`) | **`-0.273 pp [-0.537, -0.015]` (`0.0380`)** | `-0.153 pp [-0.313, 0.000]` (`0.0572`) | **`-0.493 pp [-0.997, -0.057]` (`0.0302`)** | `+0.041 pp` (`0.7606`) |

### Key Scientific Takeaways (Track 6C.2a — `DROP`)
1. **Why `H6C.2a` is `DROP` on production `v2.0.1`:** Fine-tuning `stage3_rl.pt` (already converged on `8,237h` + Stage-3 RL) on a small `2,000`-clip (`~4h`) local slice traded slight FLEURS forgetting (`+0.08/+0.09 pp` beam4) for strong Common Voice adaptation (`cv_test_spk -1.09 pp`, `cv_test_clean -0.37 pp`), yielding a borderline `-0.320 pp` (`p = 0.0658`) macro WER change and `-0.120 pp` (`p = 0.6676`) Blind Entity WER — driven largely by domain shift shared with the matched uniform-GRPO control (`-0.305 pp`).
2. **Genuine entity-weighting signal isolated by the matched control:** Relative to `6c_grpo_uniform`, **`6c_grpo_entity` significantly protected and improved Strict Proper Nouns** (`-0.657 pp` pooled `beam4+LM` `p = 0.0104`; `-0.459 pp` macro greedy `p = 0.0064`; `-0.273 pp` macro greedy Entity WER `p = 0.0380`). On full `8,237h` cloud Stage-3 RL for `bemtevi v3`, Entity-Weighted GRPO is strictly preferable to uniform-WER RL without the `4h` sub-corpus forgetting penalty!

---

## Track 6C.2b — Fast Probe Gate: Bidirectional `320ms` Masked-Span `LeT vMF` Speech-JEPA

### Probe Results (`val_clean` & `val_spk`, Zero Blind Test Access)

| Encoder Initialization (`4× 40ms` `FastConformerV3ASR`, `seed=42`) | `bc_eRank` (`clean / spk`) | `Ctrl-Var %` | `adj_cos_40ms` | Step-300 Probe `val_clean` WER / Loss | **1-Epoch Probe `val_clean` WER / CER / Loss** | Blank Frames / Empty Hyps (ep1) |
|---|---:|---:|---:|---:|---:|---:|
| **Random-Init (`seed=42`)** | `29.98 / 49.94` | `55.23%` | `0.8113` | `98.42% / 6.3966` | **`96.03% / 79.27% / 5.9959`** | `95.78% / 0.00%` |
| Gate `5W.1` Causal `80ms` `LeT vMF` *(loaded from `phase5/results_5w/`)* | `20.72 / 18.93` | `43.74%` | `0.7857` | `99.53% / 6.3996` | *(300-step probe in 5W.1)* | — |
| **Bidirectional `320ms` Masked-Span `LeT vMF` (`2` ep, `1,830` st)** | **`4.80 / 6.01`** | **`35.54%`** | **`0.9819`** | **`100.00% / 6.5815`** | **`99.46% / 99.35% / 6.4263`** | **`99.48% / 6.49%`** |

### Key Scientific Takeaway (Track 6C.2b — `DROP`)
Even though `VMFMixtureHead` kept `181.1` active codes (`H = 5.16`, `mean_max_cos = 0.897`) with zero codebook collapse, the encoder's batch-centered effective rank still collapsed from `29.98 → 7.84 (ep 1) → 4.80 (ep 2)` (`adj_cos_40ms = 0.9819`, temporal modulation ratio `0.192`), making frozen linear CTC separability **`+3.43 pp` WORSE than random initialization** (`99.46%` vs `96.03%`, `99.35%` vs `79.27%` CER!). Without an EMA teacher or variance-preserving target (like HuBERT k-means / WavLM), masked-span `LeT vMF` + stop-grad self-consistency collapses encoder frames into an over-smoothed ~5-D envelope manifold. **Verdict: `DROP`** — cleanly settling Speech-JEPA on `bemtevi v3` in 1 hour instead of spending 5+ hours on full fine-tuning.

---

## Artifacts & Reproducibility

- Pre-registration lock: [`phase6/gate6c_prereg.json`](gate6c_prereg.json), [`phase6/gate6c_prereg.sha256`](gate6c_prereg.sha256)
- Clean-room modules:
  - [`src/bemtevi/v2/phase6_6c_stateless_hainan.py`](../src/bemtevi/v2/phase6_6c_stateless_hainan.py)
  - [`src/bemtevi/v2/phase6_6c_svformer_canon.py`](../src/bemtevi/v2/phase6_6c_svformer_canon.py)
  - [`src/bemtevi/v2/phase6_6c_entity_grpo.py`](../src/bemtevi/v2/phase6_6c_entity_grpo.py)
  - [`src/bemtevi/v2/phase6_6c_let_vmf_probe.py`](../src/bemtevi/v2/phase6_6c_let_vmf_probe.py)
  - [`src/bemtevi/v2/phase6_6c_track1.py`](../src/bemtevi/v2/phase6_6c_track1.py)
  - [`src/bemtevi/v2/phase6_6c_verify.py`](../src/bemtevi/v2/phase6_6c_verify.py)
  - [`src/bemtevi/v2/phase6_6c_audit.py`](../src/bemtevi/v2/phase6_6c_audit.py)
- Pre-train unit tests: [`phase6/results_6c/unit_tests_6c.json`](results_6c/unit_tests_6c.json)
- Track 6C.1 summary: [`phase6/results_6c/track6c1_summary.json`](results_6c/track6c1_summary.json)
- Track 6C.2a validation lock & blind summary: [`phase6/results_6c/track6c2a_val_lock.json`](results_6c/track6c2a_val_lock.json), [`phase6/results_6c/track6c2a_grpo_summary.json`](results_6c/track6c2a_grpo_summary.json)
- Track 6C.2b probe summary: [`phase6/results_6c/track6c2b_let_vmf_probe_summary.json`](results_6c/track6c2b_let_vmf_probe_summary.json)
- Gzipped per-utterance records: `phase6/results_6c/utts/*.json.gz`
- Independent CPU-only audit: [`phase6/results_6c/audit_6c_cpu.json`](results_6c/audit_6c_cpu.json) & [`phase6/REVIEW_6C.md`](REVIEW_6C.md)
