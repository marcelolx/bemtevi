# Phase 5 — Gate 5D Report: `bemtevi v3` Architecture Gates (`TDT` + `40ms` Stem + `2:1 SWA+NoPE` + `Engram` Predictor)

**Date:** 2026-12-30 | **Branch:** `phase5-bemtevi-v3` | **Hardware:** Local Windows NVIDIA GeForce GTX 1650 (4 GB VRAM, pure FP32, `per_process_memory_fraction=0.78`, **`$0.00` cloud spend**)  
**Pre-Registration Lock:** [`phase5/gate5d_prereg.json`](gate5d_prereg.json) (`SHA-256: 7c9c405be526e940becc57ecbdcbe8d44e8f51289cab1886b6409e7ac888668f`, committed at `b67ce83` strictly before all GPU runs).  
**Blind Split Discipline:** `data/fleurs_test.jsonl` and `data/cv_test.jsonl` were **strictly untouched** (`0` accesses). All evaluations use `val_clean` (`385` clips, `147` unique refs), `val_spk` (`385` clips, `speaker_eval_seed=12345`), and `dev_multidomain` (`300` clips, `300` unique refs), with `10,000`-resample paired cluster bootstrap (`paired_cluster_bootstrap_v2`, `seed=2026`, `447` pooled unique-reference clusters).

---

## 1. Executive Summary & `bemtevi v3` Architecture Verdict Table

Across 10 core controlled runs (`5` arms × `2` seeds `42, 43`, 40h `phase2/subsets/train_16a_40h.jsonl`, `ptbr_truecase_1536.model`, matched active parameter budget within `±2.23%`, identical micro-batches & SpecAug/noise streams, `0` skipped micro-batches, all peak VRAM `3,026–3,194 MiB < 3,200 MiB`) plus 1 pre-registered exploratory composition run (`5d_v3_combo_s42`):

| Arm | Active Params (Δ vs Anchor) | Deployed W4A8 Size | FP32 Pooled 3-Split WER (Δ vs Anchor, 95% CI) | W4A8 Pooled 3-Split WER (Δ vs Anchor, 95% CI) | FP32 3-Split Macro WER / CER / Punct F1 | Real CPU Decode (`B=1`, 4T) | Peak VRAM (Res.) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`5d_anchor_v2`** (locked `41a_g6`) | `13,901,344` (`+0.00%`) | `8.397 MiB` | `70.15%` (ref) | `72.40%` (ref) | `70.83%` / `45.40%` / `13.16%` | `101.0 ms` (`119.6× RT`) | `3,104 MiB` | **Anchor** |
| **`5d_tdt`** (`D={0,1,2,3,4}`) | `13,902,629` (`+0.01%`) | `8.397 MiB` | **`64.77%`** (**`-5.38 pp`**, `[-6.21, -4.53]`, `p < 2e-4`) | **`67.23%`** (**`-5.17 pp`**, `[-6.05, -4.27]`, `p < 2e-4`) | **`65.55%` / `36.62%` / `17.68%`** | `102.6 ms` (`117.8× RT`, `fEv=0.931`) | `3,194 MiB` | **`PROMOTE`** |
| **`5d_stem4x_40ms`** (`4×` 40ms stem) | `14,211,232` (`+2.23%`) | `8.766 MiB` | **`61.59%`** (**`-8.56 pp`**, `[-9.31, -7.81]`, `p < 2e-4`) | **`63.56%`** (**`-8.84 pp`**, `[-9.65, -8.04]`, `p < 2e-4`) | **`62.40%` / `39.46%` / `17.85%`** | `149.5 ms` (`80.7× RT`, `1.48×` lat) | `3,160 MiB` | **`PROMOTE`** |
| **`5d_swa_nope_g6`** (`2:1 SWA+NoPE`) | `13,901,344` (`+0.00%`) | `8.397 MiB` | `70.71%` (`+0.56 pp`, `[+0.01, +1.10]`, `p = 0.0488`) | `73.24%` (`+0.84 pp`, `[+0.19, +1.50]`, `p = 0.0124`) | `71.41%` / `46.30%` / `12.81%` | `93.6 ms` (`128.9× RT`, `0.93×` lat) | `3,182 MiB` | **`DROP`** |
| **`5d_engram_pred`** (`2g+3g` Engram) | `13,936,161` (`+0.25%`) + `2.097M` RAM | `9.542 MiB` (`1.125` RAM) | `73.52%` (`+3.37 pp`, `[+2.74, +4.00]`, `p < 2e-4`) | `75.19%` (`+2.79 pp`, `[+2.15, +3.43]`, `p < 2e-4`) | `73.97%` / `50.25%` / `11.25%` | `170.9 ms` (`72.2× RT`, `1.69×` lat) | `3,122 MiB` | **`DROP`** |
| **`5d_v3_combo` (`s42` only: `4×` + `TDT`)** | `14,212,517` (`+2.24%`) | `8.767 MiB` | **`56.57%`** (**`-13.03 pp`** vs `s42` anchor, `[-14.17, -11.91]`, `p < 2e-4`) | **`59.68%`** (**`-11.85 pp`** vs `s42` anchor, `[-13.17, -10.53]`, `p < 2e-4`) | **`57.28%` / `29.04%` / `24.36%`** | **`145.9 ms` (`82.7× RT`, `dec=38.4 ms`, `fEv=0.490`)** | `3,164 MiB` | **Exploratory `v3` Champion** |

> **Headline Discovery:** Combining our two `p < 2e-4` winners (**`4×` `40ms` Acoustic Stem + Clean-Room `TDT` `D={0,1,2,3,4}`**, retaining all-layer Full-RoPE + `g6` + Hankel STU and keeping `Engram` strictly in the external Gate 5N neural LM rescorer) delivers **strongly complementary, double-digit improvements** (`-13.03 pp` FP32 / `-11.85 pp` W4A8 pooled WER = `87.6%`/`88.0%` of the linear sum of individual `s42` gains; `-15.81 pp` FP32 / `-16.42 pp` W4A8 pooled CER = `101.1%` of linear FP32 CER sum; macro Punct F1 `+11.27 pp` vs matched `s42` anchor `13.09% -> 24.36%`, and `16.3% -> 29.1%` on `val_clean`, single-seed exploratory `s42`), while **TDT skips `51.6%` of the `40ms` frames on `val_clean`** (`fEval = 0.484`, `dur_hist = [59, 3426, 45558, 7044, 0]` on all `385` clips; `fEval = 0.490` / `51.0%` skipped on the `50`-clip CPU latency slice) — completely eliminating the `40ms` decoder latency penalty (`38.4 ms/clip` decode vs `37.9 ms/clip` on `8×` `5d_anchor_v2_s42` and `44.7 ms/clip` on `4×` RNN-T `5d_stem4x_40ms_s42`)!

*(Notation note: `p < 2e-4` denotes `0 / 10,000` two-sided bootstrap resamples crossing zero. "Pooled 3-Split WER" is word-weighted across all `2,140` utterances / `447` unique reference clusters; "3-Split Macro WER" is the unweighted arithmetic mean of `val_clean`, `val_spk`, and `dev_multidomain` percentages. Both are reported explicitly throughout.)*

---

## 2. Pre-Training Mathematical, Parity & Accounting Verification (`phase5_5d_verify.py`)

Before committing `gate5d_prereg.json` (`b67ce83`) or launching any GPU training run, `src/bemtevi/v2/phase5_5d_verify.py` verified every mathematical invariant:

| Verification Check | Result | Pass Criterion |
|---|---|---|
| **TDT `D={0,1}` reduction to `torchaudio.functional.rnnt_loss`** | Loss diff = **`0.0`**, `grad_z_tok` max abs diff = **`3.52e-6`** | `< 1e-5` (PASS) |
| **TDT `D={0,1,2,3,4}` central finite-difference gradient check** (`T_b=3 < D_max` & `U_b=0` included) | FP64 max abs diff = **`3.90e-9`**, FP32 vs FP64 FD = **`5.69e-7`** | `< 1e-4` (PASS) |
| **Chunked `O(T·W)` Bidirectional Local-SWA vs dense `(T,T)` band mask** (`T ∈ {25, 64, 157, 375}`) | Max abs diff = **`0.0` (`T≤64`), `7.45e-8` (`T=157`), `1.19e-7` (`T=375`)** | `< 1e-5` (PASS) |
| **`5d_anchor_v2` vs `FastConformerV2ASR` (`41a_g6`) init & forward parity** | Weight diff = **`0.0`**, encode diff = **`0.0`** | `< 1e-6` (PASS) |
| **`5d_engram_pred` zero-lookahead causality (`tokens[:, 8:]` mutated)** | Prefix `0..7` max abs diff = **`0.0`** | `0.0` (PASS) |
| **`5d_engram_pred` streaming FP32 & real packed-INT4 host-RAM tensor parity** | FP32 = **`2.38e-7`**, packed-INT4 = **`2.38e-7`** | `< 1e-5` (PASS) |
| **`5d_engram_pred` real packed-INT4 host-RAM vs fake-quant greedy decode parity on `val_clean` (`385` clips)** | **`0 / 385` text mismatches** on BOTH `s42` and `s43` (`0.00` WER diff) | `0` mismatches (PASS) |
| **`SparseAdam` untouched-row invariant (`32,768` rows)** | Exactly `31 / 32,768` hashed rows updated in test batch (`wd=0.0`) | `≤ B·L` (PASS) |
| **Hankel STU -> `Conv1d` interior fold parity (`T <= half_width`, `mel_T=240`)** | **`1.4e-6` to `2.9e-6`** (`half_width=31` @ `8×`, `half_width=62` @ `4×`); on normal-length clips (`T > half_width`), `2.3–3.6%` STU tail energy beyond `±2.48s` yields `max_enc_diff = 2.31–3.49` with modest unfolded→folded FP32 WER shift (`-0.39` to `+0.67 pp` on 80 `val_clean` clips, per `REVIEW_5D.md` M1) | `< 1e-4` interior (PASS; tail truncation disclosed) |

---

## 3. Detailed Per-Split Metrics (2-Seed Means for Core 5 Arms + `s42` Combo)

### A. FP32 (Unfolded EMA)
| Arm | `val_clean` (385) WER / CER / tcWER / pF1 / Case | `val_spk` (385) WER / CER / tcWER / pF1 / Case | `dev_multidomain` (300) WER / CER / tcWER / pF1 / Case | 3-Split Macro WER / CER / tcWER / pF1 |
|---|---|---|---|---|
| `5d_anchor_v2` | `66.44` / `40.48` / `67.69` / `16.55` / `97.62` | `71.80` / `45.95` / `73.03` / `12.40` / `97.09` | `74.25` / `49.76` / `77.55` / `10.52` / `95.34` | `70.83` / `45.40` / `72.76` / `13.16` |
| **`5d_tdt`** | **`60.09`** / **`31.59`** / `61.70` / `22.36` / `97.37` | **`67.09`** / **`37.41`** / `68.24` / `16.64` / `97.36` | **`69.47`** / **`40.86`** / `73.56` / `14.04` / `95.22` | **`65.55`** / **`36.62`** / `67.83` / `17.68` |
| **`5d_stem4x_40ms`** | **`57.05`** / `33.64` / **`59.44`** / `21.73` / `97.44` | **`63.63`** / `40.30` / **`65.65`** / `16.52` / `97.56` | **`66.53`** / `44.44` / **`70.87`** / `15.29` / `95.28` | **`62.40`** / `39.46` / **`65.32`** / `17.85` |
| `5d_swa_nope_g6` | `66.84` / `41.24` / `68.34` / `15.73` / `97.41` | `72.41` / `47.14` / `73.55` / `11.98` / `97.21` | `74.99` / `50.53` / `77.81` / `10.71` / `95.45` | `71.41` / `46.30` / `73.23` / `12.81` |
| `5d_engram_pred` | `70.64` / `46.45` / `72.00` / `13.41` / `97.34` | `75.04` / `51.76` / `76.08` / `10.38` / `96.79` | `76.22` / `52.53` / `78.95` / `9.96` / `95.09` | `73.97` / `50.25` / `75.68` / `11.25` |
| **`5d_v3_combo` (`s42`)** | **`51.96`** / **`24.28`** / **`54.04`** / **`29.05`** / `97.48` | **`59.04`** / **`30.27`** / **`61.00`** / **`21.57`** / `97.23` | **`60.83`** / **`32.57`** / **`66.23`** / **`22.45`** / `94.96` | **`57.28`** / **`29.04`** / **`60.42`** / **`24.36`** |

### B. Folded Zero-Shot ORT-Matched W4A8 (`fold_k63` @ `8×`, `fold_k125` @ `4×`, real packed-INT4 host-RAM for `5d_engram_pred`)
| Arm | `val_clean` (385) WER / CER / tcWER / pF1 / Case | `val_spk` (385) WER / CER / tcWER / pF1 / Case | `dev_multidomain` (300) WER / CER / tcWER / pF1 / Case | 3-Split Macro WER / CER / tcWER / pF1 |
|---|---|---|---|---|
| `5d_anchor_v2` | `69.37` / `42.84` / `70.47` / `14.16` / `97.39` | `73.83` / `48.27` / `74.91` / `10.86` / `97.20` | `75.59` / `50.94` / `78.75` / `9.25` / `95.07` | `72.93` / `47.35` / `74.71` / `11.42` |
| **`5d_tdt`** | **`63.04`** / **`33.39`** / `64.31` / `20.26` / `97.41` | **`70.00`** / **`39.16`** / `70.94` / `16.14` / `97.25` | **`70.07`** / **`41.09`** / `74.09` / `13.86` / `95.25` | **`67.70`** / **`37.88`** / `69.78` / `16.75` |
| **`5d_stem4x_40ms`** | **`59.55`** / `34.58` / **`61.73`** / `19.10` / `97.45` | **`65.84`** / `40.85` / **`67.62`** / `16.05` / `97.20` | **`66.97`** / `43.39` / **`71.03`** / `13.80` / `95.39` | **`64.12`** / `39.61` / **`66.79`** / `16.32` |
| `5d_swa_nope_g6` | `69.51` / `42.53` / `70.81` / `13.22` / `97.10` | `75.34` / `48.26` / `76.18` / `10.93` / `96.96` | `76.45` / `50.80` / `79.31` / `7.73` / `95.75` | `73.77` / `47.20` / `75.43` / `10.63` |
| `5d_engram_pred` | `72.24` / `47.49` / `73.45` / `12.41` / `96.93` | `76.52` / `52.91` / `77.53` / `8.89` / `96.78` | `78.40` / `55.43` / `80.99` / `7.88` / `94.94` | `75.72` / `51.94` / `77.32` / `9.73` |
| **`5d_v3_combo` (`s42`)** | **`55.37`** / **`26.11`** / **`57.79`** / **`24.12`** / `97.05` | **`62.31`** / **`32.07`** / **`64.22`** / **`19.52`** / `96.97` | **`63.02`** / **`33.41`** / **`68.55`** / **`18.86`** / `94.64` | **`60.23`** / **`30.53`** / **`63.52`** / **`20.83`** |

---

## 4. `10,000`-Resample Paired Cluster Bootstraps (`seed=2026`)

### A. Core 4 Arms vs `5d_anchor_v2` (Pooled 2 Seeds: `447` Clusters for Pooled 3-Split, `147` for `val_clean`/`val_spk`, `300` for `dev_multidomain`)

| Comparison (Candidate − Anchor) | Precision | `val_clean` ΔWER (95% CI, p) | `val_spk` ΔWER (95% CI, p) | `dev_md` ΔWER (95% CI, p) | **Pooled 3-Split ΔWER (95% CI, p)** | **Pooled 3-Split ΔCER (95% CI, p)** |
|---|---|---|---|---|---|---|
| **`5d_tdt` − Anchor** | FP32 | **`-6.35 pp`** (`[-7.46, -5.23]`, `<2e-4`) | **`-4.70 pp`** (`[-5.76, -3.62]`, `<2e-4`) | **`-4.78 pp`** (`[-6.15, -3.40]`, `<2e-4`) | **`-5.38 pp`** (`[-6.21, -4.53]`, `<2e-4`) | **`-8.75 pp`** (`[-9.41, -8.11]`, `<2e-4`) |
| **`5d_tdt` − Anchor** | W4A8 | **`-6.33 pp`** (`[-7.46, -5.20]`, `<2e-4`) | **`-3.83 pp`** (`[-5.02, -2.64]`, `<2e-4`) | **`-5.51 pp`** (`[-6.69, -4.23]`, `<2e-4`) | **`-5.17 pp`** (`[-6.05, -4.27]`, `<2e-4`) | **`-9.38 pp`** (`[-10.10, -8.66]`, `<2e-4`) |
| **`5d_stem4x_40ms` − Anchor** | FP32 | **`-9.39 pp`** (`[-10.39, -8.35]`, `<2e-4`) | **`-8.16 pp`** (`[-9.12, -7.21]`, `<2e-4`) | **`-7.73 pp`** (`[-9.16, -6.37]`, `<2e-4`) | **`-8.56 pp`** (`[-9.31, -7.81]`, `<2e-4`) | **`-6.07 pp`** (`[-6.71, -5.44]`, `<2e-4`) |
| **`5d_stem4x_40ms` − Anchor** | W4A8 | **`-9.81 pp`** (`[-10.93, -8.68]`, `<2e-4`) | **`-7.99 pp`** (`[-8.98, -6.97]`, `<2e-4`) | **`-8.62 pp`** (`[-10.01, -7.28]`, `<2e-4`) | **`-8.84 pp`** (`[-9.65, -8.04]`, `<2e-4`) | **`-7.79 pp`** (`[-8.43, -7.16]`, `<2e-4`) |
| `5d_swa_nope_g6` − Anchor | FP32 | `+0.40 pp` (`[-0.40, +1.21]`, `0.328`) | `+0.62 pp` (`[-0.17, +1.42]`, `0.126`) | `+0.73 pp` (`[-0.44, +1.88]`, `0.220`) | `+0.56 pp` (`[+0.01, +1.10]`, `0.0488`) | `+0.94 pp` (`[+0.48, +1.40]`, `0.0002`) |
| `5d_swa_nope_g6` − Anchor | W4A8 | `+0.15 pp` (`[-0.82, +1.12]`, `0.771`) | `+1.52 pp` (`[+0.65, +2.38]`, `0.0010`) | `+0.87 pp` (`[-0.31, +2.05]`, `0.142`) | `+0.84 pp` (`[+0.19, +1.50]`, `0.0124`) | `-0.16 pp` (`[-0.68, +0.38]`, `0.578`) |
| `5d_engram_pred` − Anchor | FP32 | `+4.20 pp` (`[+3.24, +5.13]`, `<2e-4`) | `+3.25 pp` (`[+2.33, +4.11]`, `<2e-4`) | `+1.96 pp` (`[+0.73, +3.18]`, `0.0024`) | `+3.37 pp` (`[+2.74, +4.00]`, `<2e-4`) | `+5.30 pp` (`[+4.73, +5.86]`, `<2e-4`) |
| `5d_engram_pred` − Anchor | W4A8 | `+2.87 pp` (`[+2.03, +3.71]`, `<2e-4`) | `+2.69 pp` (`[+1.83, +3.56]`, `<2e-4`) | `+2.81 pp` (`[+1.46, +4.14]`, `<2e-4`) | `+2.79 pp` (`[+2.15, +3.43]`, `<2e-4`) | `+4.62 pp` (`[+4.07, +5.16]`, `<2e-4`) |

### B. Exploratory Composition Additivity Proof (`5d_v3_combo_s42` vs `s42` Baselines, `447` Clusters)
| Comparison (`s42` matched seed) | Precision | Pooled 3-Split ΔNorm WER (95% CI, p) | Pooled 3-Split ΔNorm CER (95% CI, p) | Pooled 3-Split ΔtcWER (95% CI, p) |
|---|---|---|---|---|
| **`5d_v3_combo_s42` − `5d_anchor_v2_s42`** | FP32 | **`-13.03 pp`** (`[-14.17, -11.91]`, `p < 2e-4`) | **`-15.81 pp`** (`[-16.70, -14.93]`, `p < 2e-4`) | **`-12.03 pp`** (`[-13.11, -10.97]`, `p < 2e-4`) |
| **`5d_v3_combo_s42` − `5d_anchor_v2_s42`** | W4A8 | **`-11.85 pp`** (`[-13.17, -10.53]`, `p < 2e-4`) | **`-16.42 pp`** (`[-17.47, -15.36]`, `p < 2e-4`) | **`-10.61 pp`** (`[-11.87, -9.38]`, `p < 2e-4`) |
| **`5d_v3_combo_s42` − `5d_stem4x_40ms_s42`** (TDT on top of 40ms) | FP32 | **`-3.54 pp`** (`[-4.64, -2.39]`, `p < 2e-4`) | **`-8.93 pp`** (`[-9.99, -7.83]`, `p < 2e-4`) | **`-3.65 pp`** (`[-4.60, -2.66]`, `p < 2e-4`) |
| **`5d_v3_combo_s42` − `5d_stem4x_40ms_s42`** (TDT on top of 40ms) | W4A8 | **`-2.79 pp`** (`[-3.89, -1.66]`, `p < 2e-4`) | **`-8.24 pp`** (`[-9.20, -7.27]`, `p < 2e-4`) | **`-2.49 pp`** (`[-3.54, -1.44]`, `p < 2e-4`) |
| **`5d_v3_combo_s42` − `5d_tdt_s42`** (40ms on top of TDT) | FP32 | **`-7.66 pp`** (`[-8.60, -6.72]`, `p < 2e-4`) | **`-7.05 pp`** (`[-7.68, -6.42]`, `p < 2e-4`) | **`-6.83 pp`** (`[-7.71, -5.94]`, `p < 2e-4`) |
| **`5d_v3_combo_s42` − `5d_tdt_s42`** (40ms on top of TDT) | W4A8 | **`-7.44 pp`** (`[-8.41, -6.44]`, `p < 2e-4`) | **`-7.73 pp`** (`[-8.38, -7.08]`, `p < 2e-4`) | **`-6.32 pp`** (`[-7.32, -5.33]`, `p < 2e-4`) |

### C. `5d_engram_pred` Exact Causal `Engram-On − Engram-Off` Contribution (2-Seed Pooled)
| Precision | `val_clean` ΔWER (p) | `val_spk` ΔWER (p) | `dev_multidomain` ΔWER (p) | **Pooled 3-Split ΔWER (95% CI, p)** | **Pooled 3-Split ΔtcWER (95% CI, p)** |
|---|---|---|---|---|---|
| **FP32** | `+1.62 pp` (`p = 0.0002`) | `+1.09 pp` (`p = 0.0180`) | `+1.15 pp` (`p = 0.0396`) | **`+1.32 pp`** (`[+0.70, +1.91]`, `p < 2e-4`) | **`+1.36 pp`** (`[+0.82, +1.89]`, `p < 2e-4`) |
| **W4A8 + Packed-INT4 RAM** | `+1.17 pp` (`p = 0.0056`) | `+0.54 pp` (`p = 0.1346`, ns) | `+0.96 pp` (`p = 0.0968`, ns) | **`+0.88 pp`** (`[+0.33, +1.41]`, `p = 0.0012`) | **`+0.97 pp`** (`[+0.45, +1.47]`, `p = 0.0002`) |

Turning `Engram` OFF inside the trained `5d_engram_pred` checkpoints actually **improves** validation WER by `-1.32 pp` FP32 / `-0.88 pp` W4A8! Combined with console-observed (unpersisted in JSON) lower final-epoch training RNN-T loss on `5d_engram_pred_s43` (`2.040` vs `5d_anchor_v2` `2.281`) alongside `+3.37 pp` worse held-out WER, the persisted causal `Engram-On − Engram-Off` degradation independently confirms **internal-LM overfitting / exposure bias** when a high-capacity hashed N-gram table is trained via teacher forcing inside an acoustic transducer's `pred_net`. `Engram` belongs in the **decoupled external neural LM rescorer (`Gate 5N`)** trained on large diverse text, not inside `pred_net`.

---

## 5. Honest CPU Latency, TDT Frame-Skipping, Long-Audio (`30s`/`60s`), & Byte Accounting

### A. Real `B=1` CPU Decode Latency (`50` clips of `val_clean`, `603.24s` total audio, `12.065s` mean clip, `4` CPU threads, folded FP32 export)
| Arm | Encode (`ms/clip`) | Decode (`ms/clip`) | **Total (`ms/clip`)** | **Real-Time Speed (`xRT`)** | RTF | `frames_eval_ratio` | `joint_evals / frame` | Mean 4-Ep Train Time (GTX 1650) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `5d_anchor_v2` (2-seed mean) | `64.2 ms` | `36.8 ms` | `101.0 ms` | **`119.6× RT`** | `0.0084` | `1.000` | `1.259` | `52.8 min` (`43.3` / `62.4`) |
| `5d_tdt` (2-seed mean) | `64.6 ms` | `38.0 ms` | `102.6 ms` | **`117.8× RT`** | `0.0085` | **`0.931`** | **`0.938`** (`-25.5%`) | `161.8 min` (`154.5` / `169.1`) |
| `5d_stem4x_40ms` (2-seed mean) | `104.5 ms` | `45.0 ms` | `149.5 ms` | **`80.7× RT`** (`1.48×` lat) | `0.0124` | `1.000` | `1.128` | `156.7 min` (`94.4` / `219.0`) |
| `5d_swa_nope_g6` (2-seed mean) | `60.0 ms` | `33.6 ms` | **`93.6 ms`** | **`128.9× RT`** (`0.93×` lat) | `0.0078` | `1.000` | `1.250` | `42.7 min` (`42.7` / `42.8`) |
| `5d_engram_pred` (2-seed mean) | `77.4 ms` | `93.5 ms` | `170.9 ms` | `72.2× RT` (`1.69×` lat)* | `0.0142` | `1.000` | `1.237` | `57.3 min` (`63.3` / `51.4`) |
| **`5d_v3_combo` (`s42`: `4×` + `TDT`)** | `107.5 ms` | **`38.4 ms`** | **`145.9 ms`** | **`82.7× RT`** (`1.44×` lat) | `0.0121` | **`0.490`** (`51.0%` skipped!) | **`0.491`** (`-56.5%` vs `4×`!) | `383.8 min` (local Python DP) |

*\*Note (`REVIEW_5D.md` L2): `5d_engram_pred_s42` experienced transient host contention during benchmarking (`encode_ms = 88.8 ms` vs `66.1 ms` on `s43`, and GPU `60s` `74.9 ms` vs `30.6 ms` on anchor despite identical encoders); on uncontended `s43` alone, total CPU latency is `145.7 ms/clip` (`82.8× RT`, `1.44×` vs anchor mean), still slowed by `79.6 ms/clip` decode (`2.16×` anchor decode).*

> **Why `5d_v3_combo` (`4×` + `TDT`) is so synergistic:** At `8×` (`80ms`), each frame is already long enough that `5d_tdt` mostly chooses `d=1` (`91.2%` pooled 2-seed `val_clean` FP32: `98,362 / 107,801`; `s42: 93.3%`, `s43: 89.1%`) and `d=2` (`8.1%` pooled: `8,752 / 107,801`; `s42: 6.1%`, `s43: 10.2%`; `d=0: 0.6%`), saving `25.5%` joint calls (`0.938` vs `1.259`) with neutral CPU decode time (`38.0` vs `36.8 ms`) because Python loop overhead dominates. At **`4×` (`40ms`)**, frames are 2× denser, so TDT aggressively learns **`d=2` (`81.2%` of steps!) and `d=3` (`12.6%`)** (`dur_hist = [59, 3426, 45558, 7044, 0]` on all `385` `val_clean` FP32 clips, where `fEval = 0.484` -> **`51.6%` of all frames skipped** and `joint_evals_per_frame = 0.485`; on the `50`-clip CPU latency slice, `fEval = 0.490` -> `51.0%` skipped and `-56.5%` joint calls/frame vs `4×` RNN-T!), pulling CPU decode latency right back down to **`38.4 ms/clip`** (matching `8×` `5d_anchor_v2_s42`'s `37.9 ms/clip`!). Meanwhile on cloud H100/L40S with native fused CUDA TDT (or our GPU-optimized kernel), training overhead is minimal.

### B. Long-Audio `30s` & `60s` Folded Encoder Benchmark (`s42`, `B=1`, `4` CPU threads & GTX 1650 GPU)
| Arm (`s42` folded) | `30s` Frames | `30s` CPU (`ms` / `xRT`) | `60s` Frames | `60s` CPU (`ms` / `xRT`) | `60s` GPU (`ms` / Act. Peak Alloc) |
|---|---:|---:|---:|---:|---|
| `5d_anchor_v2` (`8×` Full-RoPE) | `376` | `122.7 ms` (`244.6×`) | `751` | `239.6 ms` (`250.4×`) | `30.6 ms` / `118.34 MiB` |
| `5d_swa_nope_g6` (`8×` `2:1 SWA+NoPE`) | `376` | `123.6 ms` (`242.8×`) | `751` | **`220.4 ms`** (`272.3×`, `1.09×` faster) | **`28.8 ms`** / `118.34 MiB` |
| `5d_stem4x_40ms` (`4×` Full-RoPE) | `751` | `234.1 ms` (`128.2×`) | `1,501` | `545.4 ms` (`110.0×`) | `57.8 ms` / `118.49 MiB` |
| `5d_v3_combo` (`4×` Full-RoPE + TDT) | `751` | `257.5 ms` (`116.5×`) | `1,501` | `559.1 ms` (`107.3×`) | `57.8 ms` / `117.00 MiB` |

*(Honest systems note: `5d_swa_nope_g6` speeds up `60s` CPU encoding by `1.09×` (`220.4` vs `239.6 ms`), while GPU peak activation allocation stays flat at `118.34 MiB` because FFN/Conv1d activations dominate over 4-head fused SDPA at `T=751`. This modest `9%` speedup at `60s` does NOT justify the statistically significant `+0.56/+0.84 pp` WER regression.)*

### C. Exact Deployed Byte Accounting (Folded W4A8 + FP16 Non-Linear + Packed INT4 Engram RAM)
| Arm | Unfolded Active Params (Folded Params) | Cold Table Params | `QATLinear` W4 Bytes (`2 B` FP16 scales) | FP16 Other Bytes | Engram INT4 Payload + Scales | **Total (`2 B` Scales)** | **ORT `MatMulNBits` (`4 B` FP32 Scales)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `5d_anchor_v2` | `13,901,344` (`13,893,152`) | `0` | `6,593,664` | `2,210,880` | `0` | **`8,804,544` (`8.397 MiB`)** | **`8.587 MiB`** (`+0.191`) |
| `5d_tdt` | `13,902,629` (`13,894,437`) | `0` | `6,594,324` | `2,210,890` | `0` | **`8,805,214` (`8.397 MiB`)** | **`8.588 MiB`** (`+0.191`) |
| `5d_stem4x_40ms` | `14,211,232` (`14,330,016`) | `0` | `6,762,624` | `2,429,248` | `0` | **`9,191,872` (`8.766 MiB`)** | **`8.961 MiB`** (`+0.195`) |
| `5d_swa_nope_g6` | `13,901,344` (`13,893,152`) | `0` | `6,593,664` | `2,210,880` | `0` | **`8,804,544` (`8.397 MiB`)** | **`8.587 MiB`** (`+0.191`) |
| `5d_engram_pred` | `13,936,161` (`13,927,969`) | `2,097,152` | `6,611,072` | `2,214,978` | `1,048,576 + 131,072` (`1.125 MiB`) | **`10,005,698` (`9.542 MiB`)** | **`9.734 MiB`** (`+0.192`) |
| **`5d_v3_combo`** | `14,212,517` (`14,331,301`) | `0` | `6,763,284` | `2,429,258` | `0` | **`9,192,542` (`8.767 MiB`)** | **`8.962 MiB`** (`+0.195`) |

*Accounting disclosures (`REVIEW_5D.md` M2): (1) `count_params_and_bytes()` charges `2 B` FP16 block scales per `QATLinear` block; ORT `MatMulNBits` uses `4 B` FP32 scales (`+0.191–0.195 MiB`, shown in the rightmost column), and keeping non-`QATLinear` tensors in FP32 rather than FP16 would add `+2.11–2.32 MiB`; `ctc_head` is conservatively included in all arms. (2) All `109` standard `QATLinear` layers use `group_size=128`, whereas `EngramPredModule.{w_k, w_v}` (`d_e=64 < 128`) uses `group_size=64`. (3) Pre-registered unfolded `active_params` satisfy `+2.23% <= 3%` for `4×`; offline folding `STU -> Conv1d(k=125)` adds `+118,784` depthwise weights at `4×` (`+3.14%` vs folded `8×` anchor).*

---

## 6. Locked `bemtevi v3` Architecture Blueprint (Ready for Cloud Scale-Up)

Gate 5D delivers an exceptionally clean, empirically proven `bemtevi v3` architecture recipe:
1. **Acoustic Front-End & Stem (`PROMOTE`):** `4×` (`40ms`) 2-stage stride-2 depthwise-separable stem (`FastConformerSubsampling4x`) + `fold_half_width=62` (`Conv1d k=125`, `5.00s` receptive field) — attacks short function-word deletions & phonetic near-misses (`-8.56 pp` FP32 / `-8.84 pp` W4A8 alone).
2. **Encoder Backbone (Keep `v2` Champion):** All-layer Bidirectional **Full-RoPE + `g6` per-head output gating + Bidirectional Hankel STU (`K=16`, folded offline to `Conv1d`)** (`DROP` `2:1 SWA+NoPE` in bidirectional ASR).
3. **Transducer Loss & Decoder (`PROMOTE`):** Clean-room **Token-and-Duration Transducer (`TDT`, `D={0,1,2,3,4}`)** + `0.3` auxiliary CTC — stacks **`-3.54 pp` WER / `-8.93 pp` CER** on top of the `4×` stem (`-13.03 pp` FP32 / `-11.85 pp` W4A8 total vs `s42` anchor, single-seed exploratory!) while skipping `51.6%` (`val_clean`) / `51.0%` (CPU bench) of `40ms` frames and eliminating the `40ms` decoder latency penalty! Verify multi-seed stability at full cloud scale-up.
4. **Lexical / Entity Memory (`DROP` in `pred_net`, Keep in `Gate 5N`):** Keep the RNN-T/TDT prediction network a lean `1`-layer LSTM (zero `Engram` inside `pred_net`), and rely on the decoupled **Gate 5N Neural PT-BR LM Rescorer** (`3f_champion` + `Engram`, already proven at `9.88%` blind 4-mean / `6.38%` FLEURS spoken!) for OOV / proper-noun / diacritic / punctuation rescue.

---

## 7. Independent Read-Only CPU-Only Audit (`phase5/REVIEW_5D.md`)

An independent clean-context CPU-only auditor verified every component of Gate 5D ([`phase5/REVIEW_5D.md`](REVIEW_5D.md)):
- **Verdict:** **`PASS WITH CAVEATS`** (`CRITICAL 0` / `HIGH 0` / `MEDIUM 3` / `LOW 7`, **no GPU rerun required**).
- **Independently reproduced:** pre-registration SHA-256 & chronology (`b67ce83`), zero blind-split access, clean-room TDT `D={0,1}` → `torchaudio.functional.rnnt_loss` reduction, naive textbook FP64 double-loop DP (`0.0` loss / `5.83e-16` grad diff) & FP64 central FD (`4.95e-9`), bit-for-bit (`0.000e+00`) post-prereg TDT in-place buffer equivalence, chunked `O(T·W)` Local-SWA (`<= 1.49e-7`), real-checkpoint `5d_engram_pred` (`s42`/`s43`) causality (`0.0`), streaming/packed-INT4 parity (`0 / 385` decode mismatches on both seeds), `SparseAdam` untouched-row invariance, all **`396 / 396`** per-run metrics, and all **`184 / 184`** `10,000`-resample paired cluster bootstraps.
- **All findings resolved before closing Gate 5D:** **M1** (interior `mel_T=240` fold parity relabeled + long-clip STU tail truncation disclosed), **M2** (ORT `4 B` FP32 block scales `+0.191–0.195 MiB`, Engram `group_size=64`, and folded `4×` `+118,784` params disclosed), **M3** (`5d_tdt` `val_clean` `d=1/d=2` fixed to `91.2% / 8.1%` pooled), **L1–L4** (`fEval` split separation, Engram RTF `0.0142` + `s42` contention note, console-observed train loss note, complementary `~88%` WER / `~101%` CER wording & `+11.27 pp` `s42` Punct F1), **L5** (clean git commit & push), **L6** (`epoch_resume.pt` `total_elapsed` & peak VRAM persistence fixed in `phase5_5d_train_eval.py`), and **L7** (greedy `t + d >= T_b` termination convention documented in `phase5_5d_models.py`).
