# Phase 6 — Gate 6B Report: `bemtevi v3` Zipformer U-Net + `SC-CTC` & Audio-Conditioned Deliberation Rescorer (`Delib-K8`)

- **Branch:** `phase6-gate6b` (branched off audited `phase6-gate6a` `bf5708f`; `main` & tags `v2.0.0`/`v2.0.1` untouched)
- **Hardware & Cloud Spend:** Strictly local Windows 11 + NVIDIA GeForce GTX 1650 (4 GB VRAM, pure FP32, `per_process_memory_fraction(0.78)`), **`$0.00` cloud spend**
- **Pre-Registration Lock:** [`phase6/gate6b_prereg.json`](gate6b_prereg.json) (SHA-256 `813f428946d7fe31a92aa077b4087599e20b649a2a9185102baa37becd2f9ef4`, committed at `a56a85c` strictly BEFORE any unit test, GPU training, or blind evaluation)
- **Pre-Train Unit Tests:** [`phase6/results_6b/unit_tests_6b.json`](results_6b/unit_tests_6b.json) — **ALL PASSED** (`0.0` pad leak on odd/even lengths `T ∈ {13, 14, 79, 80, 151}`, `0.0` step-0 diff for SC-CTC, `0.0` audio/causal leak for Delib-K8, worst-case GPU VRAM `≤ 1,732 MiB`)
- **Independent CPU-Only Audit:** [`phase6/REVIEW_6B.md`](REVIEW_6B.md) & [`phase6/results_6b/audit_6b_cpu.json`](results_6b/audit_6b_cpu.json) — **PASS (5 / 5 Pillars, `144/144` bootstraps `0.0` diff, `3.50 MiB < 5.0 MB`)**

---

## Executive Summary & Pre-Registered Verdicts

| Track / Hypothesis | Arm / Method | Headline Audited Result (10k Paired Cluster Bootstrap, `seed=2026`) | Footprint & CPU Latency | Pre-Reg Verdict |
|---|---|---|---|---|
| **6B.1 — `H6B.1b`** | **`6b_sc_ctc`** (Self-Conditioned Intermediate CTC at layers `2, 5` + weight-tied CTC head + zero-init feedback) | **FP32 Pooled 3-Split WER:** `55.586% → 52.515%` (**`-3.070 pp`**, CI `[-3.740, -2.403]`, **`p < 2e-4`**)<br>**Folded W4A8 Pooled 3-Split WER:** `58.593% → 55.537%` (**`-3.056 pp`**, CI `[-3.763, -2.337]`, **`p < 2e-4`**) | `15.00M` params (`9.154 MiB` W4A8)<br>`148.5 ms/clip` (`81.3× RT`, `+2.57%`) | **PROMOTE** |
| **6B.1 — `H6B.1a`** | **`6b_zipformer_unet`** (Clean-Room Multi-Scale `40ms → 80ms → 40ms` U-Net, `2+4+2` blocks) | **FP32 Pooled 3-Split WER:** `55.586% → 59.454%` (`+3.868 pp`, CI `[+3.177, +4.577]`, `p < 2e-4`)<br>**Folded W4A8 Pooled 3-Split WER:** `58.593% → 62.635%` (`+4.042 pp`, CI `[+3.346, +4.743]`, `p < 2e-4`) | `14.35M` params (`8.714 MiB` W4A8)<br>`125.4 ms/clip` (`96.2× RT`, `-13.38%`) | **DROP** |
| **6B.2 — `H6B.2`** | **`Delib-K8`** (`2.56M` Audio-Conditioned Cross-Attention Rescorer vs `Delib-TextOnly` & `4-gram LM` on `bemtevi v2.0.1` `2,418` blind clips) | **`4g + Delib-Audio (W4A8)` vs `4gram_only`:**<br>4-Split Macro: `10.560% → 10.636%` (`+0.076 pp`, `p = 0.5278`)<br>Pooled `2,418`: `9.519% → 9.528%` (`+0.009 pp`, `p = 0.8592`)<br>**vs `4g + Delib-TextOnly (W4A8)`:** `-0.075 pp` macro (`p = 0.481`), **`-0.094 pp`** pooled (**`p = 0.0186`**), FP32 macro **`-0.228 pp`** (**`p = 0.0310`**) | `2.56M` params (`1.818 MiB` W4A8)<br>`14.82 ms/clip` CPU B=1 (4T) | **DROP** |

---

## Pre-Training Unit Tests (`unit_tests_6b.json`)

All invariants passed on GTX 1650 before training (and re-verified live on CPU during audit):
1. **`6b_zipformer_unet` (`phase6_6b_zipformer_unet.py`):**
   - Exact **`0.0`** valid-frame pad leak under BOTH garbage padded audio (`999.0`) and garbage padded mel features (`999.0`), plus **`0.0`** padded-frame max abs across all five odd & even lengths `T_40 ∈ {13, 14, 79, 80, 151}` (batched vs unpadded diff `≤ 1.91e-6`).
   - Exact dual-scale folded STU parity: kernels `[125, 125, 63, 63, 63, 63, 125, 125]`, interior max abs diff **`1.67e-6`** (`< 5e-6`).
   - Worst-case `B=12 × 8s` (`96s`) forward + fast TDT backward peak VRAM **`1,672.0 MiB`** (`< 3,200 MiB`).
2. **`6b_sc_ctc` (`phase6_6b_sc_ctc.py`):**
   - `248/248` shared weights bit-identical (SHA-256) to `6a_normuon_pe`; step-0 forward diff **`0.0`** (`max_abs_diff == 0.0` with zero-init `sc_proj`).
   - Exact **`0.0`** pad leak even with non-zero `sc_proj` weights.
   - Non-zero gradients into `sc_proj_2` (`0.0642`), `sc_proj_5` (`0.0431`), and tied `ctc_head` (`91.67`); exact detached multi-output backward parity **`9.5e-7`** vs naive reference backward.
   - Worst-case `B=12 × 8s` (`96s`) forward + SC-CTC + fast TDT backward peak VRAM **`1,732.0 MiB`** (`< 3,200 MiB`).
3. **`Delib-K8` (`phase6_6b_delib.py`):**
   - `6b_delib_audio`: `2,558,464` params (`1.818 MiB` W4A8 FP16-emb / `1.262 MiB` all-W4); `6b_delib_textonly`: `1,902,080` params (`1.494 MiB` W4A8).
   - Exact **`0.0`** audio pad leak (`H_enc` pad = `999.0`), **`0.0`** causal future-token leak, and **`9.5e-7`** parity between shared-KV `score_beam_token_lists` and explicit uncached per-beam forward.

---

## Track 6B.1 — 2-Seed (`42, 43`) `bemtevi v3` Encoder Frontier on 40h PT-BR (`HybridNorMuonPE` + Fast TDT)

All runs matched audited Gate 6A `6a_normuon_pe` identically (`train_16a_40h.jsonl`, 4 epochs = `3,448–3,451` steps, `max_batch_sec=96`, `grad_accum=2`, `HybridNorMuonPE` `lr_muon=0.01`, `lr_adamw=0.0015`, `wd=0.01`, `ema=0.996`, fast batched TDT `D={0..4}`). `6a_normuon_pe` per-utterance results were reused directly from `phase6/results_6a/utts/`. Blind test sets (`fleurs_test.jsonl`, `cv_test.jsonl`) were strictly untouched.

### 2-Seed Arm Summary (FP32 & Folded W4A8)

| Arm (2 Seeds: 42, 43) | Active Params / W4A8 MiB | FP32 Pooled 3-Split WER | FP32 `val_clean` / `val_spk` / `dev_md` | W4A8 Pooled 3-Split WER | W4A8 `val_clean` / `val_spk` / `dev_md` | FP32→W4A8 Gap | Punct F1 (FP32 macro) | CPU B=1 (4T) | Peak VRAM |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|
| `5d_anchor_v2` (8× 80ms RNN-T, Gate 5D) | 14.04M / 8.69 MiB | 70.150% | 66.44 / 71.80 / 74.26 | 72.400% | 69.37 / 73.83 / 75.59 | +2.25 pp | — | — | — |
| `5w_v3_scratch` (4× 40ms + TDT, Gate 5W) | 14.21M / 8.77 MiB | 56.820% | 52.18 / 59.36 / 60.98 | 59.563% | 55.08 / 62.42 / 62.81 | +2.74 pp | 23.92% | 145.4 ms (`83.0× RT`) | 3,164 MiB |
| `6a_normuon_pe` (Locked Anchor, Gate 6A) | 14.21M / 8.77 MiB | 55.586% | 50.92 / 57.68 / 60.71 | 58.593% | 53.64 / 61.50 / 62.68 | +3.01 pp | 24.75% | 144.8 ms (`83.4× RT`) | 3,074 MiB |
| `6b_zipformer_unet` (`40→80→40ms` U-Net) | 14.35M / 8.71 MiB | 59.454% | 55.34 / 61.96 / 62.64 | 62.635% | 58.14 / 65.78 / 65.33 | +3.18 pp | 22.20% | **125.4 ms (`96.2× RT`)** | 3,128 MiB |
| **`6b_sc_ctc` (SC-CTC layers `2, 5`)** | **15.00M / 9.15 MiB** | **52.515%** | **47.69 / 54.89 / 57.41** | **55.537%** | **50.61 / 58.33 / 59.78** | **+3.02 pp** | **26.07%** | **148.5 ms (`81.3× RT`)** | 3,166 MiB |

### 10,000-Resample Paired Cluster Bootstraps (`seed=2026`, 447 Pooled Clusters)

| Comparison | Precision | `val_clean` ΔWER (p) | `val_spk` ΔWER (p) | `dev_multidomain` ΔWER (p) | **Pooled 3-Split ΔWER [95% CI] (p)** | Pooled ΔCER (p) | Pooled ΔTC-WER (p) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`6b_sc_ctc` vs `6a_normuon_pe`** | **FP32** | **`-3.235 pp`** (`<2e-4`) | **`-2.789 pp`** (`<2e-4`) | **`-3.302 pp`** (`<2e-4`) | **`-3.070 pp` `[-3.740, -2.403]` (`<2e-4`)** | **`-2.343 pp`** (`<2e-4`) | **`-2.722 pp`** (`<2e-4`) |
| **`6b_sc_ctc` vs `6a_normuon_pe`** | **W4A8** | **`-3.024 pp`** (`<2e-4`) | **`-3.169 pp`** (`<2e-4`) | **`-2.894 pp`** (`<2e-4`) | **`-3.056 pp` `[-3.763, -2.337]` (`<2e-4`)** | **`-2.058 pp`** (`<2e-4`) | **`-3.052 pp`** (`<2e-4`) |
| `6b_zipformer_unet` vs `6a_normuon_pe` | FP32 | `+4.424 pp` (`<2e-4`) | `+4.285 pp` (`<2e-4`) | `+1.933 pp` (`0.0046`) | `+3.868 pp` `[+3.177, +4.577]` (`<2e-4`) | `+2.866 pp` (`<2e-4`) | `+3.623 pp` (`<2e-4`) |
| `6b_zipformer_unet` vs `6a_normuon_pe` | W4A8 | `+4.503 pp` (`<2e-4`) | `+4.285 pp` (`<2e-4`) | `+2.642 pp` (`0.0008`) | `+4.042 pp` `[+3.346, +4.743]` (`<2e-4`) | `+3.375 pp` (`<2e-4`) | `+3.925 pp` (`<2e-4`) |
| `6b_zipformer_unet` vs `6b_sc_ctc` | FP32 | `+7.659 pp` (`<2e-4`) | `+7.074 pp` (`<2e-4`) | `+5.235 pp` (`<2e-4`) | `+6.939 pp` `[+6.127, +7.781]` (`<2e-4`) | `+5.209 pp` (`<2e-4`) | `+6.345 pp` (`<2e-4`) |

### Per-Seed Breakdown (Track 6B.1)

| Run ID | Train Min | Peak VRAM | Fold Diff | FP32 `clean / spk / devMD` | W4A8 `clean / spk / devMD` | CPU B=1 (enc + dec) | Diagnostics |
|---|---:|---:|---:|---|---|---:|---|
| `6b_sc_ctc_s42` | 126.4 m | 3,166 MiB | `2.1e-6` | **`46.14 / 54.08 / 57.08`** | **`49.67 / 57.83 / 59.27`** | `144.8 ms` (`83.3×`, `108.9+36.0`) | `||sc2||=39.5, ||sc5||=45.1` |
| `6b_sc_ctc_s43` | 126.4 m | 3,036 MiB | `2.1e-6` | **`49.23 / 55.70 / 57.73`** | **`51.55 / 58.82 / 60.30`** | `152.2 ms` (`79.3×`, `113.1+39.1`) | `||sc2||=41.7, ||sc5||=44.5` |
| `6b_zipformer_unet_s42` | 117.6 m | 3,128 MiB | `2.4e-6` | `53.91 / 61.31 / 62.01` | `56.71 / 65.23 / 65.11` | `127.3 ms` (`94.8×`, `89.4+38.0`) | `sig(up_gate)=0.495` |
| `6b_zipformer_unet_s43` | 117.4 m | 2,924 MiB | `2.4e-6` | `56.77 / 62.61 / 63.28` | `59.56 / 66.33 / 65.54` | `123.5 ms` (`97.7×`, `86.0+37.5`) | `sig(up_gate)=0.492` |

### Key Scientific Takeaways (Track 6B.1)
1. **`SC-CTC` (`6b_sc_ctc`) is a massive `-3.07 pp` FP32 / `-3.06 pp` W4A8 breakthrough (`PROMOTE`):** Projecting intermediate weight-tied CTC subword posteriors back into the encoder residual stream after blocks `2` and `5` delivered uniform, landslide wins on **every single split** (`val_clean -3.24 pp`, `val_spk -2.79 pp`, `dev_multidomain -3.30 pp`, all `p < 2e-4`), boosted Punctuation F1 (`24.75% → 26.07%` FP32, `22.39% → 25.12%` W4A8), and preserved **99.5%** of the FP32 gain under Folded W4A8 (`-3.056 pp`, `p < 2e-4`) at only `+2.57%` CPU latency (`148.5 ms/clip`, `81.3× RT`) and `+0.39 MiB` W4A8! Both `sc_proj` matrices grew cleanly from `0.0` to `||W||_F ≈ 40–45`, proving deep blocks actively rely on lexical/phonetic self-conditioning to sharpen TDT boundaries.
2. **Full `40ms` resolution through middle layers is genuinely load-bearing (`6b_zipformer_unet`: `DROP`):** Downsampling blocks `[2..5]` to `80ms` cut CPU encoder time by `18.3%` (`107.3 → 87.7 ms/clip`, total `144.8 → 125.4 ms/clip`, `-13.38%`, `96.2× RT`) and saved `5.5%` training time, but incurred a severe `+3.868 pp` FP32 / `+4.042 pp` W4A8 regression (`p < 2e-4`). Notice `sigmoid(up_gate)` stayed near `0.49` across channels — even with a full-resolution `40ms` skip path, compressing half the encoder depth to `80ms` loses fine acoustic alignment that `4× 40ms + TDT` relies on.
3. **Cumulative `bemtevi v3` 40h Progression (`14–15M` scale, audited):**
   - `bemtevi v2` (`5d_anchor_v2`, `8× 80ms` RNN-T): `70.15%` FP32 / `72.40%` W4A8
   - `+ 4× 40ms + TDT` (`5w_v3_scratch`): `56.82%` FP32 / `59.56%` W4A8 (`-13.33 / -12.84 pp`)
   - `+ HybridNorMuonPE` (`6a_normuon_pe`): `55.59%` FP32 / `58.59%` W4A8 (`-1.24 / -0.97 pp`)
   - **`+ SC-CTC (layers 2, 5)` (`6b_sc_ctc`)**: **`52.52%` FP32 / `55.54%` W4A8** (**`-3.07 / -3.06 pp`**, **`-17.63 / -16.86 pp` cumulative**!)

---

## Track 6B.2 — Audio-Conditioned Cross-Attention Deliberation Rescorer (`Delib-K8`) on Production `bemtevi v2.0.1`

### Zero-Leakage Training & Validation Lock
- **Overlap Verification:** Programmatically verified `0` audio-path overlap and `0` normalized-text overlap between `train_16a_40h.jsonl` (`18,299` clips) and `val.jsonl` (`385`), `fleurs_test.jsonl` (`909`), and `cv_test.jsonl` (`300`).
- **Stage A (6 epochs CE on `18,299` clips, frozen `stage3_rl.pt` encoder, `aug_prob=0.4`, peak VRAM `1,340 MiB`, `41.8 min`):** `Delib-Audio` (`2.56M`, `1.818 MiB` W4A8) converged from `CE 3.5046 → 0.9199`, compared to matched `Delib-TextOnly` (`1.90M`, `1.494 MiB` W4A8) `5.2018 → 3.6064` — proving strong audio cross-attention utilization.
- **Stage B (3 epochs Listwise MWER `tau=1.0` + `0.25` CE on `2,500` stratified clips, `2,220` with beam WER spread, `7.5 min`):** `Delib-Audio` improved MWER `-0.2712 → -0.3874` (`CE 0.2797`) vs `Delib-TextOnly` `-0.2119 → -0.2994` (`CE 3.2138`).
- **Strict Validation Lock (`val_clean` 385 + `val_spk` 385 = `770` clips, `K=8` Oracle `6.58%` Norm / `5.28%` KP):**
  - Locked operating points saved to [`track6b2_val_lock.json`](results_6b/track6b2_val_lock.json) BEFORE opening blind manifests:
    - `4gram_only`: `(a4g=0.20, ad=0.00, bi=0.15)` → val `8.372%`
    - `delib_textonly_only (W4A8)`: `(0.00, 0.10, 0.00)` → val `8.456%`
    - `delib_audio_only (W4A8)`: `(0.00, 0.25, 0.00)` → val `8.450%`
    - `4gram + delib_textonly (W4A8)`: `(0.25, 0.15, 0.20)` → val `8.359%`
    - `4gram + delib_audio (FP32 / W4A8)`: `(0.25, 0.05, 0.15)` → `8.341%` / `(0.30, 0.15, 0.10)` → `8.347%`
- **CPU B=1 Rescore Latency (4T, `50` `val_clean` clips, shared-KV `H_enc` projection):**
  - `6b_delib_audio`: **`14.82 ms/clip`** (median `14.53 ms`, p95 `20.06 ms`, well under `<= 25 ms/clip` bar!)
  - `6b_delib_textonly`: **`10.90 ms/clip`** (median `10.55 ms`, p95 `16.02 ms`).

### Single Locked Blind Evaluation (`2,418` Clips Across 4 Splits)

| System (`stage3_rl.pt` `K=8` beams) | `fleurs_clean` (909) WER / KP | `fleurs_spk` (909) WER / KP | `cv_clean` (300) WER | `cv_spk` (300) WER | **4-Split Macro WER / KP / TC-WER / Punct F1** | **Pooled `2,418` WER / CER / TC-WER** |
|---|---:|---:|---:|---:|---|---|
| `K=8` Oracle Ceiling | `7.14 / 5.14` | `8.26 / 6.27` | `6.25` | `8.80` | `7.612 / 6.615%` | `7.690%` (`5.860%` KP) |
| **`4gram_only` (`5.13 MiB` 4-gram + ILM)** | **`8.66 / 6.63`** | `9.95 / 7.92` | **`9.94`** | `13.69` | **`10.560 / 9.545 / 16.145 / 67.76%`** | **`9.519 / 4.768 / 12.711%`** |
| `delib_textonly_only (W4A8)` | `8.69 / 6.66` | `9.97 / 7.96` | `10.52` | `14.21` | `10.848 / 9.838 / 16.277 / 67.89%` | `9.590 / 4.779 / 12.760%` |
| `delib_audio_only (W4A8)` | `8.68 / 6.66` | **`9.86 / 7.83`** | `10.41` | `14.32` | `10.817 / 9.805 / 16.210 / 67.87%` | `9.532 / 4.698 / 12.636%` |
| `4gram + delib_textonly (FP32)` | `8.73 / 6.75` | `10.00 / 7.99` | `10.57` | `13.90` | `10.800 / 9.803 / 16.312 / 67.51%` | `9.610 / 4.879 / 12.824%` |
| `4gram + delib_textonly (W4A8)` | `8.79 / 6.79` | `10.00 / 8.00` | `10.57` | **`13.48`** | `10.710 / 9.710 / 16.273 / 67.49%` | `9.622 / 4.881 / 12.881%` |
| `4gram + delib_audio (FP32)` | `8.71 / 6.67` | `9.94 / 7.91` | `10.05` | `13.59` | `10.572 / 9.558 / 16.190 / 67.79%` | `9.539 / 4.801 / 12.782%` |
| **`4gram + delib_audio (W4A8)`** | `8.70 / 6.68` | `9.89 / 7.89` | `10.15` | `13.79` | **`10.633 / 9.627 / 16.290 / 67.73%`** | **`9.528 / 4.817 / 12.762%`** |

### 10,000-Resample Paired Cluster Bootstraps (`seed=2026`, Blind `2,418` Clips)

| Comparison | **4-Split Macro ΔWER [95% CI] (p)** | **Pooled `2,418` ΔWER [95% CI] (p)** | Pooled ΔCER (p) | Pooled ΔTC-WER (p) |
|---|---:|---:|---:|---:|
| **`4g + Delib-Audio (W4A8)` vs `4gram_only`** | `+0.076 pp [-0.164, +0.313]` (`p = 0.5278`) | `+0.009 pp [-0.087, +0.102]` (`p = 0.8592`) | `+0.048 pp` (`0.0630`) | `+0.051 pp` (`0.4508`) |
| **`4g + Delib-Audio (W4A8)` vs `4g + Delib-TextOnly (W4A8)`** | `-0.075 pp [-0.278, +0.131]` (`p = 0.4810`) | **`-0.094 pp [-0.175, -0.016]` (`p = 0.0186`)** | **`-0.064 pp` (`<2e-4`)** | `-0.119 pp` (`0.0662`) |
| `4g + Delib-Audio (FP32)` vs `4g + Delib-TextOnly (FP32)` | **`-0.228 pp [-0.441, -0.016]` (`p = 0.0310`)** | `-0.071 pp [-0.180, +0.032]` (`p = 0.1882`) | **`-0.078 pp` (`0.0026`)** | `-0.042 pp` (`0.5510`) |
| `4g + Delib-TextOnly (W4A8)` vs `4gram_only` | `+0.150 pp [-0.043, +0.345]` (`p = 0.1322`) | `+0.103 pp [+0.018, +0.192]` (`p = 0.0194`) | `+0.113 pp` (`<2e-4`) | `+0.170 pp` (`0.0096`) |
| `Delib-Audio only (W4A8)` vs `4gram_only` | `+0.255 pp [-0.049, +0.553]` (`p = 0.0984`) | `+0.013 pp [-0.128, +0.158]` (`p = 0.8592`) | **`-0.070 pp` (`0.0112`)** | `-0.075 pp` (`0.3960`) |
| `Delib-Audio only (W4A8)` vs `Delib-TextOnly only (W4A8)` | `-0.032 pp [-0.277, +0.210]` (`p = 0.8034`) | `-0.058 pp [-0.161, +0.049]` (`p = 0.2990`) | **`-0.081 pp` (`0.0004`)** | `-0.124 pp` (`0.0548`) |
| `4g + Delib-Audio (W4A8)` vs `4g + Delib-Audio (FP32)` | `+0.065 pp [-0.102, +0.231]` (`p = 0.4490`) | `-0.011 pp [-0.085, +0.062]` (`p = 0.7994`) | `+0.016 pp` (`0.3916`) | `-0.020 pp` (`0.7334`) |

### Key Scientific Takeaways (Track 6B.2 — `DROP`)
1. **Audio cross-attention measurably beats text-only at matched `40h` scale:** Relative to `Delib-TextOnly`, `Delib-Audio` cut blind 4-split macro WER by **`-0.228 pp` FP32 (`p = 0.0310`)**, pooled W4A8 WER by **`-0.094 pp` (`p = 0.0186`)**, and pooled CER by **`-0.064 to -0.081 pp` (`p ≤ 0.0004`)**, while preserving W4A8 parity (`-0.011 pp` vs FP32, `p = 0.80`) at `14.82 ms/clip` CPU and `1.818 MiB` W4A8. Even standalone `Delib-Audio (W4A8)` without any 4-gram LM beat `4gram_only` on pooled blind CER (`4.768% → 4.698%`, `-0.070 pp`, `p = 0.0112`) and matched it on pooled WER (`9.519% → 9.532%`, `+0.013 pp`, `p = 0.86`).
2. **Why `Delib-K8` could not beat `4gram_only` (`+0.009 pp` pooled, `+0.076 pp` macro):** Two structural bottlenecks limit a `40h`-trained deliberation head on top of an `8,237h` frozen encoder:
   - **Encoder information ceiling:** `Delib-Audio` attends to the **exact same frozen `stage3_rl.pt` `H_enc` frames** that already generated the `K=8` RNN-T acoustic scores `ac_k` (trained on `8,237h` + WER-RL). Most acoustic distinctions already encoded in `H_enc` are already captured by `ac_k`.
   - **Text-prior scale mismatch:** A `40h` (`18,299`-clip) decoder text prior is far narrower than the `5.13 MiB` 4-gram LM trained on millions of PT-BR sentences (which caused `4gram + Delib-TextOnly` to regress `4gram_only` by `+0.103 pp` pooled, `p = 0.0194`, especially on `cv_test_clean` `+0.625 pp`).
3. **Strategic implication for `bemtevi v3`:** Invest cloud GPU budget in **better first-pass encoder representations (`4× 40ms + TDT + HybridNorMuonPE + SC-CTC`)** rather than post-hoc `40h` frozen-encoder deliberation heads. If an AED/deliberation decoder is ever revisited, it should be trained jointly end-to-end on the full `8,237h` corpus (hybrid AED+TDT+SC-CTC) so it shapes `H_enc` directly rather than reading a frozen encoder!

---

## Artifacts & Reproducibility

- Pre-registration lock: [`phase6/gate6b_prereg.json`](gate6b_prereg.json), [`phase6/gate6b_prereg.sha256`](gate6b_prereg.sha256)
- Clean-room modules:
  - [`src/bemtevi/v2/phase6_6b_zipformer_unet.py`](../src/bemtevi/v2/phase6_6b_zipformer_unet.py)
  - [`src/bemtevi/v2/phase6_6b_sc_ctc.py`](../src/bemtevi/v2/phase6_6b_sc_ctc.py)
  - [`src/bemtevi/v2/phase6_6b_delib.py`](../src/bemtevi/v2/phase6_6b_delib.py)
  - [`src/bemtevi/v2/phase6_6b_verify.py`](../src/bemtevi/v2/phase6_6b_verify.py)
  - [`src/bemtevi/v2/phase6_6b_track1.py`](../src/bemtevi/v2/phase6_6b_track1.py)
  - [`src/bemtevi/v2/phase6_6b_track2_delib.py`](../src/bemtevi/v2/phase6_6b_track2_delib.py)
  - [`src/bemtevi/v2/phase6_6b_audit.py`](../src/bemtevi/v2/phase6_6b_audit.py)
- Pre-train unit tests: [`phase6/results_6b/unit_tests_6b.json`](results_6b/unit_tests_6b.json)
- Track 6B.1 summary: [`phase6/results_6b/track6b1_summary.json`](results_6b/track6b1_summary.json)
- Track 6B.2 validation lock & blind summary: [`phase6/results_6b/track6b2_val_lock.json`](results_6b/track6b2_val_lock.json), [`phase6/results_6b/track6b2_delib_summary.json`](results_6b/track6b2_delib_summary.json)
- Gzipped per-utterance records: `phase6/results_6b/utts/*.json.gz`
- Independent CPU-only audit: [`phase6/results_6b/audit_6b_cpu.json`](results_6b/audit_6b_cpu.json) & [`phase6/REVIEW_6B.md`](REVIEW_6B.md)
