# Phase 5 — Gate 5C Final Report: Unlabeled PT-BR Speech-JEPA Pretraining (5C.1) & Unsupervised Online Noise TTA (5C.2)

- **Branch:** `phase5-bemtevi-v3`
- **Pre-Registration Lock:** [`phase5/gate5c_prereg.json`](gate5c_prereg.json) — SHA-256 `7658a21270f19ef036bc33b9333955e2bba305d1e9144818d4e82ff9aa6581cf` (committed locally at `8b40f1e` before all GPU runs; local timestamps verified in `phase5/REVIEW_5C.md`, pushed with Gate 5C deliverables).
- **Hardware & Cost:** Strictly local Windows NVIDIA GeForce GTX 1650 (4 GB VRAM), pure FP32, `torch.cuda.set_per_process_memory_fraction(0.78, device=0)` (`peak_vram = 3,066–3,176 MiB < 3,200 MiB` across all 5C.1 fine-tunes; `758 MiB` for 5C.2 TTA), **`$0.00` cloud spend**.
- **License & Clean-Room Compliance:** 100% clean-room PyTorch implementations; **zero** Meta `SpidR 2.0` (`CC-BY-NC-4.0`) checkpoints or downloads; commercial-safe `data/train_v5_clean.jsonl` only with verified **zero audio overlap** against all validation and test manifests.
- **Independent Audit:** Audited CPU-only in [`phase5/REVIEW_5C.md`](REVIEW_5C.md) (`0 CRITICAL`, `1 HIGH`, `5 MEDIUM`, `8 LOW` — all findings independently verified and resolved below).

---

## Executive Verdicts for `bemtevi v3`

| Sub-Gate | Hypothesis Tested | Primary Result (10k Paired Cluster Bootstrap) | Verdict for `bemtevi v3` |
|---|---|---|---|
| **5C.1 — Unlabeled PT-BR Speech-JEPA Pretraining** (`LeVJEPA` vs `LeVJEPA+E2EWAM` vs Clean-Room `SpidR 2.0 + ReJEPA log-cosh`) | Does 4,000-step (`88.9h` seen) unlabeled PT-BR pretraining under this pre-registered recipe beat from-scratch `FastConformerV2ASR` (`41a_g6`) on 40h labeled fine-tune? | **`5c_scratch`:** `70.57%` FP32 / `71.98%` W4A8 3-split mean WER.<br>**All 3 pretrained arms:** near-total blank collapse (`100.00%` mean WER, `+30.08 pp`, `p < 2e-4`), directionally consistent with the `2612.26987` frozen linear CTC probe (where random init ranked #1). Note: `LeVJEPA`/`E2EWAM` suffered representation collapse likely aggravated by unscaled `SIGReg` (missing sample-count factor `N`), while the cause of `SpidR 2.0`'s 40h fine-tune failure remains **undetermined** (see Forensic Note below). | **`DROP`** (for **this pre-registered recipe and implementation**; NOT evidence against speech SSL in general, and does NOT mandate a Post-Norm → Pre-Norm change for Gate 5D without controlled ablations) |
| **5C.2 — Unsupervised Online Speaker & Room TTA** (`tta_ctc_ent_div` vs `tta_adajepa_consist`) on Production `97.9M` `bemtevi v2` (`stage3_rl.pt`) | Can 1–3 step FP32 adaptation on encoder `RMSNorm + G6 bias` (`52,352` params = `0.053%`) reduce unseen speaker/room noise WER without blank collapse or clean regression? | **Locked `val` winner (`tta_ctc_ent_div`, 3 steps, `lr=5e-4`, episodic):**<br>• **Pooled Blind Noisy (`1,209` clips):** `10.99% -> 10.63%` (**`-0.361 pp`**, 95% CI `[-0.513, -0.213]`, **`p < 2e-4`**), `dCER=-0.177 pp` (`p < 2e-4`), `dTC=-0.384 pp` (`p < 2e-4`).<br>• **`fleurs_test_spk` (`909`):** `10.59% -> 10.27%` (**`-0.32 pp`**, **`p < 2e-4`**, Punct F1 `+0.81 pp`).<br>• **`cv_test_spk` (`300`):** `15.25% -> 14.42%` (`-0.83 pp`, `p = 0.052`, non-significant at `α=0.05`; 1 empty baseline clip became an incorrect non-empty output `1 -> 2` word errors).<br>• **`cv_test_clean` (`300`):** `11.61% -> 11.30%` (`-0.31 pp`, `p = 0.386`, no clean regression detected; 95% CI `[-0.99, +0.36]`).<br>• **`0.00%` blank collapse** across all 1,509 blind clips (`118` clips improved / `55` worsened / `1,336` tied), `758 MiB` VRAM, `+804–844 ms/clip` GPU overhead (**`9.2–14.0×`** total per-clip time; `5.35–13.19× RT`). | **`CONDITIONAL`** *(engineering judgment; no numeric TTA promotion cutoff was pre-registered)* — **`PROMOTE`** as opt-in GPU / offline noisy-channel TTA mode; **`DROP`** for latency-bound edge CPU ONNX runtime (`9.2–14.0×` GPU time; CPU latency unmeasured) |

---

## Sub-Gate 5C.1 — Unlabeled PT-BR Speech-JEPA Pretraining Bake-Off (`2` Seeds `42, 43`)

### 1. Data & Leakage Audit (`phase5/results_5c/speech_jepa_5c1_summary.json`)
- Source manifest: `data/train_v5_clean.jsonl` (`269,273` rows; `text` field never accessed, `transcripts_read = False`).
- Excluded manifests checked & filtered: `data/val.jsonl` (`385`), `data/fleurs_test.jsonl` (`909`), `data/cv_test.jsonl` (`300`), and `phase2/subsets/dev_multidomain_16a.jsonl` (`300` — **`300` overlapping audio clips explicitly removed**).
- Clean unlabeled pool after duration filter (`1.5s–18.0s`) and deduplication: **`247,114` unique clips (`486.54h`)**, verified **0 audio-path overlap** (and 0 mid-file PCM duplicate hits) against all validation, dev, and blind test splits.
- Fixed pretraining budget: `4,000` steps (`~88.9h` unlabeled audio seen per seed, identical clip/batch order across all 3 pretrained arms per seed).
- **Implementation Disclosures (Audited in `REVIEW_5C.md` M1, L4):**
  1. `sigreg_epps_pulley_loss` (`phase5_5c_pretrain_ft.py:101–104`) returned the unscaled Epps–Pulley integral without multiplying by sample count `N` (`~500` projected frames/batch), making the `0.08` SIGReg weight ~`500×` weaker than the sample-count-scaled LeJEPA formulation and likely contributing to representation collapse in `5c_levjepa` and `5c_levjepa_e2ewam`.
  2. In `5c_spidr2_logcosh`, overlapping random spans (`build_span_mask`) masked **`~40–42%`** of valid frames on average (vs nominal `50%` target).

### 2. Pre-FT `2612.26987` Guardrail Diagnostics (Before Any 40h Fine-Tuning)
Every arm's pretrained encoder was frozen (`eval()`, `requires_grad=False`) and evaluated on `val_clean` (`385`) and `val_spk` (`385`) for **effective rank (`erank`)**, **temporal modulation ratio** (`mean ||h[t+1]-h[t]||^2 / Var(h)`), **adjacent-frame cosine similarity (`adj_cos`)**, and a **300-step frozen-encoder linear CTC probe** trained on 40h `train_16a_40h.jsonl`:

| Arm (2-Seed Mean, `s42, s43`) | Pretrain Time / Peak VRAM | Pretrain Final Loss | `erank` (`clean` / `spk`) | `modRatio` (`clean`) | `adj_cos` (80ms) | **300-st Frozen Linear CTC Probe (`val_clean` loss / CER / WER)** | **300-st Probe (`val_spk` loss / CER / WER)** | Pre-FT Diagnostic Reading |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`5c_scratch`** (random init) | `0.0m` / `0 MiB` | — | `31.7` / `49.2` | `1.255` | `0.700` | **`5.922` / `96.35%` / `98.96%`** | **`5.984` / `96.87%` / `99.09%`** | Near-identity highway (`cos(stem,enc)=+0.99`) preserves raw Mel acoustics |
| **`5c_levjepa`** (`LeVJEPA`, 75% drop) | `27.2m` / `2,444 MiB` | `0.0109` (`SIGReg 0.106`) | `7.4` / `7.4` | **`0.093`** | **`0.979`** | `6.070` / `100.0%` / `100.0%` | `6.070` / `100.0%` / `100.0%` | Slow-feature collapse (`13×` lower modRatio; unscaled `SIGReg` likely contributed) |
| **`5c_levjepa_e2ewam`** (+5-line rFFT) | `34.5m` / `2,858 MiB` | `0.0324` (`aux1=0, aux2=0`) | **`1.2`** / **`1.1`** | `0.540` | **`0.997`** | `6.122` / `100.0%` / `100.0%` | `6.126` / `100.0%` / `100.0%` | Projector `z=0` saddle collapse (`0.08 * 0.404 = 0.0323`; unscaled `SIGReg` + unnormalized `L_freq`) |
| **`5c_spidr2_logcosh`** (EMA `[2,5,7]` + log-cosh) | **`19.7m`** / **`2,142 MiB`** | `0.2133` | **`61.0`** / **`62.0`** | **`0.875`** | **`0.648`** | `5.999` / `99.64%` / `99.89%` | `6.013` / `99.72%` / `99.95%` | Only non-collapsed SSL arm (`2×` higher `erank`), yet slightly behind random init on linear CTC probe |

> **`2612.26987` Probe Alignment (Directionally Consistent):** Self-prediction loss alone (`0.0109` for `LeVJEPA`, `0.0324` for `LeVJEPA+E2EWAM`, `0.2133` for `SpidR 2.0`) inverted the true ranking. The 300-step frozen linear CTC probe ranked all 4 arms in the exact same order as final fine-tune CTC loss (`scratch 5.922 < SpidR 5.999 < LeVJEPA 6.070 < E2EWAM 6.122`), though all arms sat at `98.6–100.0%` probe WER so the probe was directionally consistent rather than a standalone predictor of total blank collapse.

### 3. End-to-End 40h Labeled Fine-Tune Results (Exact Gate 4.1A `41a_g6` Recipe, 2-Seed Means)

| Arm (`2` seeds `42, 43`) | FP32 `val_clean` normWER (tcWER / pF1) | FP32 `val_spk` normWER | FP32 `dev_md` normWER | **FP32 3-Split Mean** | **W4A8 3-Split Mean** | Pooled 3-Split Bootstrap vs `5c_scratch` (FP32) |
|---|---:|---:|---:|---:|---:|---|
| **`5c_scratch`** (`41a_g6` anchor) | **`66.39%`** (`67.80%` / `16.27%`) | **`71.46%`** | **`73.86%`** | **`70.57%`** | **`71.98%`** | Anchor (exact replication of Gate 4.1A `41a_g6`: `70.52%`) |
| `5c_levjepa` | `100.00%` (`100.00%` / `0.0%`) | `100.00%` | `100.01%` | `100.00%` | `100.00%` | `+30.08 pp` (`[+28.66, +31.50]`, `p < 2e-4`) — near-total blank collapse |
| `5c_levjepa_e2ewam` | `100.00%` (`100.00%` / `0.0%`) | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `+30.08 pp` (`[+28.67, +31.50]`, `p < 2e-4`) — near-total blank collapse |
| `5c_spidr2_logcosh` | `100.00%` (`100.00%` / `0.0%`) | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `+30.08 pp` (`[+28.67, +31.50]`, `p < 2e-4`) — near-total blank collapse |

*(Fine-tune peak VRAM across all 8 runs was **`3,066–3,176 MiB`** — max `5c_spidr2_logcosh_s42` at `3,176 MiB`, strictly `< 3,200 MiB`. Note: `5c_levjepa_s42` emitted non-empty text on `21/300` FP32 and `75/300` W4A8 `dev_multidomain` clips while remaining at `~100%` WER, hence "near-total blank collapse".)*

### 4. Forensic Diagnostics & Open Root-Cause Hypothesis (`src/bemtevi/v2/phase5_5c_forensics.py` → `phase5/results_5c/speech_jepa_5c1_forensics.json`)
Reproducible CPU-only step-1 measurements on fixed batch `data/val.jsonl[0:4]`:

| Checkpoint (s42 / s43) | `cos(stem, enc)` | `adj_cos` (80ms) | `blocks.last.mixer.pw_out` `absmean` | `g_stem_out_proj` norm | `g_b0` / `g_b7` (`attn.wq` \| **full block**) | `g_ctc_head` norm |
|---|---:|---:|---:|---:|---:|---:|
| **`5c_scratch`** | `+0.990 / +0.988` | `0.657 / 0.742` | `0.0040 / 0.0040` (`1.0×`) | `8.94 / 12.22` | `0.018/0.026` \| **`1.83 / 1.72`** (s42); **`3.26 / 3.59`** (s43) | `8.26 / 12.61` |
| **`5c_spidr2_logcosh`** | `+0.080 / +0.081` | `0.623 / 0.677` | `0.0694 / 0.0694` (`17.3×`) | `0.056 / 0.083` (`~50–170×↓`, batch-dep.) | `0.004/0.026` \| **`0.052 / 1.28`** (s42); **`0.094 / 1.38`** (s43) | `7.88 / 8.73` |
| **`5c_levjepa`** | `+0.489 / +0.451` | `0.978 / 0.977` | `0.0382 / 0.0408` (`10×`) | `0.0005 / 0.0032` | `0.0003/0.013` \| **`0.015 / 1.44`** (s42); **`0.088 / 1.77`** (s43) | `14.13 / 12.93` |
| **`5c_levjepa_e2ewam`** | `+0.679 / +0.646` | `0.996 / 0.997` | `0.0510 / 0.0500` (`12.6×`) | `0.103 / 0.111` | `0.000/0.000` (`attn.wq` only) \| **`0.075 / 0.41`** (s42); **`0.077 / 0.39`** (s43) | `16.49 / 19.48` |
| **Counter-example: Prod `97.9M` `stage3_rl.pt`** | **`+0.077`** (init `+0.978`) | — | **`0.0389`** (`13.82×` init `0.0028`) | — | — | *(works at `11.61%` CV17 WER!)* |

**Why the `5c_spidr2_logcosh` 40h fine-tune failure remains UNDETERMINED (Audit Finding H1):**
- Although `5c_spidr2_logcosh` exhibits low `cos(stem, enc) = 0.08`, `17.3×` residual output weight growth, and `~50–170×` smaller step-1 stem CTC gradient norm, **three independent counter-examples falsify "Post-Norm + Muon vanishing stem gradient" as a proven root cause:**
  1. The working production `97.9M` `stage3_rl.pt` model (same Post-Norm `FastConformerV2Block`) has nearly identical `cos(stem, enc) = +0.077` and `13.82×` `blocks.15.mixer.pw_out` growth.
  2. Both `AdamW` (stem) and `Muon` (encoder block matrices) normalize step magnitudes, largely canceling uniform gradient scale differences.
  3. An independent CPU CTC overfit check on 12 training clips (`REVIEW_5C.md` H1) showed `5c_spidr2_logcosh_s42` converges normally (`loss 16.60 -> 0.001` in 100 steps with full stem movement).
- **Verdict & Scope:** **`DROP` 5C.1 for `bemtevi v3`** under the pre-registered recipe and implementation. Do **NOT** extrapolate a Post-Norm → Pre-Norm mandate for Gate 5D from this failure; if SSL is ever revisited in the future, first (a) add the sample-count factor `N` to `SIGReg` and re-tune its weight for `LeVJEPA`/`E2EWAM`, and (b) run controlled 1-factor-at-a-time ablations on `SpidR 2.0` fine-tuning (lower encoder LR, head-only warmup, RNN-T vs CTC interaction, and Pre-Norm ablation).

---

## Sub-Gate 5C.2 — Unsupervised Online Test-Time Adaptation (TTA) on Production `97.9M` `bemtevi v2`

### 1. Setup & Strict Anti-Leakage Discipline
- **Model:** Exact production `97.9M` FP32 `bemtevi v2` checkpoint (`phase4/ckpts_v2/runs/bemtevi_v2_98m_stage3_rl/stage3_rl.pt`, `folded_k=63`, `use_g6_attn_gate=True`).
- **Adapted Subset:** Only encoder `RMSNorm` weights + `G6` attention gate biases (**`52,352` params = `0.053%`** of `97.86M`), with gradient checkpointing enabled during TTA backward passes (**`peak_vram = 758 MiB`**, well under `< 2.6 GB`).
- **Validation-Only Tuning:** All 9 episodic configs (`tta_none` + `{tta_ctc_ent_div, tta_adajepa_consist}` × `steps ∈ {1, 3}` × `lr ∈ {5e-4, 2e-3}`) plus the 10-clip persistent-room streaming control (`val_spk_session10`) were tuned **strictly on `val_clean` (`385`) + `val_spk` (`385`)** with zero blind test access.

### 2. Validation Sweep (`val_clean`, `val_spk`, `385` clips each) — `phase5/results_5c/tta_val_sweep.json`

| Config (Episodic Reset) | `val_clean` WER (Δ vs none, `p`) | `val_spk` WER (Δ vs none, `p`) | Blank Collapse (`clean`/`spk`) | Latency Overhead (`ms/clip`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `tta_none` (baseline) | `8.12%` (`98.7 ms/clip`) | `9.46%` (`98.0 ms/clip`) | `0.0% / 0.0%` | `0.0 ms` | `734 MiB` |
| `tta_ctc_ent_div_st1_lr0.0005` | `7.99%` (`-0.13 pp`, `p=0.019`) | `9.39%` (`-0.07 pp`, `p=0.276`) | `0.0% / 0.0%` | `+321.3 ms` | `756 MiB` |
| `tta_ctc_ent_div_st1_lr0.002` | `8.00%` (`-0.12 pp`, `p=0.268`) | `9.32%` (`-0.14 pp`, `p=0.195`) | `0.0% / 0.0%` | `+319.9 ms` | `756 MiB` |
| **`tta_ctc_ent_div_st3_lr0.0005` (LOCKED)** | **`8.02%`** (`-0.10 pp`, `p=0.198`) | **`9.26%`** (**`-0.20 pp`**, **`p=0.048`**) | **`0.0% / 0.0%`** | **`+843.0 ms`** | **`756 MiB`** |
| `tta_ctc_ent_div_st3_lr0.002` | `7.96%` (`-0.16 pp`, `p=0.240`) | `9.37%` (`-0.09 pp`, `p=0.580`) | `0.0% / 0.0%` | `+845.4 ms` | `756 MiB` |
| `tta_adajepa_consist_st1_lr0.0005` | `8.08%` (`-0.04 pp`, `p=0.187`) | `9.42%` (`-0.04 pp`, `p=0.247`) | `0.0% / 0.0%` | `+332.5 ms` | `756 MiB` |
| `tta_adajepa_consist_st1_lr0.002` | `8.11%` (`-0.01 pp`, `p=0.931`) | `9.48%` (`+0.02 pp`, `p=0.914`) | `0.0% / 0.0%` | `+328.8 ms` | `756 MiB` |
| `tta_adajepa_consist_st3_lr0.0005` | `8.11%` (`-0.01 pp`, `p=0.920`) | `9.40%` (`-0.06 pp`, `p=0.215`) | `0.0% / 0.0%` | `+880.6 ms` | `758 MiB` |
| `tta_adajepa_consist_st3_lr0.002` | `8.15%` (`+0.03 pp`, `p=0.841`) | `9.46%` (`+0.00 pp`, `p=1.000`) | `0.0% / 0.0%` | `+878.0 ms` | `758 MiB` |

### 3. Persistent-Room 10-Clip Session Control (`val_spk_session10`, `385` clips)

| Mode (`st=3, lr=5e-4`) | Norm WER (Δ vs none) | 10k Bootstrap `p` | Norm CER | Blank Collapse |
|---|---:|---:|---:|---:|
| `s10_tta_none` | `9.62%` | — | `4.78%` | `0.0%` |
| **`s10_tta_ctc_ent_div` (episodic)** | **`9.31%` (`-0.31 pp`)** | **`0.0058`** | **`4.64%`** | **`0.0%`** |
| `s10_tta_ctc_ent_div` (streaming 10-clip) | `9.49%` (`-0.13 pp`) | `0.1482` | `4.71%` | `0.0%` |
| `s10_tta_adajepa_consist` (episodic) | `9.48%` (`-0.14 pp`) | **`0.0428`** | `4.73%` | `0.0%` |
| `s10_tta_adajepa_consist` (streaming 10-clip) | `9.57%` (`-0.05 pp`) | `0.4292` | `4.74%` | `0.0%` |

- **Key finding:** Both `tta_ctc_ent_div` (`-0.31 pp, p=0.0058`) and `tta_adajepa_consist` (`-0.14 pp, p=0.0428`) significantly beat `tta_none` on persistent-room noise, with **episodic reset outperforming 10-clip streaming** because `val.jsonl` mixes different speakers inside each 10-clip window (so episodic reset adapts cleanly to both speaker timbre and room acoustics without cross-speaker drift).

### 4. Locked Blind Verification (`1,509` Blind Clips, Single `val` Winner Only, Zero Test Tuning) — `phase5/results_5c/tta_blind_results.json`

| Blind Split (`n` clips) | `tta_none` Norm WER (tcWER / CER / pF1) | **Locked `tta_ctc_ent_div` (`st3, lr=5e-4`)** | **Δ Norm WER (`95% CI`, `p`)** | Δ CER / Δ tcWER | Collapse (`empty` base→TTA) | Latency Overhead (`ratio`, `xRT` GPU) |
|---|---:|---:|---:|---:|---:|---:|
| `cv_test_clean` (`300`) | `11.61%` (`19.77%` / `4.40%` / `61.90%`) | `11.30%` (`19.40%` / `4.18%` / `62.56%`) | `-0.31 pp` (`[-0.99, +0.36]`, `p=0.3858`, ns) | `-0.22` / `-0.37 pp` (ns) | **`0.00%`** (`0 → 0`) | `+803.9 ms/clip` (`14.0×`, `5.36× RT`) |
| `cv_test_spk` (`300`) | `15.25%` (`23.29%` / `5.87%` / `56.23%`) | `14.42%` (`22.66%` / `5.55%` / `56.42%`) | `-0.83 pp` (`[-1.67, +0.00]`, `p=0.0520`, ns) | `-0.32` / `-0.63 pp` (ns) | **`0.00%`** (`1 → 0`* ) | `+803.9 ms/clip` (`13.6×`, `5.35× RT`) |
| `fleurs_test_spk` (`909`) | `10.59%` (`13.27%` / `5.26%` / `72.91%`) | **`10.27%`** (`12.91%` / `5.09%` / **`73.72%`**) | **`-0.32 pp`** (`[-0.46, -0.18]`, **`p < 2e-4`**) | **`-0.16`** / **`-0.36 pp`** (`p < 2e-4`) | **`0.00%`** (`0 → 0`) | `+844.0 ms/clip` (`9.2×`, `13.19× RT`) |
| **Pooled Blind Noisy (`1,209`, 646 clusters)** | **`10.99%`** (`14.11%` tc / `5.31%` CER) | **`10.63%`** (`13.73%` tc / `5.13%` CER) | **`-0.361 pp`** (`[-0.513, -0.213]`, **`p < 2e-4`**) | **`-0.177`** / **`-0.384 pp`** (`p < 2e-4`) | **`0.00%`** (`1 → 0`*) | `+834 ms/clip` (`9.2–13.6×`, `758 MiB` VRAM) |

*\*Audit disclosure (`REVIEW_5C.md` M2): on `cv_test_spk` index `244` (`ref = "Sales"`), `tta_none` emitted empty `""` (`1` word error) while TTA emitted an incorrect non-empty hallucination `"Imagina mesmo."` (`2` word errors). Clip-level error tally across all 1,509 blind clips: **`118` improved / `55` worsened / `1,336` tied** (`14` improved / `8` worsened on `cv_test_clean`, `26/15` on `cv_test_spk`, `78/32` on `fleurs_test_spk`). Exact baseline parity: `tta_none` FP32 `cv_test_clean = 11.61%` (`19.77%` tc) and `cv_test_spk = 15.25%` (`23.29%` tc) match Gate 5B `phase5/fp32_vs_qat_blind_gap.json` to `0.00 pp` (that file has no FP32 `fleurs_test_spk`).*

### 5. Honest Engineering Assessment & `bemtevi v3` Recommendation
- **What worked:** Non-blank CTC entropy minimization + marginal token diversity + blank-mass conservation (`tta_ctc_ent_div`, `3` steps, `lr=5e-4`, adapting only `0.053%` encoder RMSNorm + G6 gate bias params) achieved **lower point-estimate WER on all three blind splits, with statistically significant gains on `fleurs_test_spk` (`-0.32 pp`, `p < 2e-4`, Punct F1 `+0.81 pp`) and pooled blind noisy (`-0.361 pp`, `p < 2e-4`), `0.00%` blank collapse, and no clean regression detected (`cv_test_clean`: `-0.31 pp`, 95% CI `[-0.99, +0.36]`, `p = 0.386`)**. Relative to the FP32 greedy baseline's clean-to-noisy gaps (`3.64 pp` on CV17, `1.46 pp` on FLEURS), the point-estimate noisy WER reductions correspond to **`22.8%`** of CV17's FP32 gap and **`21.9%`** of FLEURS's FP32 gap (because TTA also improves clean CV17 `11.61% -> 11.30%`, the CV17 clean-to-noisy gap itself narrows from `3.64 -> 3.12 pp`, `14.3%`).
- **Why `CONDITIONAL` (engineering judgment; not default edge CPU):** Each clip requires 3 encoder backward passes, increasing total per-clip GPU time **`9.2–14.0×`** (`+804–844 ms/clip` on GTX 1650 FP32 -> `5.35–13.19× RT`, `758 MiB` VRAM; CPU latency unmeasured). That makes it practical as an **opt-in `--tta` / high-accuracy GPU noisy-channel mode**, while default edge CPU WER improvements should come from Gate 5M.2 (`3f_champion` neural rescorer) and Gate 5D (`40ms` stem, `TDT`, etc.).
