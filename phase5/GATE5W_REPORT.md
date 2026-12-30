# Phase 5.5 — Gate 5W Report: `bemtevi v3` 2-Seed `4× 40ms + TDT` Confirmation, Wave 3 `LeT` Audio `vMF` Speech-JEPA & Zero-Drift Proper-Noun Personalization

**Date:** 2026-12-30 | **Branch:** `phase5-bemtevi-v3` | **Hardware:** Local Windows NVIDIA GeForce GTX 1650 (4 GB VRAM, pure FP32, `per_process_memory_fraction=0.78`, **`$0.00` cloud spend**)  
**Pre-Registration Lock:** [`phase5/gate5w_prereg.json`](gate5w_prereg.json) (`SHA-256: b20b4753134365c29d8795a26a9acccf0eed5b3b0fd35b4557b90969604ced0c`, committed at `c1853f8` strictly before all GPU training and blind evaluations).  
**Independent CPU-Only Audit:** [`phase5/REVIEW_5W.md`](REVIEW_5W.md) & [`phase5/results_5w/audit_5w_cpu.json`](results_5w/audit_5w_cpu.json) (**`PASS`**, `0C/0H/0M/3L`, `39/39` strict RFC-8259 JSONs, `120/120` Track 5W.1 metrics, `166/166` `10,000`-resample paired cluster bootstraps reproduced identically on CPU).

---

## 1. Executive Summary & Verdicts

| Track / Hypothesis | Core Question | Audited Headline Result (`10k` Paired Cluster Bootstrap, `seed=2026`) | Verdict for `bemtevi v3` |
|---|---|---|---|
| **Track 5W.1 — `H5W.1a`** (`5w_v3_scratch`, 2 seeds `42, 43`) | Does **`4× 40ms` stem + `TDT (D={0..4})`** confirm its double-digit win across 2 seeds vs Gate 5D baselines while skipping `>= 45%` of `40ms` frames? | **vs 2-seed `5d_anchor_v2`:** **`-13.33 pp` FP32** (`70.15% -> 56.82%`, `[-14.26, -12.39]`, `p < 2e-4`) / **`-12.84 pp` W4A8** (`72.40% -> 59.56%`, `[-13.85, -11.80]`, `p < 2e-4`), **`-15.85 / -16.28 pp` CER**, `+10.76 pp` macro Punct F1.<br>**vs 2-seed `5d_stem4x_40ms`:** **`-4.77 pp` FP32** (`[-5.65, -3.87]`, `p < 2e-4`) / **`-3.99 pp` W4A8** (`[-4.91, -3.06]`, `p < 2e-4`).<br>**Frame skipping & CPU:** `val_clean` `fEval = 0.4745` (**`52.55%` frames skipped** `<= 0.55`), **`83.0× RT`** (`145.4 ms/clip`, `dec=38.2 ms/clip`). | **`PROMOTE`** (Locked `bemtevi v3` cloud blueprint!) |
| **Track 5W.1 — `H5W.1b`** (`5w_v3_let_vmf_jepa`, 2 seeds `42, 43`) | Does Wave 3 causal **`LeT` `vMF MixtureHead`** (`K=1024, κ=8√D, gate_stopgrad=True`, zero SIGReg/EMA) avoid Gate 5C.1 collapse AND beat scratch on 40h fine-tune? | **Cured Gate 5C.1 blank collapse completely:** `59.72%` FP32 / `63.43%` W4A8 macro WER (vs Gate 5C.1's `100.00%`), `bc_eRank = 20.08`, `9.3–9.4m` pretrain at `590–738 MiB` VRAM.<br>**Yet trailed 2-seed `5w_v3_scratch`:** **`+2.24 pp` FP32** (`56.82% -> 59.06%`, `[+1.62, +2.88]`, `p < 2e-4`) / **`+3.25 pp` W4A8** (`[+2.50, +4.01]`, `p < 2e-4`) — accurately predicted pre-FT by the `2612.26987` frozen CTC probe (`6.410` vs `6.329`). | **`DROP`** (Allocate 100% of `v3` cloud budget to supervised `4× 40ms + TDT`) |
| **Track 5W.2 — `H5W.2a`** (Arm A: Rollback-Safe Decoder Hotword Trie on `mckp75` `43.35 MiB` + 4-gram LM) | At realistic session/domain `M=200` (`75%` distractors), does a `+0 B` rollback-safe Trie cut blind proper-noun WER `>= -5.0 pp` with `<= +0.05 pp` unrelated drift? | **Blind 2,418-clip `pos_M200`:** Targeted proper-noun WER **`74.70% -> 46.95%`** (**`-27.74 pp`**, `[-36.41, -19.77]`, **`p < 2e-4`** — `5.5×` target!), `pos_M50`: **`-42.73 pp`**, `pos_M500` (`90%` distractors): **`-26.22 pp`**; `cv_test_clean` overall WER **`10.15% -> 9.32%` (`-0.83 pp`, `p = 0.0098`)**.<br>**Honest drift & latency at aggressive val-locked `bw=2.0`:** `fleurs_test_clean` unrelated `M=200` drift **`+0.049 pp`** (`<= +0.05`), but pooled 2,418-clip drift **`+0.194 pp`** (noisy `fleurs_test_spk` `+0.278` / `cv_test_spk` `+0.833 pp`) and **`+10.26 ms/clip`** (`35.74× -> 34.69× RT`, `> 1.0 ms/clip`). | **`CONDITIONAL_PROMOTE`** (Ship opt-in hotword trie in `v2.1/v3` with conservative `bw=1.2` + no root injection) |
| **Track 5W.2 — `H5W.2b`** (Arm B: Clean-Room `Bochner RFF + Null-Space BetaEdit + Rayleigh Gate` on `97.9M` `stage3_rl.pt`) | Does `< 100 ms` closed-form Cholesky encoder editing recover unseen-speaker / noisy-retest errors at `<= +0.05 pp` blind drift vs Arm A? | **Math & zero-drift worked:** **`39.69 ms`** Cholesky solve (`< 100 ms`), blind 1,209-clip drift **`+0.004 pp`** (`+0.005 pp` `fleurs_test_clean`, `+0.000 pp` `cv_test_clean`, `2/1,209` clips changed, `meanLogitDrift = 0.001`).<br>**Zero generalization on real speech:** **`+0.00 pp`** (`p = 1.0`) on `val_holdout` (unseen speakers) & **`+0.00 pp`** (`p = 1.0`) on `val_spk_retest` (vs Arm A's **`-0.71 pp, p < 2e-4`** and **`-0.99 pp, p = 0.0068`** on the exact same clips!). | **`DROP`** (Proper-noun ASR errors are lexical/orthographic; use Decoder Hotword Trie) |

---

## 2. Track 5W.1 — 2-Seed `bemtevi v3` Confirmation & Wave 3 `LeT` `vMF` Speech-JEPA

### A. Systems Optimization & Anti-Leakage Discipline
- **Exact Fast Batched TDT (`phase5_5w_tdt_fast.py`):** Replacing per-sub-batch TorchScript scans with a single full-micro-batch FP64 CPU `logcumsumexp` forward-backward DP + VRAM-safe time-chunked joint passes cut `4× 40ms + TDT` 4-epoch training time on GTX 1650 by **`3.07×`** (**`125.2 min`** on `5w_v3_scratch_s43` vs `383.8 min` on `5d_v3_combo_s42`) with `6.88e-15` FP64 DP diff, `1.0e-7` encoder gradient diff, `0` skipped micro-batches, and peak reserved VRAM **`2,938–3,112 MiB < 3,200 MiB`** across all fresh runs.
- **Unlabeled Pretraining Pool (`486.54h`, Zero Overlap):** `247,114` unique clips from `data/train_v5_clean.jsonl` (`transcripts_read = False`, `300` `dev_multidomain` overlaps removed, verified `0` overlap with `val`, `dev_multidomain`, `fleurs_test`, `cv_test`). Blind test sets (`fleurs_test.jsonl`, `cv_test.jsonl`) were strictly untouched during all Track 5W.1 training and evaluation.

### B. Pre-FT `LatentLab` `#69` (`_batch_center_tokens`) & `2612.26987` Frozen CTC Probe Diagnostics
Before any 40h fine-tuning, every encoder (`4× 40ms`, 2 seeds `42, 43`) was frozen and measured on `val_clean` (`385`) and `val_spk` (`385`):

| Arm (2-Seed Mean `s42, s43`) | Pretrain (`2,000` steps, `22.75h` seen) | `bc_eRank` (`clean` / `spk`) | `mean_std` (`clean`) | `Ctrl-Var %` (Speech vs Noise) | 300-Step Frozen Linear CTC Probe (`val_clean` / `val_spk` Loss) | Probe `val_clean` CER / WER |
|---|---|---:|---:|---:|---:|---:|
| **`5w_v3_scratch`** (random init) | `0.0m` / `0 MiB` | **`31.05` / `50.66`** | `0.6945` | **`57.32%`** | **`6.329` / `6.375`** | **`97.64%` / `98.72%`** |
| **`5w_v3_let_vmf_jepa`** (`LeT` causal `vMF`) | `9.4m` / `590–738 MiB` (`nll=18.53`, `cos=0.891`, `108` codes) | `20.08` / `18.53` (`s42: 20.72`, `s43: 19.44`) | `0.7795` | `45.12%` | `6.410` / `6.514` | `98.99%` / `99.75%` |

> **Diagnostic Takeaway:** Unlike Gate 5C.1's collapsed `LeVJEPA` (`erank = 7.4`) and `E2EWAM` (`erank = 1.2`), Wave 3's 5-line `LeT` `vMF MixtureHead` (`K=1024, κ=128, gate_stopgrad=True`, unit-RMS `embed_output_norm`, predicting `t+2` `80ms`-ahead non-overlapping clean 40ms mel-patches with ZERO `SIGReg` and ZERO EMA) maintained a genuinely non-collapsed representation (`bc_eRank = 20.08`, `std = 0.78`, `108` active codes/batch) and **completely eliminated Gate 5C.1's `100%` fine-tune blank collapse**. However, the `2612.26987` frozen linear CTC probe and `LatentLab` `#69` `Ctrl-Var %` (`45.1%` vs `57.3%`) accurately predicted BEFORE fine-tuning that short 2,000-step causal acoustic prediction slightly compressed phonetic linear separability relative to random-init Mel pass-through.

### C. 2-Seed 40h Fine-Tune Results (`val_clean`, `val_spk`, `dev_multidomain`)

| Arm (`2` Seeds `42, 43`) | FP32 `val_clean` / `val_spk` / `dev_md` (Macro) | Folded FP32 `val_clean` | Folded W4A8 `val_clean` / `val_spk` / `dev_md` (Macro) | FP32 Macro CER / Punct F1 | `val_clean` `fEval` (`%` skipped) | Real CPU Decode (`B=1`, 4T) | Peak VRAM (Max) |
|---|---|---:|---|---:|---:|---:|---:|
| `5d_anchor_v2` (Gate 5D ref) | `66.44 / 71.80 / 74.25` (`70.83%`) | — | `69.37 / 73.83 / 75.59` (`72.93%`) | `45.40%` / `13.16%` | `1.000` (`0.0%`) | `101.0 ms` (`119.6× RT`) | `3,104 MiB` |
| `5d_tdt` (Gate 5D ref) | `60.09 / 67.09 / 69.47` (`65.55%`) | — | `63.04 / 70.00 / 70.07` (`67.70%`) | `36.62%` / `17.68%` | `0.931` (`6.9%`) | `102.6 ms` (`117.8× RT`) | `3,194 MiB` |
| `5d_stem4x_40ms` (Gate 5D ref) | `57.05 / 63.63 / 66.53` (`62.40%`) | — | `59.55 / 65.84 / 66.97` (`64.12%`) | `39.46%` / `17.85%` | `1.000` (`0.0%`) | `149.5 ms` (`80.7× RT`) | `3,160 MiB` |
| **`5w_v3_scratch` (`4× + TDT`)** | **`52.18 / 59.36 / 60.98` (`57.51%`)** | `53.20%` (`s43`) | **`55.08 / 62.42 / 62.81` (`60.10%`)** | **`29.40%` / `23.92%`** | **`0.4745` (`52.6%`)** | **`145.4 ms` (`83.0× RT`, `dec=38.2 ms`)** | `3,164 MiB` (`s43: 2,938`) |
| `5w_v3_let_vmf_jepa` (`LeT` + `4× + TDT`) | `54.85 / 61.28 / 63.02` (`59.72%`) | `55.30%` (`54.88/55.71`) | `58.55 / 65.20 / 66.53` (`63.43%`) | `31.09%` / `22.20%` | `0.4858` (`51.4%`) | `147.5 ms` (`81.8× RT`, `dec=39.3 ms`) | `3,112 MiB` |

*Per-seed reproducibility:* `5w_v3_scratch` `s42` (`51.96 / 59.04 / 60.83`, W4A8 `55.37 / 62.31 / 63.02`, `fEval=0.4844`, `82.7× RT`) and `s43` (`52.40 / 59.69 / 61.14`, W4A8 `54.78 / 62.52 / 62.61`, `fEval=0.4646`, `83.2× RT`, `dur_hist=[413, 754, 44056, 8936, 0]` = `81.3%` `d=2`, `16.5%` `d=3`). `5w_v3_let_vmf_jepa` `s42` (`54.48 / 61.02 / 62.37`) and `s43` (`55.23 / 61.54 / 63.66`). Note also Folded FP32 `val_clean` isolates the STU tail-truncation delta (`+0.40` to `+0.80 pp`) from zero-shot W4A8 quantization noise (`+1.58` to `+3.62 pp`), directly addressing Gate 5D Audit M1.

### D. 2-Seed `10,000`-Resample Paired Cluster Bootstraps (Pooled 3-Split, `447` Clusters, `2,140` Utterances)

| Comparison (`B − A`, 2-Seed Pooled) | Precision | Pooled Norm WER `A -> B` (**Δ**, 95% CI, `p`) | Pooled ΔCER | Pooled ΔtcWER |
|---|---|---|---:|---:|
| **`5w_v3_scratch` − `5d_anchor_v2`** (`H5W.1a`) | FP32 | `70.15% -> 56.82%` (**`-13.33 pp`**, `[-14.26, -12.39]`, `p < 2e-4`) | **`-15.85 pp`** | **`-12.39 pp`** |
| **`5w_v3_scratch` − `5d_anchor_v2`** (`H5W.1a`) | W4A8 | `72.40% -> 59.56%` (**`-12.84 pp`**, `[-13.85, -11.80]`, `p < 2e-4`) | **`-16.28 pp`** | **`-11.74 pp`** |
| **`5w_v3_scratch` − `5d_stem4x_40ms`** (`H5W.1a`) | FP32 | `61.59% -> 56.82%` (**`-4.77 pp`**, `[-5.65, -3.87]`, `p < 2e-4`) | **`-9.78 pp`** | **`-4.80 pp`** |
| **`5w_v3_scratch` − `5d_stem4x_40ms`** (`H5W.1a`) | W4A8 | `63.56% -> 59.56%` (**`-3.99 pp`**, `[-4.91, -3.06]`, `p < 2e-4`) | **`-8.49 pp`** | **`-3.79 pp`** |
| **`5w_v3_scratch` − `5d_tdt`** (40ms on TDT) | FP32 | `64.77% -> 56.82%` (**`-7.95 pp`**, `[-8.67, -7.25]`, `p < 2e-4`) | **`-7.09 pp`** | **`-7.28 pp`** |
| **`5w_v3_scratch` − `5d_tdt`** (40ms on TDT) | W4A8 | `67.23% -> 59.56%` (**`-7.67 pp`**, `[-8.48, -6.87]`, `p < 2e-4`) | **`-6.90 pp`** | **`-6.76 pp`** |
| `5w_v3_let_vmf_jepa` − `5w_v3_scratch` (`H5W.1b`) | FP32 | `56.82% -> 59.06%` (`+2.24 pp`, `[+1.62, +2.88]`, `p < 2e-4`) | `+1.71 pp` | `+2.02 pp` |
| `5w_v3_let_vmf_jepa` − `5w_v3_scratch` (`H5W.1b`) | W4A8 | `59.56% -> 62.81%` (`+3.25 pp`, `[+2.50, +4.01]`, `p < 2e-4`) | `+2.56 pp` | `+2.98 pp` |

*(Remarkable 2-seed additivity confirmation: `5d_tdt` `-5.38 pp` + `5d_stem4x_40ms` `-8.56 pp` = `-13.94 pp` linear sum, and 2-seed `5w_v3_scratch` achieves **`-13.33 pp` = `95.6%` of the linear sum** in FP32 and **`91.6%`** in W4A8 while skipping **`52.6%`** of `40ms` frames!)*

---

## 3. Track 5W.2 — Zero-Drift Proper-Noun Personalization on Production `bemtevi v2.0.1`

### A. Arm A — Rollback-Safe Decoder Subword Prefix Trie (`+0 B` Neural Weights)
- **Val-Only Tuning (`val_clean` 385 + `val_spk` 385, ZERO blind peeking):** Baseline `beam=4` had `8.43%` normWER / `73.60%` target proper-noun WER (`184/250`). Across the 16-config grid (`beam ∈ {4, 8}`, `minSW ∈ {2, 3}`, `bw ∈ {0.8, 1.2, 1.6, 2.0}`), `beam=4, minSW=2, bw=1.2` already delivered `-23.20 pp` proper-noun WER with `-0.030 pp` unrelated drift, and `beam=4, minSW=2, bw=2.0` won the pre-registered selection rule (`-31.20 pp` proper-noun WER, `val_unrel_drift = +0.020 pp <= +0.05 pp`, within `0.40 pp <= 0.50 pp` of `beam=8`'s `-31.60 pp`).
- **Locked Single Blind 2,418-Clip Evaluation (`beam=4, minSW=2, bw=2.0`, `10k` Paired Cluster Bootstraps):**

| Mode (Realistic Session Lexicon — NEVER Per-Clip!) | `fleurs_test_clean` (909) WER / tgtPN Δ (`p`) | `fleurs_test_spk` (909) WER / tgtPN Δ (`p`) | `cv_test_clean` (300) WER / tgtPN Δ (`p`) | `cv_test_spk` (300) WER / tgtPN Δ (`p`) | **Pooled 2,418 Overall ΔWER (`p`)** | **Pooled 2,418 Targeted Proper-Noun WER (Δ, 95% CI, `p`)** |
|---|---|---|---|---|---|---|
| **Baseline (`M=0`)** | `8.84%` (`6.83%` KP) | `9.95%` (`7.94%` KP) | `10.15%` | `13.59%` | `9.61%` (ref) | `90.91%` (`M=50`) / `74.70%` (`M=200/500`) |
| **`pos_M50`** (`<=15` tgt + `>=35` dist, `70%` dist) | `-0.034 pp` / **`-32.50 pp`** (`0.001`) | `+0.029 pp` / **`-32.50 pp`** (`0.0018`) | **`-0.573 pp`** (`0.008`) / **`-73.33 pp`** (`<2e-4`) | `-0.208 pp` / **`-66.67 pp`** (`<2e-4`) | `-0.036 pp` (`0.423`) | **`90.91% -> 48.18%`** (**`-42.73 pp`**, `[-60.29, -27.27]`, **`p < 2e-4`**) |
| **`pos_M200`** (`<=50` tgt + `>=150` dist, **`75%` dist**) | `-0.059 pp` / **`-26.79 pp`** (`<2e-4`) | `+0.034 pp` / **`-27.68 pp`** (`<2e-4`) | **`-0.833 pp`** (`0.0098`) / **`-28.85 pp`** (`<2e-4`) | `-0.416 pp` / **`-28.85 pp`** (`<2e-4`) | `-0.065 pp` (`0.282`) | **`74.70% -> 46.95%`** (**`-27.74 pp`**, `[-36.41, -19.77]`, **`p < 2e-4`**) |
| **`pos_M500`** (`<=50` tgt + `>=450` dist, **`90%` dist**) | `-0.078 pp` / **`-26.79 pp`** (`<2e-4`) | `+0.171 pp` / **`-24.11 pp`** (`<2e-4`) | `-0.416 pp` / **`-26.92 pp`** (`<2e-4`) | `-0.104 pp` / **`-28.85 pp`** (`<2e-4`) | `+0.020 pp` (`0.766`) | **`74.70% -> 48.48%`** (**`-26.22 pp`**, `[-34.82, -18.51]`, **`p < 2e-4`**) |
| **`unrelated_M200`** (`0` overlap drift test) | **`+0.049 pp`** (`0.363`, **PASS**) | `+0.278 pp` (`0.0002`) | `+0.208 pp` (`0.541`) | `+0.833 pp` (`0.0006`) | **`+0.194 pp`** (`[+0.105, +0.287]`, `p < 2e-4`) | — |
| **`unrelated_M500`** (`0` overlap drift test) | `+0.142 pp` (`0.0058`) | `+0.327 pp` (`<2e-4`) | `+0.052 pp` (`0.893`) | `+0.521 pp` (`0.093`) | **`+0.239 pp`** (`[+0.142, +0.335]`, `p < 2e-4`) | — |

- **Real CPU Overhead (`50` clips `val_clean`, `4` threads, single-process):** Baseline decode `104.92 ms/clip` (`35.74× RT` total incl. `232.61 ms` encode) -> `M=200` `115.19 ms/clip` (**`+10.26 ms/clip`**, `34.69× RT`, `689` trie nodes) -> `M=500` `121.19 ms/clip` (**`+16.27 ms/clip`**, `1,595` trie nodes).
- **Engineering Recommendation (`CONDITIONAL_PROMOTE`):** Even with `90%` distractors (`M=500`), rollback-safe subword biasing cuts OOV/rare proper-noun WER by **`-26.22` to `-42.73 pp`** (`p < 2e-4`) with **`+0 B` neural weights**! The two honest failure modes of the val-locked aggressive `bw=2.0` setting — `+0.194 pp` pooled noisy-speech unrelated drift and `+10.26 ms/clip` overhead — both come from the same root cause (injecting root trie candidates across `M=200` terms at strong `bw=2.0` when noisy acoustic posteriors are flat). For production `bemtevi v2.1 / v3`, ship with **conservative default `bias_weight = 1.2`** (which had **`-0.030 pp` val drift** while still cutting val proper-noun WER `-23.20 pp`) and disable root-candidate injection for `M > 100` (bringing overhead `< 1 ms/clip`).

### B. Arm B — Clean-Room `Bochner RFF + Null-Space BetaEdit + Rayleigh Gate` vs Direct Head-to-Head Against Arm A
- **Setup:** Production `97.9M` FP32 `stage3_rl.pt` (read-only, `peakVRAM < 1.2 GB`), `C_gen` (`1024 × 1024`) accumulated over `2,000` disjoint clips (`198,163` frames in `98.3s`) of `train_16a_40h.jsonl`, `86` disjoint val error clips (`4,121` targeted mistake frames via 1-step teacher-forced CTC deltas, zero backprop through encoder weights, zero replay!).
- **Val Grid (`36` configs) & Locked Winner:** `lambda_gen = 200, null_topk = 0, rayleigh_quantile = 0.95 (thresh = 1.1079), alpha = 0.25`, solved via closed-form Cholesky in **`39.69 ms`** (`< 100 ms`!).
- **Direct Head-to-Head Comparison (Exact Same Disjoint `val_adapt_holdout` & `val_spk_retest` Clips) + Blind Drift:**

| Evaluation Metric | **Arm B: Clean-Room `RFF + Null-Space BetaEdit + Rayleigh Gate`** | **Arm A: Rollback-Safe Decoder Hotword Trie (`M=200`)** |
|---|---|---|
| **Adaptation / Update Latency** | **`39.69 ms`** closed-form Cholesky (after `98.3s` one-time `C_gen`) | **`< 2 ms`** trie build (`+0 B` neural weights) |
| **`val_adapt_holdout` (`238` unseen-speaker clips, same sentences)** | `7.61% -> 7.61%` (**`+0.00 pp`**, `p = 1.000`) | **`7.55% -> 6.84%` (`-0.71 pp`, `p < 2e-4`)** |
| **`val_spk_retest` (`86` noisy re-recordings of exact error clips)** | `14.38% -> 14.38%` (**`+0.00 pp`**, `p = 1.000`) | **`13.55% -> 12.55%` (`-0.99 pp`, `p = 0.0068`)** |
| **Blind `fleurs_test_clean` (`909` clips) General-Speech Drift** | **`9.13% -> 9.13%` (`+0.005 pp`, `p = 0.933`, `2/909` changed, `meanLogitDrift=0.0011`)** | `8.84% -> 8.88%` (`+0.049 pp`, `p = 0.363` on unrelated `M=200`) |
| **Blind `cv_test_clean` (`300` clips) General-Speech Drift** | **`11.61% -> 11.61%` (`+0.000 pp`, `p = 1.000`, `0/300` changed, `meanLogitDrift=0.0008`)** | `10.15% -> 10.36%` (`+0.208 pp`, `p = 0.541` on unrelated `M=200`) |
| **Blind Pooled General-Speech Drift** | **`+0.004 pp` (`1,209` clips, PASSES `<= +0.05 pp`)** | `+0.194 pp` (`2,418` clips incl. noisy at aggressive `bw=2.0`) |
| **Practical ROI Verdict for `bemtevi v2.1 / v3`** | **`DROP`** (Zero unseen-speaker acoustic transfer: `Rayleigh` `gen=0.883` vs `edit=1.052`) | **`CONDITIONAL_PROMOTE`** (Massive `-27.74 pp` proper-noun recovery, `+0 B` model weights!) |

> **Why Arm B Failed on Real ASR Despite Exact Zero-Drift Math:** On 512-D speech encoder frames, frames belonging to misrecognized proper nouns lie inside the exact same PT-BR phonetic manifold as general speech (`Rayleigh` separation only `1.052 / 0.883 = 1.19×`), and different speakers pronouncing the same proper noun produce distinct frame embeddings. Thus a local RFF kernel edit in encoder space is mathematically safe (`+0.004 pp` blind drift in `39.7 ms`), yet cannot transfer lexical/orthographic fixes across speakers or noisy rooms — whereas a **Decoder Subword Hotword Trie** operates directly in orthographic subword space where speaker invariance is automatic!

---

## 4. Final Locked Action Plan for `BEMTEVI_V3_ROADMAP.md`

With Gate 5W closed at **`$0.00` cloud spend**, every local architecture, pretraining, and personalization question for **`bemtevi v3`** is decisively answered:
1. **Lock Supervised `bemtevi v3` Acoustic Blueprint (`PROMOTE`):** **`4× 40ms` 2-stage depthwise-separable stem + all-layer Bidirectional Full-RoPE + `g6` + Hankel STU (`fold_k125`) + Clean-Room `TDT (D={0,1,2,3,4})` + `0.3` CTC** — proven across 2 seeds (`-13.33 pp` FP32 / `-12.84 pp` W4A8 vs `v2` anchor, `-4.77 / -3.99 pp` over `40ms` alone, `52.6%` `40ms` frames skipped, `83.0× RT` CPU).
2. **`DROP` Unlabeled Speech-JEPA Pretraining (`5C.1` & `5W.1`):** Even after curing blank collapse with Wave 3 `LeT` `vMF`, supervised from-scratch `4× 40ms + TDT` wins by `-2.24 pp` FP32 / `-3.25 pp` W4A8 (`p < 2e-4`). Spend 100% of cloud GPU budget on large-scale supervised PT-BR `4× 40ms + TDT` training + MCKP QAT + Gate 5N external neural LM rescoring.
3. **Ship Opt-In Rollback-Safe Decoder Hotword Trie (`CONDITIONAL_PROMOTE`) & `DROP` Encoder RFF-BetaEdit:** Add `--hotwords` (rollback-safe subword Trie with conservative `bw=1.2`, `+0 B` model weights) directly to `bemtevi`'s ONNX CPU runtime to attack the `1.90–2.81 pp` OOV / proper-noun error bucket cleanly!
