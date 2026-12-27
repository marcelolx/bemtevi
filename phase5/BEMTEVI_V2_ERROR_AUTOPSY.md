# Phase 5 — Gate 5B.1: Forensic Error Autopsy of `bemtevi v2.0.1` (2,418 Blind Clips)

**Purpose:** Before designing `bemtevi v3` architecture or training upgrades, decompose 100% of the remaining word, character, punctuation, and casing errors of `bemtevi v2.0.1` (`mckp75_beam4_lm`, `48.48 MiB`, `8.83%` FLEURS / `10.15%` CV17) across all 2,418 locked blind clips (`phase5/bemtevi_v2_error_autopsy.json`, `$0.00` CPU-only analysis).

---

## 1. Headline Discovery #1: The `+2.01 pp` FLEURS Parenthetical Normalizer Artifact

Inspecting the highest-WER clips in `fleurs_test_clean` revealed a **major evaluation artifact** inherited from Whisper's `BasicTextNormalizer` (`normalize_ptbr_eval`), which strips everything inside parentheses `(...)` assuming English stage directions like `(laughter)`:

- **`98 / 909` (`10.8%`) of blind `FLEURS pt_br` reference transcripts contain spoken Portuguese clauses inside `(...)`** (e.g., Clip 48: *"Cuidado para não deixar o tecido esquentar muito **(o que pode fazê-lo encolher ou, em casos mais graves, causar queimaduras)**."*).
- The FLEURS speakers **spoke every word inside the parentheses**, and `bemtevi v2.0.1` **transcribed them word-for-word accurately** using commas (e.g. `, o que pode fazê-lo encolher...`).
- Stripping `(...)` from the reference turned 100%-accurate transcriptions into **13 fake insertions (`162.5%` clip WER)**!

| System (`fleurs_test_clean`, 909 clips) | Standard Whisper-Norm WER (Ins) | **Keep-Parens Spoken WER (Ins)** | Artifact Delta |
|---|---:|---:|---:|
| `bemtevi v1.0` Beam4+LM (`49.34 MiB`) | 12.31% (3.70% ins) | 10.42% (1.61% ins) | -1.89 pp |
| `bemtevi v2.0` MCKP75 Greedy (`43.35 MiB`) | 9.32% (3.35% ins) | **7.26%** (1.21% ins) | -2.06 pp |
| **`bemtevi v2.0.1` MCKP75 Beam4+LM (`48.48 MiB`)** | **8.83%** (3.25% ins) | **6.83%** (1.11% ins) | **-2.01 pp** |
| **`bemtevi v2.0.1` W4A8 Beam4+LM (`60.36 MiB`)** | **8.77%** (3.13% ins) | **6.75%** (1.02% ins) | **-2.02 pp** |

> **Benchmark discipline:** We will ALWAYS continue reporting standard Whisper-norm (`8.83%` / `8.77%`) for apples-to-apples comparison against `v1.0` and external Whisper models, while tracking **Keep-Parens Spoken WER (`6.83%` / `6.75%`)** alongside it so we never chase phantom insertion penalties during `v3` optimization!
> *(Also confirmed: top-2 worst clips `#206` (`27.06s` for 21 ref words) and `#729` (`25.02s` for 24 ref words) are FLEURS audio files where the human speaker recorded the sentence twice — `bemtevi` faithfully transcribed both spoken takes, not a repetition hallucination.)*

---

## 2. Exact Error Budget Breakdown (`mckp75_beam4_lm`, `48.48 MiB`)

### A. Vocabulary & Entity Stratification (vs `126,713` unique words in `train_v5_clean.jsonl`)
| Blind Split | Total Norm WER | **Common In-Vocab Non-Proper WER** | **Proper Noun WER** (% of all errs) | **Rare (`≤5` train) WER** (% of errs) | **OOV (`0` train) WER** (% of errs) |
|---|---:|---:|---:|---:|---:|
| `fleurs_test_clean` | 8.83% (6.83% KP) | **3.63%** | 30.2% (19.8%) | 39.9% (23.0%) | **62.4%** (13.6%) |
| `fleurs_test_spk` | 9.95% | **4.55%** | 32.7% (19.0%) | 43.1% (22.1%) | **66.2%** (12.8%) |
| `cv_test_clean` | 10.15% | **6.17%** | 27.8% (11.3%) | 51.3% (31.3%) | **71.4%** (17.9%) |
| `cv_test_spk` | 13.59% | **9.28%** | 35.4% (10.7%) | 55.5% (25.4%) | **71.4%** (13.4%) |

### B. Error Category Attribution (in WER percentage points)
| Error Category | FLEURS Clean (pp) | FLEURS-Spk (pp) | CV17 Clean (pp) | CV17-Spk (pp) | Primary Root Cause & Highest-Leverage Fix |
|---|---:|---:|---:|---:|---|
| **OOV / Proper Nouns / Foreign Entities** | **1.90** | **2.05** | **2.39** | **2.81** | Limited text coverage of 269k-sent 4-gram LM → **Neural PT-BR LM Rescorer (`3f_champion` trained on large commercial-safe PT-BR Wikipedia/news text) + `Engram` entity table** |
| **Acoustic Near-Misses (Morphology/Phonetic + Content Subs)** | **1.61** | **2.22** | **3.23** | **4.63** | Acoustic resolution (`80ms` frame rate) & speaker/room noise → **Unlabeled Speech-JEPA (`LeVJEPA`/`SpidR 2.0`), `40ms` (`4×`) stem / `TDT`, `AdaJEPA` TTA, larger acoustic encoder** |
| **Insertions (minus `~2.0 pp` FLEURS paren artifact)** | ~1.15 real | ~1.24 real | 1.61 | 1.88 | Boundary/function-word insertions + FLEURS double-takes → **TDT duration head + Neural N-Best Rescorer** |
| **Deletions (Short Function + Content Words)** | 0.75 | 0.95 | 1.09 | 1.66 | Fast function words swallowed by 80ms subsampling / noise → **`40ms` stem + `AdaJEPA` TTA + noise curriculum** |
| **Number / Unit / ITN Formatting** (`km`/`quilômetros`, `70`/`setenta`, `17`/`dezessete`, `000`/`mil`) | **0.55** | **0.57** | **0.52** | **0.47** | Training mix mixes Parakeet ITN digits with BRSpeech/CV spelled-out numbers → **Consistent ITN normalization & neural rescoring** |
| **Word Split/Merge Boundaries** (`boda boda`/`bodaboda`, `t rex`/`tirex`) | 0.36 | 0.27 | 0.42 | 0.42 | Subword boundary ambiguity → **Neural LM Rescorer** |
| **Diacritic-Only Errors** (`têm/tem`, `à/a`) | 0.11 | 0.12 | 0.26 | 0.31 | Purely syntactic/grammatical context → **Neural LM Rescorer (`0.11–0.31 pp` almost free!)** |

### C. Punctuation & Utterance-Length Diagnostics
- **FLEURS Punctuation F1:** Period `.` is already **`94.3%` F1** (`93.9%` P / `94.7%` R), Comma `,` is **`84.1%` F1** (`80.7%` P / `87.8%` R — slight comma over-generation: `276` FP vs `161` FN).
- **Length Effect on `fleurs_test_clean`:** Long utterances (`31+` words, `140` clips) already achieve **`6.40%` Whisper-norm WER** (`~4.5%` spoken WER!), while short/medium `7–15` word clips are `17.31%` (heavily inflated by the parenthetical artifact + short-context acoustic ambiguity).
- **Noise Gap (`clean → spk`):** `+1.12 pp` on FLEURS (`8.83% → 9.95%`), `+3.44 pp` on CV17 (`10.15% → 13.59%`). Almost all of the noise gap hits **Common In-Vocab words** (`3.63% → 4.55%` FLEURS, `6.17% → 9.28%` CV17), proving acoustic front-end robustness & test-time adaptation (`Speech-JEPA` + `AdaJEPA`) directly target the exact noise failure mode!

---

## 3. `K=8` N-Best Oracle WER Ceiling (`phase5/nbest_k8_oracle_summary.json`)

Extracting the top-`K=8` RNN-T beam hypotheses from `bemtevi v2.0.1` (`mckp75`, `48.48 MiB`, `lm=0.15, ilm=0.10`) across `val` and all 2,418 blind clips proves that the **existing `43.35 MiB` acoustic encoder already contains massive rescuable headroom inside its top-8 beam**:

| Split | `avgK` | `beam=8` Top-1 Std WER | **`K=8` Oracle Std WER** | **Std Headroom** | `beam=8` Top-1 Spoken (KP) | **`K=8` Oracle Spoken (KP)** | Top-1 TC → Oracle TC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `val_clean` (385) | 7.9 | 7.76% | **6.30%** | **-1.46 pp** | 6.42% | **4.96%** | 10.32% → 8.88% |
| `val_spk` (385) | 7.9 | 8.86% | **7.12%** | **-1.74 pp** | 7.56% | **5.85%** | 11.31% → 9.79% |
| `fleurs_test_clean` (909) | 7.9 | 8.79% | **7.13%** | **-1.65 pp** | 6.76% | **5.13%** | 11.46% → 10.07% |
| `fleurs_test_spk` (909) | 7.9 | 9.88% | **8.17%** | **-1.71 pp** | 7.87% | **6.18%** | 12.57% → 11.02% |
| `cv_test_clean` (300) | 8.0 | **9.84%** | **5.83%** | **-4.01 pp** | 9.84% | **5.83%** | 17.25% → 13.88% |
| `cv_test_spk` (300) | 7.9 | 13.53% | **8.43%** | **-5.10 pp** | 13.53% | **8.43%** | 21.03% → 16.82% |
| **Blind 4-Split Mean** | **7.9** | **10.51%** | **7.39%** | **-3.12 pp** | **9.50%** | **6.39%** | **15.58% → 12.94%** |

> **Key takeaway:** Simply widening `beam=4 → 8` already pushes `cv_test_clean` below 10% (`10.15% → 9.84%`) and `fleurs_test_clean` to `8.79%` (`6.76%` spoken). More importantly, **`-3.12 pp` of blind 4-split mean WER (`-4.01 pp` on CV17 Clean, `-5.10 pp` on CV17-Spk, down to `5.13%` spoken FLEURS!)** is ALREADY inside the `43.35 MiB` encoder's top-8 beam — directly motivating our `Gate 5M.2` `~9.5 MiB` PT-BR `3f_champion + g6 + Engram` neural rescorer!

---

## 4. Exact FP32 (`373 MiB`) vs QAT (`55.23 MiB` / `43.35 MiB`) Blind Quantization Gap (`phase5/fp32_vs_qat_blind_gap.json`)

Evaluating the saved pre-QAT FP32 folded checkpoint (`stage3_rl.pt`, `373.47 MiB`) on CPU against identical blind waveforms proves that **`{2,4,8}`-bit Exact DP MCKP QAT (`43.35 MiB`, `8.6×` smaller) incurs ZERO statistically significant WER degradation** across all 3 blind splits (10,000 paired cluster bootstraps):

| Blind Split (Greedy, Zero LM) | FP32 (`373 MiB`) | W4A8 (`55.23 MiB`, Δ vs FP32) | **MCKP75 (`43.35 MiB`, Δ vs FP32)** | Verdict |
|---|---:|---:|---:|---|
| `fleurs_test_clean` (909) | 9.13% (11.70% tc) | 9.22% (`+0.09 pp, p=0.425` ns) | 9.32% (`+0.19 pp, p=0.179` ns; tc `+0.10 pp, p=0.549`) | **Statistically lossless** |
| `cv_test_clean` (300) | 11.61% (19.77% tc) | 11.71% (`+0.10 pp, p=0.850` ns) | **11.40%** (`-0.21 pp, p=0.786` ns; tc `-1.21 pp, p=0.070`) | **Statistically lossless** |
| `cv_test_spk` (300) | 15.25% (23.29% tc) | 15.20% (`-0.05 pp, p=0.957` ns) | **14.84%** (`-0.42 pp, p=0.545` ns; tc `-1.16 pp, p=0.131`) | **Statistically lossless** |

> **Engineering conclusion:** Quantization is **NOT** a bottleneck on `bemtevi v2`. Even if deployed in raw 373 MiB FP32, `fleurs_test_clean` greedy would only change by `0.19 pp` (ns). Therefore, pushing `bemtevi` from `6.83%` spoken (`8.83%` Std) FLEURS / `10.15%` CV17 toward `~4.5–5.0%` spoken / `~7%` CV17 must come from **(1) Neural N-Best Rescoring + Entity Memory** (harvesting the `-3.12 pp` `K=8` Oracle ceiling) and **(2) Acoustic Representation & Architecture Upgrades** (`Speech-JEPA`, `AdaJEPA` TTA, `TDT`, `40ms` stem, `2:1 SWA+NoPE`).

---

## 5. Concrete Quantitative Path to Sub-5% Spoken / Sub-7% Whisper-Norm PT-BR WER (`bemtevi v3` Hypothesis Tree)

To cut `bemtevi v2.0.1` from **`6.83%` spoken (`8.83%` Whisper-norm) FLEURS / `10.15%` CV17** down toward **`~4.5–5.0%` spoken / `~6.5–7.0%` Whisper-norm FLEURS & `~7–8%` CV17** while staying `< 60 MiB` on CPU:

1. **Gate 5B.2 (Next, `$0.00` local):** Measure the **exact FP32 vs QAT/MCKP compression gap** on all 2,418 blind clips (`stage1_best_folded.pt` & `stage3_rl.pt`) AND the **`K=8` N-Best Oracle WER Ceiling**, then train a **tiny `~12M` `3f_champion` PT-BR Neural Rescorer (`~8 MiB` W4A8)** to test how much of the `OOV + Proper Noun + Diacritic + ITN + Split/Merge` (`~2.9 pp`!) bucket can be rescued at inference time with zero encoder retraining!
2. **Gate 5C (`$0.00` local GTX 1650):** Unlabeled PT-BR **Speech-JEPA (`LeVJEPA` vs `SpidR 2.0` + `E2EWAM`)** pretraining + **`AdaJEPA` 1-step online speaker/room TTA** to attack the acoustic near-miss & `+1.1–3.4 pp` noise gap.
3. **Gate 5D (`$0.00` local GTX 1650):** Architectural `v3` mini-gates — **`TDT` (Token-and-Duration Transducer)**, **`4×` (`40ms`) vs `8×` (`80ms`) stem**, **`2:1 Local-SWA-RoPE + Global-NoPE` + `g6`**, and **`Engram`-augmented RNN-T prediction network** for zero-FLOP entity/lexical memory.
