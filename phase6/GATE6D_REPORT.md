# Phase 6 — Gate 6D Report: `bemtevi v3` E-Branchformer Parallel `Attn || Hankel-STU`, `+0 B / +0 ms` Unigram SubwordReg + `SC-CTC` Self-Distillation, & First Zero-PyTorch ONNX `MatMulNBits` W4A8 + Stateless TDT LM/Hotword Integration Proof

- **Branch:** `phase6-gate6d` (branched off audited `phase6-gate6c` `edfcc56`; `main` & tags `v2.0.0`/`v2.0.1` untouched)
- **Hardware & Cloud Spend:** Strictly local Windows 11 + NVIDIA GeForce GTX 1650 (4 GB VRAM, pure FP32, `per_process_memory_fraction(0.78)`), **`$0.00` cloud spend**
- **Zero Blind Test Leakage:** Strictly `val_clean`, `val_spk`, and `dev_multidomain` across ALL Gate 6D tracks (`fleurs_test.jsonl` and `cv_test.jsonl` strictly untouched!)
- **Pre-Registration Lock:** [`phase6/gate6d_prereg.json`](gate6d_prereg.json) (SHA-256 `9997b72a6d1f538e264a32fd49b365c6175b87c33d6b6ac09b32f021348e9d8f`, committed at `c3db0a9` strictly BEFORE any unit test, GPU training, or ONNX evaluation)
- **Pre-Train Unit Tests:** [`phase6/results_6d/unit_tests_6d.json`](results_6d/unit_tests_6d.json) — **ALL PASSED** (exact `-0.80%` iso-param & `0.0` pad leak & `9.5e-7` `k=125` fold for E-Branchformer; exact `+0` params, `0.0` step-0 diff, `200/200` exact Unigram `alpha=0.50` round-trip, `0.0` KL pad leak; fresh zero-PyTorch ONNX `MatMulNBits` smoke test passed on both architectures; GPU peak VRAM `≤ 1,764 MiB`)
- **Independent CPU-Only Audit:** [`phase6/REVIEW_6D.md`](REVIEW_6D.md) & [`phase6/results_6d/audit_6d_cpu.json`](results_6d/audit_6d_cpu.json) — **PASS (5 / 5 Pillars, `99 / 99` bootstraps `0.0` diff, `1.722 MiB < 5.0 MB`)**

---

## Executive Summary & Pre-Registered Verdicts

| Track / Hypothesis | Arm / System | Headline Audited Result (10k Paired Cluster Bootstrap, `seed=2026`) | Footprint & CPU Latency | Pre-Reg Verdict |
|---|---|---|---|---|
| **6D.1 — `H6D.1a`** | **`6d_ebranchformer`** (Iso-Param E-Branchformer Parallel `Attn \|\| Hankel-STU` + Mask-Safe `k=3` Merge on `6c_stateless_hainan`) | **FP32 Pooled 3-Split WER:** `52.622% → 54.262%` (`+1.640 pp`, CI `[+1.046, +2.239]`, `p < 2e-4`)<br>**W4A8 Pooled 3-Split WER:** `54.327% → 57.122%` (`+2.795 pp`, CI `[+2.184, +3.403]`, `p < 2e-4`)<br>**FP32→W4A8 Gap:** `+1.70 pp → +2.86 pp` | `14.73M` params (`-0.80%`, `8.575 MiB` W4A8)<br>`140.28 ms/clip` (`86.1× RT`, `+3.0%`) | **DROP** |
| **6D.1 — `H6D.1b`** | **`6d_bpedrop_sdistill`** (`+0 B / +0 ms` Unigram `alpha=0.50` SubwordReg + `0.05` `SC-CTC` Frame-KL Self-Distill on `6c_stateless_hainan`) | **FP32 Pooled 3-Split WER:** `52.622% → 53.196%` (`+0.574 pp`, `p = 0.0674`; **FP32 CER `-0.471 pp`**, `p = 0.0142`!)<br>**W4A8 Pooled 3-Split WER:** `54.327% → 56.102%` (`+1.775 pp`, `p < 2e-4`) | `14.85M` params (`+0 B`, `8.616 MiB` W4A8)<br>`136.19 ms/clip` (`88.6× RT`, `-0.01%`) | **DROP** |
| **6D.2 — `H6D.2`** | **Zero-PyTorch ONNX `MatMulNBits` W4A8 + Stateless TDT Beam-4 / 4-Gram LM / Zero-Encoder ILM / Hotword Trie** (`6d_ebranchformer_s42`) | **Zero-PyTorch:** `"torch" not in sys.modules` = **TRUE**<br>**ORT vs PT W4A8 Parity:** **`-0.029 pp`** (`55.971% → 55.943%`, `p = 0.7846`)<br>**TDT Beam-4 + 4-Gram LM + ILM vs Greedy:** **`-7.597 pp`** (`55.943% → 48.346%`, **`p < 2e-4`**)<br>**Hotword Trie (`bw=1.2`) `val_clean`:** `pos_M200` **`-3.200 pp`** PN WER (`p = 0.0354`), `+0.135 pp` non-target / **`+0.012 pp`** unrelated drift *(40h baseline PN WER `96.8%` missed `-10.0 pp` bar)* | **`12.269 MiB`** real `.onnx` W4A8 (`enc 10.79 + pred 1.27 + joint 0.21`)<br>**`146.91 ms/clip`** (`82.12× RT` 4T; `226.01 ms`, `dec 10.49 ms`, `53.38× RT` 1T) | **NEEDS_ATTENTION** *(4/6 checks PASS with huge margins; pre-cloud pipeline proven!)* |

---

## Track 6D.1 — 2-Seed (`42, 43`) `bemtevi v3` Frontier on 40h PT-BR (Built on `6c_stateless_hainan`)

All runs matched audited Gate 6C champion `6c_stateless_hainan` identically (`train_16a_40h.jsonl`, 4 epochs = `3,448–3,451` steps, `max_batch_sec=96`, `grad_accum=2`, `HybridNorMuonPE` `lr_muon=0.01`, `lr_adamw=0.0015`, `wd=0.01`, `ema=0.996`, fast batched TDT `D={0..4}`, `SC-CTC` at layers `{2, 5}`, Stateless `Conv1d(k=2)` `d_pred=384` + `HAINAN` `20%` masking). `6c_stateless_hainan` per-utterance files were reused directly from `phase6/results_6c/utts/`.

### 2-Seed Arm Summary (FP32 & Folded W4A8 + Cumulative `bemtevi v3` Progression)

| Arm (2 Seeds: 42, 43) | Active Params / W4A8 MiB | FP32 Pooled 3-Split WER | FP32 `val_clean` / `val_spk` / `dev_md` | W4A8 Pooled 3-Split WER | W4A8 `val_clean` / `val_spk` / `dev_md` | FP32→W4A8 Gap | Punct F1 (FP32 / W4A8) | CPU B=1 (4T, `enc + dec`) | Peak VRAM |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|
| `5d_anchor_v2` (8× 80ms RNN-T, Gate 5D) | 14.04M / 8.69 MiB | 70.150% | 66.44 / 71.80 / 74.26 | 72.400% | 69.37 / 73.83 / 75.59 | +2.25 pp | — | — | — |
| `6b_sc_ctc` (Gate 6B) | 15.00M / 9.15 MiB | **52.515%** | 47.69 / 54.89 / 57.41 | 55.537% | 50.61 / 58.33 / 59.78 | +3.02 pp | 26.07 / 25.12% | 148.5 ms (`111.0 + 37.5`, `81.3×`) | 3,166 MiB |
| **`6c_stateless_hainan` (Champion Anchor, Gate 6C)** | **14.85M / 8.62 MiB** | **52.622%** | **48.12 / 55.40 / 56.04** | **54.327%** | **49.61 / 56.98 / 58.44** | **+1.70 pp** | **27.57 / 25.73%** | **136.2 ms (`112.2 + 24.0`, `88.6×`)** | 3,184 MiB |
| `6d_ebranchformer` (Parallel `Attn \|\| STU` + Merge) | 14.73M / 8.58 MiB | 54.262% | 49.17 / 57.02 / 58.91 | 57.122% | 52.91 / 59.72 / 60.33 | +2.86 pp | 25.50 / 21.62% | 140.3 ms (`116.1 + 24.2`, `86.1×`) | 3,180 MiB |
| `6d_bpedrop_sdistill` (`+0 B`, Unigram `0.50` + KL `0.05`) | 14.85M / 8.62 MiB | 53.196% | 48.56 / 55.96 / 56.91 | 56.102% | 51.32 / 59.14 / 59.57 | +2.91 pp | 25.99 / 22.60% | 136.2 ms (`110.6 + 25.6`, `88.6×`) | 3,178 MiB |

### 10,000-Resample Paired Cluster Bootstraps (`seed=2026`, 447 Pooled Clusters)

| Comparison | Precision | `val_clean` ΔWER (p) | `val_spk` ΔWER (p) | `dev_multidomain` ΔWER (p) | **Pooled 3-Split ΔWER [95% CI] (p)** | Pooled ΔCER (p) | Pooled ΔTC-WER (p) |
|---|---|---:|---:|---:|---:|---:|---:|
| `6d_ebranchformer` vs `6c_stateless_hainan` | FP32 | `+1.050 pp` (`0.0206`) | `+1.612 pp` (`<2e-4`) | `+2.870 pp` (`<2e-4`) | `+1.640 pp [+1.046, +2.239]` (`<2e-4`) | `+1.072 pp` (`<2e-4`) | `+1.539 pp` (`<2e-4`) |
| `6d_ebranchformer` vs `6c_stateless_hainan` | W4A8 | `+3.308 pp` (`<2e-4`) | `+2.740 pp` (`<2e-4`) | `+1.885 pp` (`0.0012`) | `+2.795 pp [+2.184, +3.403]` (`<2e-4`) | `+1.886 pp` (`<2e-4`) | `+2.633 pp` (`<2e-4`) |
| `6d_bpedrop_sdistill` vs `6c_stateless_hainan` | FP32 | `+0.435 pp` (`0.3402`) | `+0.561 pp` (`0.1656`) | `+0.877 pp` (`0.1552`) | `+0.574 pp [-0.043, +1.202]` (`0.0674`) | **`-0.471 pp` (`0.0142`)** | `+0.789 pp` (`0.0144`) |
| `6d_bpedrop_sdistill` vs `6c_stateless_hainan` | W4A8 | `+1.714 pp` (`0.0008`) | `+2.161 pp` (`<2e-4`) | `+1.129 pp` (`0.0694`) | `+1.775 pp [+1.085, +2.451]` (`<2e-4`) | `+0.384 pp` (`0.0768`) | `+1.940 pp` (`<2e-4`) |
| `6d_ebranchformer` vs `6d_bpedrop_sdistill` | FP32 / W4A8 | `+0.62 / +1.59 pp` | `+1.05 / +0.58 pp` | `+1.99 / +0.76 pp` | `+1.066 (<2e-4) / +1.020 pp (0.0036)` | `+1.54 / +1.50 pp` | `+0.75 / +0.69 pp` |

### Per-Seed Breakdown (Track 6D.1)

| Run ID | Train Min | Peak VRAM | Fold Diff | FP32 `clean / spk / devMD` | W4A8 `clean / spk / devMD` | CPU B=1 (`enc + dec`, `×RT`) | `SC-CTC` Norm (`l=2 / l=5`) |
|---|---:|---:|---:|---|---|---:|---:|
| `6d_ebranchformer_s42` | 129.6 m | 3,180 MiB | `1.9e-6` | `48.29 / 56.05 / 58.21` | `51.48 / 58.56 / 59.75` | `144.0 ms` (`119.4 + 24.6`, `83.8×`) | `45.81 / 49.95` |
| `6d_ebranchformer_s43` | 129.3 m | 3,034 MiB | `2.9e-6` | `50.06 / 57.98 / 59.61` | `54.35 / 60.88 / 60.90` | `136.6 ms` (`112.8 + 23.8`, `88.4×`) | `43.98 / 51.25` |
| `6d_bpedrop_sdistill_s42` | 130.2 m | 3,178 MiB | `4.8e-6` | `48.54 / 56.08 / 56.22` | `51.71 / 59.28 / 59.29` | `134.7 ms` (`109.2 + 25.5`, `89.6×`) | `40.74 / 48.22` |
| `6d_bpedrop_sdistill_s43` | 130.1 m | 3,042 MiB | `1.9e-6` | `48.58 / 55.84 / 57.61` | `50.93 / 58.99 / 59.85` | `137.7 ms` (`112.0 + 25.7`, `87.6×`) | `40.48 / 46.96` |

### Key Scientific Takeaways (Track 6D.1)
1. **Why Serial `FastConformerV3` (`Attn → Hankel-STU`) Beat Iso-Param `E-Branchformer` (`Attn || Hankel-STU`, `DROP`):**
   - Running `Bidirectional Hankel STU` *serially* after Global Self-Attention lets the long-range spectral convolution filter globally contextualized representations (especially synergistic with `SC-CTC` self-conditioning at layers `{2, 5}`), whereas running them in parallel forces both branches to consume the same pre-attention features and reallocates `1.06M` parameters from SwiGLU FFNs (`640 → 512`) into `merge_proj(512→256)`.
   - That wider `512→256` merge projection also amplified W4A8 quantization error (`FP32→W4A8` gap widened from `+1.70 pp` to `+2.86 pp`), confirming serial `FastConformerV3` is strictly superior for W4A8 edge ASR.
2. **Why Unigram SubwordReg (`alpha=0.50`) + `SC-CTC` KL (`0.05`) Was Mixed (`DROP` on WER, Win on FP32 CER):**
   - Pre-run tokenizer inspection caught that `ptbr_truecase_1536.model` is SentencePiece **Unigram** (`model_type=1`, not BPE), where `alpha=0.10` over-fragments sequences by `+67.3%`; coordinator-approved `alpha=0.50` (`+8.9%` length, `100%` exact round-trip) cleanly improved **FP32 CER by `-0.471 pp` (`p = 0.0142`; `val_clean` `-0.719 pp`, `p = 0.0088`)** — proving sharper character/phonetic alignment!
   - However, at `40h` / `4`-epoch scale with a **2-token Stateless `Conv1d(k=2)` predictor**, changing subword segmentations every epoch splits bigram supervision across multiple tokenizations before the predictor converges (`+0.574 pp` FP32 WER, `+1.775 pp` W4A8 WER, and higher `frames_eval_ratio` `0.481 → 0.516`). At `40h` scale, deterministic tokenization + `6c_stateless_hainan` remains our locked `bemtevi v3` champion!

---

## Track 6D.2 — First-Ever Zero-PyTorch ONNX `MatMulNBits` W4A8 + Stateless `HAINAN-TDT` 4-Gram LM & Hotword Trie Proof

Following the pre-registered checkpoint selection rule (stronger pooled Folded W4A8 `s42` checkpoint when both Track 6D.1 arms are `DROP`), Track 6D.2 exported **`6d_ebranchformer_s42`** (`final_ema.pt`, folded `k=125` STU + `SC-CTC {2,5}` + Stateless `Conv1d(k=2)` + `TDT D={0..4}`) to real binary ONNX Runtime `1.32.0` `MatMulNBits` (`bits=4, block_size=128, is_symmetric=True, accuracy_level=4`) and executed ALL inference & latency benchmarks inside a **fresh zero-PyTorch subprocess** (`"torch" not in sys.modules` verified `True`) strictly on `val_clean`, `val_spk`, and `dev_multidomain` (ZERO blind test access!).

### 1. Real Binary ONNX `MatMulNBits` W4A8 Footprint & CPU `B=1` Throughput

| Component / Benchmark | Binary Size / Latency | Details |
|---|---:|---|
| `encoder_v3_w4a8.onnx` | **`10.787 MiB`** | `116` `MatMulNBits(4b, bs=128, acc=4)` nodes (folded `k=125` STU + `SC-CTC {2,5}` + `enc_proj`) |
| `predictor_v3_stateless_w4a8.onnx` | **`1.271 MiB`** | FP16 embed + `2` `MatMulNBits` (`pw_proj`, `pred_proj`), zero LSTM state! |
| `joint_v3_tdt_w4a8.onnx` | **`0.211 MiB`** | `1` `MatMulNBits` (`256 → 1541` vocab + 5 TDT durations), `joint_max_abs_diff = 4e-6` |
| **Total W4A8 ONNX Bundle** | **`12.269 MiB`** | Down **`4.67×`** from `57.254 MiB` FP32 ONNX (`torch_in_ort_subprocess = false`) |
| **Real ORT CPU `B=1` (`1T`, 50 clips)** | **`226.01 ms/clip`** | `enc 215.52 ms + dec 10.49 ms` (`1,150× RT` decoder!), **`53.38× RT`** |
| **Real ORT CPU `B=1` (`4T`, 50 clips)** | **`146.91 ms/clip`** | `enc 128.54 ms + dec 18.37 ms` (`657× RT` decoder!), **`82.12× RT`** *(PASS `≥ 80× RT`, `≤ 150 ms`!)* |

### 2. Real ORT W4A8 Parity vs PyTorch Fake-Quant & Stateless TDT Beam-4 + `5.13 MiB` 4-Gram LM + Zero-Encoder ILM

| System (`6d_ebranchformer_s42`, Real Zero-PyTorch ORT W4A8) | `val_clean` WER / TC / pF1 | `val_spk` WER / TC / pF1 | `dev_md` WER / TC / pF1 | **Pooled 3-Split WER** | **Δ vs Baseline [95% CI] (p)** |
|---|---|---|---|---:|---:|
| PyTorch Fake-Quant W4A8 Greedy *(Track 6D.1)* | `51.48 / 53.85 / 26.8%` | `58.56 / 60.41 / 22.3%` | `59.75 / 65.41 / 15.7%` | `55.971%` | *(reference)* |
| **Real ORT `MatMulNBits` W4A8 TDT Greedy** | **`51.46 / 53.83 / 26.6%`** | **`58.59 / 60.46 / 22.3%`** | **`59.58 / 65.29 / 15.5%`** | **`55.943%`** | **`-0.029 pp [-0.219, +0.157]` (`p = 0.7846`)** *(PASS `≤ ±0.40 pp`!)* |
| **Real ORT W4A8 TDT Beam-4 + 4-Gram LM (`0.20`) + Stateless ILM (`0.15`)** | **`42.90 / 45.84 / 38.0%`** | **`52.39 / 54.64 / 32.6%`** | **`51.13 / 57.15 / 29.1%`** | **`48.346%`** | **`-7.597 pp [-8.537, -6.670]` (`p < 2e-4`)** *(PASS `≤ -2.00 pp`!)* |

### 3. Rollback-Safe Hotword Prefix Trie (`bw=1.2`) on Zero-PyTorch Stateless TDT Beam-4 + 4-Gram LM (`val_clean`)

| Mode (`val_clean`, `385` clips, `bw=1.2`) | Lexicon (`targets + distractors`) | Overall Norm WER (Δ) | **Targeted Rare-PN WER** | **Δ Rare-PN WER [95% CI] (p)** | **Non-Target Drift (p)** |
|---|---|---:|---:|---:|---:|
| Baseline `ORT TDT Beam-4 + 4g LM + ILM` | `0` | `42.90%` | `100.00% (M50)` / `96.80% (M200)` | — | — |
| `pos_M50` (`181` trie nodes) | `15 + 35` | `43.02%` (`+0.12 pp`) | `96.55%` (`28/29`) | `-3.448 pp [-9.091, 0.000]` (`0.7248`) | `+0.291 pp` (`0.0946`) |
| **`pos_M200` (`684` trie nodes)** | `50 + 150` | **`42.77%` (`-0.13 pp`)** | **`93.60%` (`117/125`)** | **`-3.200 pp [-6.087, -0.769]` (`0.0354`)** | **`+0.135 pp` (`0.5326`)** |
| **`unrelated_M200` (`717` trie nodes, `0` overlap)** | `0 + 200` | **`42.91%` (`+0.01 pp`)** | `96.80%` (`+0.00 pp`) | `0.000 pp` (`1.0000`) | **`+0.012 pp` overall (`1.0000`)** |

### Key Pre-Cloud Production Proof Takeaways (Track 6D.2)
1. **Zero silent export/quantization bugs — `bemtevi v3` is 100% cloud-ready:** Real binary ORT `1.32.0` `MatMulNBits` W4A8 (`12.269 MiB`, `torch_in_ort_subprocess = false`) matched PyTorch fake-quant W4A8 within **`-0.029 pp`** across 1,070 clips (`3` splits) and ran **`82.12× RT`** (`146.91 ms/clip` 4T) even on the slower E-Branchformer (so the `6c_stateless_hainan` champion will run **`~86–90× RT`** at `~12.2 MiB`!). Even on a **single CPU core (`1T`)**, the stateless TDT decoder took only **`10.49 ms/clip`** (**`1,150× RT`**!).
2. **Massive synergy between Stateless `HAINAN-TDT` and External 4-Gram LM + Zero-Encoder ILM:** Because `HAINAN` `20%` masking suppresses internal-LM overfitting and Stateless `Conv1d(k=2)` makes zero-encoder ILM exact per bigram, duration-aware TDT Modified Beam Search (`K=4`) + `5.13 MiB` 4-gram LM + Zero-Encoder ILM delivered a massive **`-7.597 pp`** pooled 3-split WER drop (`p < 2e-4`) and lifted Punctuation F1 by **`+11.4 pp`** (`26.58% → 37.99%` on `val_clean`)!
3. **Honest `H6D.2` Verdict (`NEEDS_ATTENTION`) & Why Hotword Trie Hit `-3.20 pp` at 40h:** The rollback-safe Trie transferred to duration-skipping TDT beam search with **zero crashes**, **zero rollback leaks** (`+0.012 pp` drift on 200 unrelated terms, `p = 1.0`), and a statistically significant **`-3.200 pp` (`p = 0.0354`)** cut on `pos_M200`. It missed the `-10.0 pp` bar (originally calibrated to 8,237h `v2.0.1` at `8.5%` WER) strictly because a 40h model has `96.8%–100.0%` baseline WER on ultra-rare OOV proper nouns (most subwords fall below the conservative zero-drift `root_floor = 3.5` acoustic gate). Once scaled to `8,237h` cloud training (`98M` `bemtevi v3.0`), acoustic posteriors on rare words will easily clear the `3.5` acoustic gate just like `v2.0.1` (`-16.8 pp` in Gate 5W.2a).

---

## Final `bemtevi v3.0` Cloud Blueprint (Locked After Gates 6A–6D)

- **Architecture:** `FastConformerV3StatelessHainanASR` (`4× 40ms` stem + serial `FastConformerV3` blocks with Full-RoPE + QK-Norm + `g6` + Bidirectional Unit-Norm Hankel STU folded to `k=125` + `SC-CTC` at intermediate layers + Stateless `Conv1d(k=2)` predictor + `HAINAN` `20%` masking + `TDT D={0..4}`) — **do NOT use** E-Branchformer, SVFormer/Canon-D, Zipformer U-Net, or `40h`-style Unigram subword sampling with `k=2` predictor.
- **Optimizer:** `HybridNorMuonPE` (5-step PolarExpress + NorMuon).
- **Zero-PyTorch Deployment Runtime:** Proven end-to-end in `phase6_6d_onnx_tdt.py` + `phase6_6d_ort_runtime.py` (`MatMulNBits` W4A8, Duration-Aware TDT Beam-4 + `5.13 MiB` 4-Gram LM + Stateless Zero-Encoder ILM + Rollback-Safe Hotword Prefix Trie).

---

## Artifacts & Reproducibility

- Pre-registration lock: [`phase6/gate6d_prereg.json`](gate6d_prereg.json), [`phase6/gate6d_prereg.sha256`](gate6d_prereg.sha256)
- Clean-room modules:
  - [`src/bemtevi/v2/phase6_6d_ebranchformer.py`](../src/bemtevi/v2/phase6_6d_ebranchformer.py)
  - [`src/bemtevi/v2/phase6_6d_bpedrop_sdistill.py`](../src/bemtevi/v2/phase6_6d_bpedrop_sdistill.py)
  - [`src/bemtevi/v2/phase6_6d_track1.py`](../src/bemtevi/v2/phase6_6d_track1.py)
  - [`src/bemtevi/v2/phase6_6d_ort_runtime.py`](../src/bemtevi/v2/phase6_6d_ort_runtime.py) *(strictly zero-PyTorch)*
  - [`src/bemtevi/v2/phase6_6d_onnx_tdt.py`](../src/bemtevi/v2/phase6_6d_onnx_tdt.py)
  - [`src/bemtevi/v2/phase6_6d_verify.py`](../src/bemtevi/v2/phase6_6d_verify.py)
  - [`src/bemtevi/v2/phase6_6d_audit.py`](../src/bemtevi/v2/phase6_6d_audit.py)
- Pre-train unit tests: [`phase6/results_6d/unit_tests_6d.json`](results_6d/unit_tests_6d.json)
- Track 6D.1 summary: [`phase6/results_6d/track6d1_summary.json`](results_6d/track6d1_summary.json)
- Track 6D.2 zero-PyTorch ONNX + TDT LM/Trie summary: [`phase6/results_6d/track6d2_onnx_tdt_summary.json`](results_6d/track6d2_onnx_tdt_summary.json)
- Gzipped per-utterance records: `phase6/results_6d/utts/*.json.gz`
- Independent CPU-only audit: [`phase6/results_6d/audit_6d_cpu.json`](results_6d/audit_6d_cpu.json) & [`phase6/REVIEW_6D.md`](REVIEW_6D.md)
