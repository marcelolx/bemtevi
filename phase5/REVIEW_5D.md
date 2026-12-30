# Phase 5 — Gate 5D Independent Adversarial Audit

- **Scope:** branch `phase5-bemtevi-v3`, HEAD `b67ce83` plus uncommitted post-prereg edits (`phase5_5d_tdt.py`, `PHASE5_NOTES.md`) and untracked Gate 5D artifacts (`phase5_5d_train_eval.py`, `GATE5D_REPORT.md`, `phase5/results_5d/`, `phase5/runs/gate5d/`). Audited 2026-12-30.
- **Mode:** CPU only (`CUDA_VISIBLE_DEVICES=-1` + `assert not torch.cuda.is_available()`), read-only except this file. No GPU kernels or CUDA allocations.
- **Verdict: `PASS WITH CAVEATS`**
- **Findings:** `CRITICAL 0` / `HIGH 0` / `MEDIUM 3` / `LOW 7`

**What holds.** Pre-registration SHA-256 matches `b67ce83` byte-for-byte and predates all 11 runs; blind splits (`fleurs_test.jsonl`, `cv_test.jsonl`) are never loaded. The clean-room TDT forward-backward loss matches `torchaudio.functional.rnnt_loss` at `D={0,1}`, a naive textbook double-loop DP to `0.0` (loss) / `5.83e-16` (grad) in FP64, and central finite differences to `4.95e-9` across all edge cases; the post-prereg in-place gradient buffer edit is bit-for-bit identical (`0.000e+00`) in FP32 and FP64. Real-checkpoint `5d_engram_pred` (`s42`, `s43`) passes exact `0.0` causality, `< 2e-6` streaming/packed-INT4 tensor parity, `0 / 385` `val_clean` packed-INT4 decode mismatches on both seeds, and exact `SparseAdam` untouched-row invariance. Chunked `O(T·W)` Local-SWA matches FP64 manual band-masked attention to `<= 1.49e-7`. All `396 / 396` per-run metrics and `184 / 184` 10,000-resample paired cluster bootstraps reproduce identically. Every architecture verdict (`5d_tdt` `PROMOTE`, `5d_stem4x_40ms` `PROMOTE`, `5d_swa_nope_g6` `DROP`, `5d_engram_pred` `DROP`) and the exploratory `5d_v3_combo_s42` synergy hold with **no GPU rerun required**.

**What needs correction or disclosure.** The Hankel STU fold-parity probe (`mel_T=240`) only tests sequences shorter than `half_width` (`enc_T <= 31/62`), hiding real tail truncation (`max_enc_diff = 2.31–3.49`) on normal-length audio (M1). Deployed W4A8 byte accounting assumes 2-byte FP16 block scales instead of ORT `MatMulNBits`'s 4-byte FP32 scales (`+0.191–0.195 MiB`), omits `group_size=64` on `EngramPredModule.{w_k, w_v}`, and omits post-fold `+118,784` parameter growth at `4×` (M2). `5d_tdt`'s reported `d=1/d=2` percentages (`92.7% / 6.0%`) do not match the saved JSONs (M3). Several minor reporting, latency-averaging, and git-hygiene details should be tightened before closing the gate (L1–L7).

---

## Verification matrix

| # | Check | Result | Independently reproduced |
|---|---|---|---|
| 1a | Pre-registration & chronology | **PASS** (local only; see L5) | `gate5d_prereg.json` SHA-256 `7c9c405b…8668f` matches `gate5d_prereg.sha256` and `git show b67ce83:phase5/gate5d_prereg.json` byte-for-byte. Commit `b67ce83` is `2026-12-28 02:37:12 -0300`; `phase5_5d_train_eval.py` created `02:38:50`; earliest run file (`5d_anchor_v2_s42/final_ema.pt`) written `03:22:35`. Post-prereg edit to `phase5_5d_tdt.py` (`20:33:08`, before `5d_v3_combo_s42`) is bit-for-bit identical (`0.000e+00` loss and grad diff in FP32 and FP64). None of the 11 runs triggered `epoch_resume.pt` (`resumed=False` on all 11). |
| 1b | Blind split integrity | **PASS** | `data/fleurs_test.jsonl` and `data/cv_test.jsonl` appear only in a docstring comment (`phase5_5d_train_eval.py:5`), never loaded or referenced in code. All 11 runs match `gate5d_prereg.json` active params, `grad_checkpoint`, and `0` skipped micro-batches (`peak_vram_reserved = 3,026–3,194 MiB < 3,200 MiB`). |
| 2a | TDT `D={0,1}` → RNN-T reduction | **PASS** | Across 4 random multi-length batches (incl. `T_b=1`, `U_b=0`, `T=20, U=12, V=31`), `loss_diff` = `0.0` to `1.53e-5` (`~1e-7` rel), `grad_z_tok` max diff = `3.28e-6` to `1.75e-5` (on `T=20, U=12`, `tdt_loss` FP32 is closer to FP64 ground truth, `9.64e-6`, than `torchaudio` FP32, `1.32e-5`); `grad_z_dur` = `0.0`. |
| 2b | TDT `D=(0,1,2,3,4)` naive DP & FP64 FD gradcheck | **PASS** | Independent textbook double-loop FP64 DP (no prefix scan) on a 5-item edge-case batch (`T_b=3 < D_max`, `T_b=1 & U_b=3`, `U_b=0`, `T_b=1 & U_b=0`, sentinel padded targets `-1, 0, 9999`, non-unit weights): `nll` max diff = **`0.000e+00`**, analytic vs autograd max diff = **`5.829e-16`**. Central FD over all `2,400` elements: max diff = **`4.951e-09`**. `U_max=0`: `loss_diff=0.0`, `grad_diff=5.551e-17`. Shift-invariance: `max |sum dL/dz_tok| = 2.082e-16`, `max |sum dL/dz_dur| = 2.776e-16`. Padded node grad: **`0.000e+00`**. |
| 2c | TDT `decode_greedy` logic | **PASS** | Synthetic scripted-logit test confirms `d=0` forbidden for blank (even at logit `+100`), `d=0..4` allowed for non-blank, `max_sym_per_frame=5` forced advance, exact `frames_evaluated`, `joint_evals`, and `sum(dur_hist) == joint_evals`. See L7 for benign `t+d > T_b` termination. |
| 3 | Real-ckpt Engram causality, streaming, packed-INT4 & `SparseAdam` | **PASS** | Tested on trained `5d_engram_pred_s42` (`|out_scale|_max=0.872`) and `s43` (`|out_scale|_max=0.838`) on CPU: (a) causality leak = **`0.000e+00`** (both); (b) FP32 parallel vs streaming = **`1.431e-6`** (both); (c) packed-INT4 bytes = `1,048,576 + 131,072 = 1.125 MiB`, packed vs fake-quant streaming = **`0.000e+00`** (both), packed streaming vs parallel fake-quant = `1.907e-6` (`s42`) / `1.311e-6` (`s43`), real `val_clean` greedy decode mismatches = **`0 / 385`** (`s42`) and **`0 / 385`** (`s43`); (d) `SparseAdam` touched strictly the `70/69` (`s42`) and `70/70` (`s43`) hashed rows (`0` outside). |
| 4a | Chunked `O(T·W)` Local-SWA parity | **PASS** | Verified vs manual FP64 band-masked attention (`|i-j| <= 16`) across `T ∈ {17, 64, 65, 157, 375}` with variable padding (incl. `len=1`, exact boundary `T=C+2R=64`, first chunked `T=65`): `max_abs_diff = 1.192e-7` to `1.490e-7`, `pad_max = 0.0`, `0` NaNs. |
| 4b | Hankel STU → `Conv1d` fold parity | **PARTIAL** | Exact (`1.91e-6` to `2.86e-6`) only at `mel_T=240` (`enc_T=30 <= 31` @ 8×, `enc_T=60 <= 62` @ 4×). At `mel_T ∈ {800, 1600}` and on real `val_clean` clips (`mean 12.065s`), `2.3–3.6%` of filter energy lies past `half_width`, yielding `max_enc_diff = 0.54–4.14`. See M1. |
| 5a | Per-run metrics & `10k` bootstraps (`seed=2026`) | **PASS** | Independently recomputed directly from `phase5/results_5d/utts/*.json`: **`396 / 396`** per-run metrics (WER, CER, tcWER, tcCER, Punct F1, Case Acc) and **`184 / 184`** 10k paired cluster bootstraps (core 4 arms vs anchor, `Engram-On − Engram-Off`, `5d_v3_combo_s42` vs `s42` anchor/stem4x/tdt) match `gate5d_summary.json` and `eval_results.json` identically. |
| 5b | Report & Notes vs JSON | **PARTIAL** | All WER, CER, tcWER, Punct F1, Case Acc, CI, p-value, VRAM, and long-audio tables match JSON. Discrepancies: `5d_tdt` `dur_hist` % (M3), `fEval` subset conflation (L1), `5d_engram_pred` RTF & `s42` CPU throttling (L2), unpersisted train losses (L3), combo additivity wording & `PHASE5_NOTES.md` Punct F1 delta (L4). |
| 6 | Active-param & deployed-byte accounting | **PARTIAL** | Unfolded active params (`±2.23%` core / `+2.24%` combo) and byte formulas match `count_params_and_bytes` identically. Undisclosed assumptions: 2-byte FP16 vs ORT 4-byte FP32 block scales (`+0.191–0.195 MiB`), `group_size=64` on `EngramPredModule.{w_k, w_v}`, and `+118,784` post-fold param growth at `4×` (`+3.14%` vs folded anchor). See M2. |

---

## MEDIUM

### M1 — The Hankel STU "algebraic fold parity (`1.4e-6 to 2.9e-6`)" check tests only `enc_T <= half_width`, hiding real tail truncation on normal audio
**Where:** `src/bemtevi/v2/phase5_5d_train_eval.py:710–715`, `src/bemtevi/v2/phase5_5d_verify.py:324–330`, `phase5/GATE5D_REPORT.md:38`

Both scripts probe fold parity on `probe_feats = torch.randn(2, 240, 80)` (`2.4s`). After subsampling, `enc_T = 30` at `8×` (`<= half_width = 31`) and `enc_T = 60` at `4×` (`<= half_width = 62`). When `enc_T <= half_width`, **zero** Hankel lags exceed the truncated `Conv1d` radius, so the probe only checks arithmetic identity on the untrimmed interior — never the truncation error incurred on real clips (`val_clean` mean length is `12.065s`, `enc_T ≈ 151` at `8×` / `302` at `4×`).

Testing the real trained `s42` checkpoints across longer inputs and on the first `80` real `val_clean` clips on CPU:

| Checkpoint (`s42`) | `hw` (`k`) | Mean STU tail energy (`lag > hw`) | Synthetic `max_abs_diff` (`mel_T=240 / 800 / 1600`) | 80-clip `val_clean` `max_enc_diff` | 80-clip Unfolded FP32 → Folded FP32 → Folded W4A8 WER |
|---|---:|---:|---:|---:|---|
| `5d_anchor_v2_s42` | `31` (`63`) | **`3.6%`** (`3.2–4.0%`) | `1.91e-6` / `0.537` / `0.883` | **`2.771`** | `66.80%` → `67.47%` (`+0.67 pp`) → `69.99%` (`+2.52 pp`) |
| `5d_stem4x_40ms_s42` | `62` (`125`) | **`2.3%`** (`1.9–2.7%`) | `2.86e-6` / `2.420` / `4.144` | **`3.488`** | `55.71%` → `55.32%` (`-0.39 pp`) → `57.84%` (`+2.52 pp`) |
| `5d_v3_combo_s42` | `62` (`125`) | **`2.3%`** (`2.1–2.7%`) | `2.38e-6` / `0.888` / `1.907` | **`2.311`** | `52.46%` → `52.18%` (`-0.28 pp`) → `53.92%` (`+1.74 pp`) |

**Impact:** None of the Gate 5D architecture verdicts are affected — the WER shift from STU tail truncation alone is modest (`-0.39` to `+0.67 pp` on 80 clips), and the majority of the `fold_w4a8 - fp32` delta (`+1.74` to `+2.52 pp`) is genuine zero-shot W4A8 quantization noise. However, reporting `1.4e-6 to 2.9e-6` as general "algebraic fold parity" without disclosing the `enc_T <= half_width` regime is misleading, and `fold_w4a8` conflates STU truncation with W4A8 quantization.

**Fix:** Relabel Section 2's row as **"Hankel STU → `Conv1d` interior fold parity (`T <= half_width`, `mel_T=240`)"**, add the long-clip truncation disclosure (`2.3–3.6%` tail energy past `±2.48s`, `max_enc_diff = 2.3–3.5` on real clips, small WER delta), and probe both `T <= hw` and `T > hw` in future gates (or record Folded FP32 WER separately from Folded W4A8).

### M2 — Deployed W4A8 byte accounting undercounts ORT FP32 scales, omits `group_size=64` on Engram projections, and omits post-fold `4×` param growth
**Where:** `src/bemtevi/v2/phase5_5d_models.py:456–458, 1062–1081`, `phase5/GATE5D_REPORT.md:111–120`

Three accounting details in `count_params_and_bytes` are not disclosed in `GATE5D_REPORT.md`:

1. **Block-scale byte width (`2 B` vs `4 B`):** `phase5_5d_models.py:1068` charges `n_blocks * 2` (FP16 scales), whereas the repo's actual ORT `MatMulNBits` byte model (`src/bemtevi/v2/mckp_onnx.py:121`) uses **FP32 4-byte scales** (`out_features * k_blocks * 4`). Under ORT `MatMulNBits` FP32 scales, every arm is **`+0.191–0.195 MiB`** larger:

   | Arm | `QATLinear` Blocks | Reported (`2 B` scales) | ORT `MatMulNBits` (`4 B` scales) | Delta |
   |---|---:|---:|---:|---:|
   | `5d_anchor_v2` / `5d_swa_nope_g6` | `99,904` | `8.397 MiB` | **`8.587 MiB`** | `+0.191 MiB` (`+199,808 B`) |
   | `5d_tdt` | `99,914` | `8.397 MiB` | **`8.588 MiB`** | `+0.191 MiB` (`+199,828 B`) |
   | `5d_stem4x_40ms` | `102,464` | `8.766 MiB` | **`8.961 MiB`** | `+0.195 MiB` (`+204,928 B`) |
   | `5d_engram_pred` | `100,416` | `9.542 MiB` | **`9.734 MiB`** | `+0.192 MiB` (`+200,832 B`) |
   | `5d_v3_combo` | `102,474` | `8.767 MiB` | **`8.962 MiB`** | `+0.195 MiB` (`+204,948 B`) |

   *(Note: Table 5C explicitly labels non-linear tensors `FP16 Other Bytes`; if CPU ORT exports those non-QAT tensors in FP32, add another `+2.11–2.32 MiB`. Also `ctc_head` is conservatively included in deployed bytes across all arms.)*

2. **Non-uniform `group_size=64` on `5d_engram_pred`:** Because `d_e = 64 < 128`, `EngramPredModule.w_k` and `w_v` use `QATLinear(..., group_size=64)` (`phase5_5d_models.py:456–458`), whereas all other `109` `QATLinear` layers use `group_size=128`. All `QATLinear` layers pass `in_features % group_size == 0` (`non_div = []`).
3. **Post-fold parameter count at `4×`:** Folding `BidirectionalHankelSTUV2` (`17,152` params/layer) into `Conv1d` removes `8,192` params at `8×` (`k=63` → `13,893,152` folded params), but **adds `118,784` params** at `4×` (`k=125` → `14,330,016` folded params for `5d_stem4x_40ms` and `14,331,301` for `5d_v3_combo`), making folded `4×` active params **`+3.14%`** (`+3.15%` combo) above folded `5d_anchor_v2` (pre-registered unfolded `active_params` strictly satisfy `+2.23% <= 3%`).

**Fix:** Footnote Table 5C with the `2 B` FP16 scale assumption (and the `+0.191–0.195 MiB` ORT FP32-scale equivalent), disclose `group_size=64` on `EngramPredModule.{w_k, w_v}`, and note folded vs unfolded parameter counts at `4×`.

### M3 — `5d_tdt` `8×` duration-histogram percentages (`92.7%` / `6.0%`) in `GATE5D_REPORT.md` do not match the saved JSONs
**Where:** `phase5/GATE5D_REPORT.md:97`

The report states: *"At `8×` (`80ms`), each frame is already long enough that `5d_tdt` mostly chooses `d=1` (`92.7%`) and `d=2` (`6.0%`)"*. Across all saved splits and precisions of `5d_tdt`, those exact percentages do not appear:
- `5d_tdt_s42` (`val_clean` FP32): `dur_hist = [344, 51255, 3339, 0, 0]` → **`d=1: 93.3%`, `d=2: 6.1%`, `d=0: 0.6%`**.
- `5d_tdt_s43` (`val_clean` FP32): `dur_hist = [343, 47107, 5413, 0, 0]` → **`d=1: 89.1%`, `d=2: 10.2%`, `d=0: 0.6%`**.
- **2-seed pooled `val_clean` FP32:** **`d=1: 91.2%` (`98,362 / 107,801`), `d=2: 8.1%` (`8,752 / 107,801`), `d=0: 0.6%`**.

*(By contrast, `5d_v3_combo_s42`'s `dur_hist = [59, 3426, 45558, 7044, 0]` → `81.2%` `d=2`, `12.6%` `d=3`, `6.1%` `d=1`, `0.1%` `d=0` matches the JSON exactly.)*

**Fix:** Replace `92.7%` / `6.0%` with the exact 2-seed pooled `val_clean` FP32 figures **`91.2%` (`d=1`) and `8.1%` (`d=2`)** (or `93.3%/6.1%` for `s42`, `89.1%/10.2%` for `s43`).

---

## LOW

- **L1 — `fEval` subset conflation on `5d_v3_combo_s42`.** `GATE5D_REPORT.md:16, 97` and `PHASE5_NOTES.md:22` pair `fEval = 0.490` (`51.0%` skipped, from the **50-clip** CPU latency benchmark `frames_eval_ratio = 0.4901`) in the same parenthetical as `dur_hist = [59, 3426, 45558, 7044, 0]` (from the full **385-clip** `val_clean` FP32 eval, where `frames_eval_ratio = 0.4844` → **`51.6%` skipped**, `joint_evals_per_frame = 0.4849`). **Fix:** cite `fEval = 0.484` (`51.6%` skipped) alongside `val_clean`'s `dur_hist` and `fEval = 0.490` (`51.0%` skipped) strictly in the 50-clip CPU latency table.
- **L2 — `5d_engram_pred` mean RTF mismatch and `s42` host throttling.** `GATE5D_REPORT.md:94` reports `RTF = 0.0139` (`1 / 72.17`, the reciprocal of the arithmetic mean of `xRT`s) instead of the true 2-seed mean **`0.0142`** (`(0.01626 + 0.01207) / 2 = 0.01417`, matching `170.91 ms / 12,065 ms`). Also note that `5d_engram_pred_s42` experienced host/GPU contention during benchmarking (`encode_ms = 88.79 ms` vs `66.07 ms` on `s43` and `62–66 ms` on `5d_anchor_v2`, and `long_audio_s42` GPU `60s = 74.89 ms` vs `30.64 ms` on `5d_anchor_v2` despite identical encoders), slightly inflating the reported `1.69×` CPU latency ratio (`s43` alone is `145.7 ms` = `1.44×` vs anchor mean). **Fix:** correct `0.0139` → `0.0142` and footnote `s42` host contention.
- **L3 — Unpersisted training RNN-T losses.** `GATE5D_REPORT.md:86` cites `5d_engram_pred_s43` training RNN-T loss `2.040` vs `5d_anchor_v2`'s `2.281` as overfitting evidence, but per-step/per-epoch training losses are not stored in `eval_results.json`, `gate5d_summary.json`, or any log under `phase5/`. The causal `Engram-On − Engram-Off` degradation (`+1.32 pp` FP32 `p < 2e-4`, `+0.88 pp` W4A8 `p = 0.0012`) already proves `DROP` without relying on unpersisted stdout figures. **Fix:** label `2.040 / 2.281` as console-observed (unpersisted) or persist final-epoch training losses in future runners.
- **L4 — `5d_v3_combo_s42` "strictly additive" wording and unmatched `PHASE5_NOTES.md` Punct F1 delta.** On matched `s42`, `5d_tdt_s42` (`-5.38 pp` FP32 / `-4.41 pp` W4A8) + `5d_stem4x_40ms_s42` (`-9.49 pp` / `-9.05 pp`) sum to `-14.87 pp` / `-13.46 pp`, while `5d_v3_combo_s42` achieves `-13.03 pp` / `-11.85 pp` (**`87.6%` / `88.0%`** of linear sum — strongly complementary, mildly sub-additive on WER, while `101.1%` super-additive on FP32 CER `-15.81` vs `-15.64 pp`), and remains a single-seed exploratory run. Separately, `PHASE5_NOTES.md:22` reports `+11.20 pp` macro Punct F1 (`24.36 − 13.16`, comparing `s42` combo against the **2-seed** anchor mean); vs matched `5d_anchor_v2_s42` (`13.09%`), the delta is **`+11.27 pp`**. **Fix:** change "strictly additive" on WER to "strongly complementary (~88% of linear WER sum, ~100% additive on CER, single-seed exploratory)" and update `+11.20 pp` → `+11.27 pp` (vs `s42` anchor).
- **L5 — Git hygiene & local-only chronology.** Commit `b67ce83` is unpushed (`ahead 1`); `phase5_5d_train_eval.py`, `GATE5D_REPORT.md`, and `phase5/results_5d/` are untracked; `phase5_5d_tdt.py` has an uncommitted post-prereg edit (verified `0.0` diff). Local NTFS timestamps are consistent, but external timestamp proof requires pushing. **Fix:** commit and push all Gate 5D scripts, reports, and summary artifacts.
- **L6 — Latent `epoch_resume.pt` bookkeeping bug.** Never triggered in Gate 5D (`resumed=False` on all 11 runs), but in `phase5_5d_train_eval.py:765` `total_elapsed = round(time.perf_counter() - t0, 1)` omits `elapsed_prev_sec` on a resumed run (causing `total_elapsed < train_elapsed`), and `peak_vram_*` would only record post-resume epochs. **Fix:** include `elapsed_prev_sec` in `total_elapsed` and persist `max_peak_vram_*` in `epoch_resume.pt` before reusing the runner.
- **L7 — Benign TDT greedy end-of-utterance overshoot (`t + d > T_b`).** In `tdt_loss`, transitions overshooting `T_b` are forbidden (terminal absorption requires `t + d == T_b`), whereas `decode_greedy` (`phase5_5d_models.py:937–956`) allows `t += d` to exceed `T_b` and terminates the loop (standard Xu et al. / NeMo TDT greedy behavior). **Fix:** note this standard train/decode boundary convention in a one-line docstring comment.

---

## Decisions

| Item | Audit position |
|---|---|
| **`5d_tdt` → `PROMOTE`** | **Supported.** Exact clean-room math verified from first principles (`0.0` vs naive DP, `4.95e-9` FD); `-5.38 pp` FP32 / `-5.17 pp` W4A8 (`p < 2e-4`), `-25.5%` joint calls/frame, `~0` extra bytes. |
| **`5d_stem4x_40ms` → `PROMOTE`** | **Supported.** Largest single gain (`-8.56 pp` FP32 / `-8.84 pp` W4A8, `p < 2e-4`) within pre-registered unfolded active-param budget (`+2.23%`); note `+118,784` post-fold `k=125` params (M2) and `1.48×` standalone CPU latency. |
| **`5d_swa_nope_g6` → `DROP`** | **Supported.** Chunked `O(T·W)` implementation is mathematically exact (`<= 1.49e-7`), yet regresses WER (`+0.56 pp` FP32 `p=0.0488`, `+0.84 pp` W4A8 `p=0.0124`) for only `1.08–1.09×` CPU speedup. |
| **`5d_engram_pred` → `DROP`** | **Supported.** Real-checkpoint causality, streaming, packed-INT4 (`0/385` mismatches on both seeds), and `SparseAdam` all work cleanly, yet Engram degrades WER (`+3.37 pp` vs anchor, `+1.32 pp` `On−Off`, `p < 2e-4`). Keep Engram in external Gate 5N LM rescoring. |
| **`5d_v3_combo_s42` (`4×` + `TDT`) → `bemtevi v3` Blueprint** | **Supported as exploratory champion.** Beats both `5d_stem4x_40ms_s42` (`-3.54 pp` WER / `-8.93 pp` CER, `p < 2e-4`) and `5d_tdt_s42` (`-7.66 pp` WER, `p < 2e-4`) while skipping `51.6%` (`val_clean`) / `51.0%` (CPU bench) of `40ms` frames and neutralizing decoder latency (`38.4 ms/clip`). Verify multi-seed stability during cloud scale-up. |

**Before closing the gate:** apply the documentation/accounting fixes for **M1–M3** and **L1–L5** in `GATE5D_REPORT.md` and `PHASE5_NOTES.md`, and commit + push the Gate 5D code and results. **No GPU rerun is needed.**
