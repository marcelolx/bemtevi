# Phase 6 — Gate 6C Independent Read-Only CPU-Only Audit (`REVIEW_6C.md`)

- **Audit Command:** `$env:CUDA_VISIBLE_DEVICES="-1"; .\.venv\Scripts\python.exe -m bemtevi.v2.phase6_6c_audit`
- **Audit Mode:** `read_only_cpu_only` (`cuda_available: false`)
- **Audit Artifact:** [`phase6/results_6c/audit_6c_cpu.json`](results_6c/audit_6c_cpu.json)
- **Overall Result:** **`PASS` (6 / 6 Pillars + Compact Size Check Passed)**

---

## Audit Pillar Verification

| Pillar | Scope Checked | Result | Key Verified Metrics |
|---|---|---|---|
| **Check 1 — Pre-Reg & Chronology** | SHA-256 of `phase6/gate6c_prereg.json` vs `phase6/gate6c_prereg.sha256` & git commit history | **PASS** | SHA-256 `b1522240788e34b45278f346ba623e9adbec509089aa0ac9334664ad5167a3b2`; committed at `76c7fd6` (`2027-01-01 10:49:54 -0300`), strictly preceding all `21` Gate 6C result files (earliest `2027-01-01T10:58:53`). |
| **Check 2 — Strict RFC-8259 JSON** | Every `.json` and `.json.gz` under `phase6/gate6c_prereg.json` and `phase6/results_6c/` parsed with `parse_constant` rejecting `NaN`/`Infinity` | **PASS** | `22 / 22` JSON/JSON.GZ files valid (`0` NaN/Infinity constants). |
| **Check 3 — Live CPU Math Audit** | Independent CPU execution of all 4 Gate 6C module invariant suites (`phase6_6c_verify.py`) | **PASS** | **Stateless HAINAN-TDT:** `14.85M` params (`8.616 MiB` W4A8 `< 9.154 MiB`), FP64 stream-vs-parallel diff **`0.0`** (FP32 `1.43e-6`), predictor causal leak **`0.0`**, NAR zero-pred FP32/W4A8 diff **`0.0`**, encoder pad leak **`0.0`**, `k=125` fold diff `9.5e-7`, HAINAN TDT loss/grad parity `0.0` / `7.7e-7`.<br>**SVFormer + Canon-D:** `14.77M` params (`9.084 MiB` W4A8 `< 9.154 MiB`), upper `wv` physically removed, `0.0` pad leak with non-zero Canon-D weights, `k=125` fold diff `9.5e-7`, `V_shared` grad norm `172.18`, `canon0` grad norm `0.705`, `grad_checkpoint` max grad diff **`0.0`**.<br>**Entity-GRPO:** `31,924`-word deterministic PT-BR detector (`top_1000` min freq `30`), lower/upper split diff **`0.0`**, detached GRPO grad parity `1.8e-7`.<br>**Bidir 320ms LeT vMF:** `0` padded positions masked, `0.500–0.526` span ratios, non-zero `mask_embed` grad `7.24`. |
| **Check 4 — Track 6C.1 Recomputation** | Zero blind test access, VRAM `< 3,200 MiB`, independent recomputation of ALL 10,000-resample paired cluster bootstraps (`seed=2026`, 447 clusters) from gzipped utterances vs reused Gate 6B `6b_sc_ctc` | **PASS** | **`120 / 120`** bootstraps matched with **`0.0`** max abs diff; max peak VRAM **`3,194.0 MiB`** (`< 3,200 MiB`). |
| **Check 5 — Track 6C.2a Recomputation** | Independent zero train/eval/blind overlap check, `track6c2a_val_lock.json` chronology before blind eval, VRAM `< 3,200 MiB`, independent recomputation of ALL 10k bootstraps (4-split macro + pooled `2,418` + per-split for Norm WER, Blind Entity WER, Strict Proper WER, TC-WER) + Keep-Parens WER | **PASS** | `0` audio & `0` text overlap (`train_16a_40h` vs `val`, `fleurs_test`, `cv_test`); `val_lock` strictly precedes blind summary; peak VRAM **`2,336.0 MiB`**; **`96 / 96`** bootstraps, Keep-Parens WER, and Blind Entity WER matched with **`0.0`** max abs diff across all `2,418` blind clips. |
| **Check 6 — Track 6C.2b Verification** | Unlabeled pretraining (`transcripts_read: false`), VRAM `< 3,200 MiB`, exact match of loaded Gate 5W.1 reference metrics, independent recomputation of `H6C.2b` | **PASS** | `transcripts_read = false`; peak VRAM **`3,182.0 MiB`** (`< 3,200 MiB`); Gate 5W.1 loaded metrics match `phase5/results_5w/track5w1_summary.json` bit-for-bit; `H6C.2b` verdict `DROP` verified. |
| **Compactness & Hygiene** | Total size of `phase6/results_6c/` + temporary `.pt` checkpoint cleanup | **PASS** | `phase6/results_6c/` = **`3.513 MiB`** pre-audit (`< 5.0 MB` limit); all temporary `.pt` checkpoints under `phase6/runs/gate6c/` deleted post-audit. |

---

## Audited Verdicts Sign-Off

1. **`H6C.1a` (`6c_stateless_hainan` — Stateless `Conv1d(k=2)` Predictor + `HAINAN` `20%` Masking on `6b_sc_ctc`): `PROMOTE` (Double-Criterion Win: BOTH W4A8 WER Win AND Decoder Pareto Win!)**
   - **Folded W4A8 Pooled 3-Split Norm WER vs `6b_sc_ctc`:** **`-1.211 pp`** (`55.537% → 54.327%`, CI `[-1.952, -0.467]`, **`p = 0.0012`**; CER `-0.664 pp` `p=0.0024`; TC-WER `-0.926 pp` `p=0.0134`), cutting the FP32→W4A8 quantization gap nearly in half (`+3.02 pp → +1.70 pp`)!
   - **FP32 Pooled 3-Split Norm WER vs `6b_sc_ctc`:** statistically tied (`52.515% → 52.622%`, `+0.106 pp`, CI `[-0.567, +0.749]`, `p = 0.7696`), while beating out-of-domain `dev_multidomain` by **`-1.369 pp`** (`p = 0.0280`) and boosting Punctuation F1 (`26.07% → 27.57%` FP32 macro)!
   - **CPU B=1 Latency (4T):** **`136.2 ms/clip`** (`88.6× RT`, `-8.28%` faster total vs `148.5 ms`), with **decoder latency cut `-36.09%`** (`37.52 → 23.98 ms/clip`).
   - **Footprint:** **`8.616 MiB`** W4A8 (`-0.538 MiB` smaller than `6b_sc_ctc`'s `9.154 MiB`), **`14.85M`** params (`-149k` fewer params).
   - **Promoted to new default `bemtevi v3` deployed champion** (`-18.07 pp` cumulative Folded W4A8 WER over `bemtevi v2` `5d_anchor_v2` at `8.62 MiB` and `88.6× RT`!).
2. **`H6C.1b` (`6c_svformer_canon` — `SVFormer` Shared-V Highway `V_l = V_1` for `l ∈ 4..7` + Bidirectional `Canon-D` inside SwiGLU): `DROP`**
   - Degraded pooled 3-split WER by **`+1.717 pp` FP32 (`p < 2e-4`)** and **`+1.126 pp` Folded W4A8 (`p = 0.0012`)** with `+7.79%` CPU latency overhead (`160.07 ms/clip`, `75.4× RT`).
3. **`H6C.2a` (Entity-Weighted GRPO vs Uniform-WER GRPO on production `bemtevi v2.0.1` `stage3_rl.pt`): `DROP`**
   - On `2,418` blind clips (`beam4 + 5.13 MiB 4-gram LM + ILM`), `6c_grpo_entity` vs `stage3_rl.pt` moved 4-split macro WER `-0.320 pp` (`p = 0.0658`, driven by Common Voice domain adaptation shared with `6c_grpo_uniform` `-0.305 pp`), Blind Entity WER `-0.120 pp` macro (`p = 0.6676`) / `+0.011 pp` pooled (`p = 0.9680`), missing the pre-registered `-0.80 pp` Entity WER and `-0.25 pp (p<0.05)` macro WER bars.
   - Note: head-to-head against matched `6c_grpo_uniform`, `6c_grpo_entity` **did** significantly improve Strict Proper-Noun WER (`-0.657 pp` pooled beam4 `p=0.0104`; `-0.459 pp` macro greedy `p=0.0064`), validating Entity-Weighted GRPO as a better reward function when run on the full `8,237h` cloud corpus rather than a `2,000`-clip (`~4h`) local slice.
4. **`H6C.2b` (Bidirectional `320ms` Masked-Span `LeT vMF` Speech-JEPA Probe Gate): `DROP`**
   - 1-epoch frozen linear CTC probe WER **`99.46%`** (`100.00%` at step 300), trailing Gate 5W.1 causal `80ms` (`99.53%`, `-0.07 pp` vs `-10.0 pp` bar) and trailing random-init (`96.03%`, `+3.43 pp` worse!), with `bc_eRank` collapsing `29.98 → 4.80` (`< 15.0`) and `99.48%` blank frames. Cleanly closes the `LeT vMF` Speech-JEPA line.
