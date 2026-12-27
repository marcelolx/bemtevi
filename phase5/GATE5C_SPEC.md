# Phase 5 — Gate 5C Worker Spec (`bemtevi`: Unlabeled PT-BR Speech-JEPA Pretraining + `AdaJEPA` Online Noise TTA)

## Mission
Execute **Phase 5 — Gate 5C** strictly locally on Windows GTX 1650 (`$0.00` cloud spend) in `C:\Users\marce\projects\bemtevi` on branch `phase5-bemtevi-v3` (already checked out and pushed at `64b72cb`).

Directly tests two Phase 5 hypotheses aimed at pushing **`bemtevi` ASR WER even lower** (especially closing the acoustic near-miss & `+1.12 to +3.44 pp` unseen-noise gap exposed by `phase5/BEMTEVI_V2_ERROR_AUTOPSY.md`):
1. **5C.1 — Unlabeled PT-BR Speech-JEPA Pretraining (`LeVJEPA` vs `LeVJEPA+E2EWAM` vs Clean-Room `SpidR 2.0 + ReJEPA log-cosh`):** Does unlabeled pretraining on our local 600h commercial-safe PT-BR audio (`data/train_v5_clean.jsonl`, waveforms ONLY, zero transcripts) beat from-scratch `FastConformerV2ASR` (`41a_g6`) on downstream 40h labeled clean + unseen-noise WER?
2. **5C.2 — `AdaJEPA` / Unsupervised Online Test-Time Speaker & Room Adaptation (TTA) on Production `97.9M` `bemtevi v2` (`stage3_rl.pt`):** Can 1-to-3 step unsupervised FP32 adaptation on Norm/Gate/last-layer parameters close the `+1.12 pp` `fleurs_test_spk` / `+3.44 pp` `cv_test_spk` noise gap without blank-collapse or `val_clean` regression?

## Hard Invariants & Discipline
1. **Local GTX 1650 Only (`$0.00` cloud):** Pure FP32, call `torch.cuda.set_per_process_memory_fraction(0.78, device=0)` (`peak_vram < 3,200 MiB`), NEVER set `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64`. Never touch `C:\Users\marce\projects\Delevo`, `main` branch, or any cloud APIs.
2. **Commercial-Safe & Clean-Room Only:** ZERO Meta `SpidR 2.0` checkpoints (`CC-BY-NC-4.0`) — 100% clean-room PyTorch implementation. Only use local commercial-safe `data/train_v5_clean.jsonl` (verify 0 overlap with `val`, `fleurs_test`, `cv_test`).
3. **Pre-Registration Before GPU Training:** Commit `phase5/gate5c_prereg.json` + SHA-256 on `phase5-bemtevi-v3` BEFORE starting any GPU run.
4. **`2612.26987` Guardrail:** NEVER judge Speech-JEPA by self-prediction loss alone! Always measure BOTH (a) **frozen-encoder linear CTC probe WER** AND (b) **end-to-end 40h fine-tuned FP32 + W4A8 norm WER, CER, true-case WER, Punct F1** across `val_clean` (`385`), `val_spk` (`385`), and `dev_multidomain` (`300`), with `10,000`-resample paired cluster bootstraps (`paired_cluster_bootstrap_v2`)!

---

## Sub-Gate 5C.1 — Unlabeled PT-BR Speech-JEPA Pretraining Bake-Off (`2` seeds `42, 43`, GTX 1650 FP32)

- **Encoder / ASR Architecture:** Exact Gate 4.1A `41a_g6` `FastConformerV2ASR` config (`src/bemtevi/v2/run_gate41a.py`, `use_g6_attn_gate=True`, `use_direct_ag=False`, `vocab=1536` `ptbr_truecase_1536.model`).
- **Pretraining Data:** Waveforms ONLY (zero transcripts) from `data/train_v5_clean.jsonl` (600h commercial-safe PT-BR; stream random batches for fixed wall-clock / step budget, e.g., `4,000–6,000` steps `~15–20 min` per seed on GTX 1650 FP32 so all 3 pretrained arms × 2 seeds fit cleanly in ~2 hours!).
- **4 Controlled Arms (`2` seeds `42, 43` each, identical 40h labeled fine-tune recipe from `run_gate41a.py`):**
  1. `5c_scratch`: 40h supervised from scratch (exact `41a_g6` anchor).
  2. `5c_levjepa` (**`LeVJEPA` `arXiv:2608.27395`**): Single encoder (no EMA teacher, no separate predictor) + lightweight MLP projector + **`SIGReg`** isotropic covariance regularizer + **`SADL`** + **75% random frame dropping** (massive speed/VRAM win on GTX 1650!).
  3. `5c_levjepa_e2ewam` (**`LeVJEPA + E2EWAM` `arXiv:2611.41351`**): Adds **5-line Temporal Frequency Domain Loss** (rFFT magnitude/spectral consistency loss along the time axis on active speech frames, defeating the slow-feature shortcut of `2612.26987`!) + silence-frame energy mask guard.
  4. `5c_spidr2_logcosh` (**Clean-room `SpidR 2.0` `arXiv:2611.01143` + `ReJEPA` overflow-safe `log-cosh` `arXiv:2611.31910`**): Multi-layer online EMA teacher targets across intermediate encoder layers (e.g., layers `[2, 5, 8]`) predicted from span-masked student frames with overflow-safe `log-cosh` loss (`abs(x) + softplus(-2*abs(x)) - log(2)`).
- **Diagnostics & Downstream Fine-Tune (for every arm × seed):**
  - Pre-FT diagnostic: effective rank (`erank`) of encoder latents + **frozen-encoder linear CTC probe** (`300` steps on 40h) on `val_clean` & `val_spk` (proves whether representations capture phonetic content vs slow-feature collapse!).
  - Full 40h labeled fine-tune (identical epochs/steps & LR schedule vs `5c_scratch`, with optional warm encoder LR `0.5×` if pre-registered, or matched schedule): evaluate FP32 & W4A8 on `val_clean`, `val_spk`, `dev_multidomain` (`norm_wer`, `norm_cer`, `tc_wer`, `punct_f1`) + 10k paired cluster bootstraps vs `5c_scratch`!

---

## Sub-Gate 5C.2 — `AdaJEPA` (`2606.32026`) / Unsupervised Online Test-Time Speaker & Room Adaptation (TTA) on Production `97.9M` `bemtevi v2`

Directly attack `bemtevi v2`'s unseen-noise gap (`fleurs_test_spk` `+1.12 pp`, `cv_test_spk` `+3.44 pp`) on the real production `97.9M` `stage3_rl.pt` (`phase4/ckpts_v2/runs/bemtevi_v2_98m_stage3_rl/stage3_rl.pt`, loaded in FP32 on GTX 1650 with `mem_frac=0.78`, freezing all weights except Norm scales/biases + G6 gate biases or last encoder block, so VRAM stays `< 2.6 GB`!):
- **Strict Anti-Leakage Tuning:** Tune TTA method, step count (`1` vs `3`), LR, and blank-collapse guardrail **strictly on `val_clean` + `val_spk`** (`385` clips each) — NEVER tune on blind test sets!
- **3 Unsupervised TTA Arms (all episodic per-utterance reset + test 1 streaming multi-utterance session-adaptation control where speaker/room persists across 10 clips!):**
  1. `tta_none`: Zero-adaptation baseline (`stage3_rl.pt` greedy).
  2. `tta_ctc_ent_div` (**SUTA / Tent CTC Entropy Minimization + Non-Blank Diversity Guard**): 1–3 gradient steps minimizing `H(p_ctc_nonblank) - λ * H(mean_t p_ctc)` on Norm/Gate params (preventing trivial all-blank collapse!).
  3. `tta_adajepa_consist` (**`AdaJEPA`-style Masked Temporal Self-Consistency + Acoustic Invariance**): 1–3 gradient steps matching masked/time-jittered encoder latents to clean-view stop-grad latents + CTC self-consistency on Norm/Gate params.
- **Blind Verification (ONLY the single locked `val` winner, zero test tuning!):**
  - Evaluate the locked `val` winner on **`cv_test_clean`, `cv_test_spk`** (`300` clips each) and **`fleurs_test_spk`** (`909` clips) with `10,000`-resample paired cluster bootstraps vs `tta_none`, reporting exact WER/CER/tcWER deltas, blank-collapse rate (`0%` required), and wall-clock latency overhead (`ms/clip`)!

---

## Deliverables & Independent Read-Only CPU-Only Audit
1. Code under `src/bemtevi/v2/phase5_5c_*.py`, results under `phase5/results_5c/`, full report `phase5/GATE5C_REPORT.md` (with clear `PROMOTE` / `CONDITIONAL` / `DROP` verdicts for `bemtevi v3`!), and summary appended to `phase5/PHASE5_NOTES.md`.
2. **Independent Read-Only CPU-Only Audit (`phase5/REVIEW_5C.md`):** Dispatch a clean-context read-only CPU-only auditor (NEVER touch GPU during audit!) to check zero leakage, zero Meta NC weights, exact `10k` bootstrap reproduction, `2612.26987` probe vs fine-tune alignment, and TTA latency/blank-collapse honesty; independently verify & fix every finding.
3. Delete bulky temporary `.pt` checkpoints under `phase5/runs/` (keep compact JSONs & reports only), commit cleanly on `phase5-bemtevi-v3`, push `origin phase5-bemtevi-v3`, and report via `worker_done`!

Placement: this machine (local), set up on this machine.
