# Phase 4 — Step 4.1 Worker Spec (`bemtevi v2` Local `$0.00` Architecture Mini-Gate, `{2,4,8}`-Bit MCKP ONNX, WER-RL & Runpod Cloud Harness)

## 0. Mission & Hard Guardrails
Prepare, verify, and de-risk **every single piece of `bemtevi v2` (`12k–15k h` commercial-safe PT-BR ASR, true-case + punctuation + digits, single-digit WER target)** locally for **`$0.00`** on Windows GTX 1650 before spinning up any paid Runpod GPU pod!

- **Workspace:** `C:\Users\marce\projects\bemtevi` on git branch **`v2-phase4`** (DO NOT touch `main`, DO NOT modify or overwrite `bemtevi v1.0` files in `phase2/` or `src/bemtevi/train/`, DO NOT touch `C:\Users\marce\projects\Delevo`, DO NOT spin up any Runpod pod or push to Hugging Face!).
- **Python Venv:** `C:\Users\marce\projects\bemtevi\.venv\Scripts\python.exe` (`torch 2.14.1+cu126`, `torchaudio 2.11.0+cu126`, `onnx 1.24.0`, `onnxscript 0.7.2`, `onnxruntime 1.32.0`, `soundfile`, `jiwer`, `sentencepiece`, `datasets`, `huggingface_hub`, `bemtevi` editable install).
- **Hardware & Shell Discipline (Windows 11, PowerShell 5.1, GTX 1650 4 GB VRAM):**
  - Use `;` not `&&`, no heredocs `<<`.
  - Pure FP32 on GTX 1650 (faster than FP16 AMP on TU117).
  - Always call `torch.cuda.set_per_process_memory_fraction(0.78, device=0)` (`< 3.2 GB` reserved VRAM) and NEVER set `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64`.
- **Self-Contained Package Discipline:** Put ALL new `v2` code in `src/bemtevi/v2/` with **ZERO imports from `whistle_ptbr`** (port needed helpers cleanly from `phase2/scripts_archive/`!) so `git clone` of `bemtevi` on Runpod works out-of-the-box with zero external repo dependencies.
- **Commercial-Safe Licensing Only:** Strictly `CC0` / `CC-BY-3.0` / `CC-BY-4.0` / `Apache-2.0`. NEVER include `CORAA`, `NURC-SP`, `CETUC`, `TEDx`, `Emilia` core (`CC-BY-NC-4.0`), GPL, or AGPL code.
- **Machine-Enforced Pre-Registration:** Commit `phase4/results_41/gate41_prereg.json` (plus SHA-256 verification inside the runner) strictly BEFORE launching any Gate 4.1A GPU training run!

---

## 1. Gate 4.1A — 40h Controlled Architecture + True-Case Tokenizer Mini-Gate (`$0.00`, GTX 1650)

### 1.1 Self-Contained Text Normalizer & 1,536-Token True-Case Tokenizer (`src/bemtevi/v2/text_norm.py`, `tokenizer.py`)
1. Implement TWO deterministic normalizers:
   - `normalize_ptbr_eval(text)`: exact lowercase, punctuation-stripped, diacritic-preserving normalizer matching `bemtevi v1.0` (`phase2/scripts_archive/prep_16a.py`) for 100% apples-to-apples normalized WER/CER comparison.
   - `normalize_ptbr_truecase(text)`: preserves PT-BR diacritics (`áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ`), true-case capitalization, digits (`0–9`), and clean standard punctuation (`. , ? ! : ; - %`), normalizing curly quotes/dashes/ellipsis/multiple spaces and stripping HTML/emojis/control chars.
2. Train **`phase4/tokenizer/ptbr_truecase_1536.model`** (SentencePiece Unigram, `vocab_size=1536`, `<blk>=0`, `character_coverage=0.9999`, `byte_fallback=False` or verified clean PT-BR charset) strictly on commercial-safe `data/train_v5_clean.jsonl` (zero `val`/`fleurs_test`/`cv_test` overlap — assert `0` test text overlap!).
   - Verify token rate (`tok/s` vs `12.50 frames/s` at 8× subsampling) and assert **`0` `T < U` CTC/RNN-T length violations** across `train_16a_40h.jsonl`, `val.jsonl`, and `dev_multidomain_16a.jsonl`!

### 1.2 `FastConformerV2ASR` (`src/bemtevi/v2/model_v2.py`)
Build a clean, modular `FastConformerV2ASR` keeping `bemtevi v1.0`'s verified core (`8×` stem, `C1` Bidirectional Padding-Masked Unit-Norm Hankel STU `K=16` → folds offline to `Conv1d(k=63)`, Dynamic RoPE QK-Norm MHSA, SwiGLU Macaron FFNs, Hybrid RNN-T + `0.3` CTC, exact ORT-matched `QATLinear` supporting `bits in {2, 4, 8}`!) and adding two clean, toggleable Phase 3 upgrades:
1. **`use_g6_attn_gate: bool`** (Gate 3C/3F candidate): Per-head sigmoid output gate on EVERY encoder attention layer (`g_proj = QATLinear(dim, n_heads, bias=True)`, zero-init weights, bias `+2.0` or standard zero-init — test & document exact init so training starts cleanly; multiplies `(B, n_heads, T, head_dim)` by `sigmoid(g)` before `wo`!).
2. **`use_direct_ag: bool`** (Gate 3B+/3F candidate): Algebraically weight-foldable **`R=1` per-layer `(shift, scale, gate)`** around sublayers (`ffn1`, `attn`, `mixer`, `ffn2`) with zero-init `shift`/`scale`/`gate` (`h = norm(x) * (1 + scale) + shift`, `y = sublayer(h) * (1 + gate)`), PLUS an exact **`fold_v2_for_export()`** method that folds BOTH STU → `Conv1d(k=63)` AND `direct_ag` into norm weights, linear biases, and output projection rows — verify **`max_abs_diff < 1e-4` FP32** between unfolded and folded forward passes and exact **`0` extra inference MACs**!

### 1.3 Pre-Registered 5-Arm × 2-Seed Controlled Comparison (`seeds 42, 43`, `train_16a_40h.jsonl`)
Use a fast pilot scale matching Phase 1.6A (`d_model=256, n_layers=8, ffn_hidden=640, n_heads=4, pred_dim=256, joint_dim=256`, `~15.5M` params, `in_features` multiples of 128 everywhere for exact block-128 W4A8!) with exact per-parameter name-seeded init parity across shared tensors, identical data order, HybridMuon + online disjoint DSP augmentation (`augment.py`), and CPU EMA:
1. `41a_v1_norm1024`: Exact `v1.0` arch (`use_g6=False, use_direct_ag=False`) + `1024`-tok lowercase tokenizer (anchor!).
2. `41a_truecase1536`: Exact `v1.0` arch + **`1536`-tok true-case + punctuation + digits** tokenizer.
3. `41a_g6`: True-case + **`use_g6_attn_gate=True`**.
4. `41a_direct_ag`: True-case + **`use_direct_ag=True`**.
5. `41a_g6_plus_ag`: True-case + **`use_g6_attn_gate=True` + `use_direct_ag=True`**.

Evaluate EVERY arm on **both FP32 and folded-`k=63` zero-shot ORT-matched `W4A8`** across `val.jsonl` (385 Clean), `val_spk` (385 unseen `speaker_eval`), and `dev_multidomain_16a.jsonl` (300 multi-domain):
- Report **Normalized Lowercase WER & CER** (exact `v1.0` apples-to-apples!), **True-Case Punctuated WER & CER**, **Punctuation F1 (`. , ? !`)**, **Case Accuracy**, **W4A8 − FP32 gap**, and **10,000-resample paired cluster bootstrap p-values / 95% CIs**!
- *(Keep `fleurs_test.jsonl` and `cv_test.jsonl` strictly untouched in Gate 4.1A — zero test-set peeking!)*

---

## 2. Gate 4.1B — Real Binary ONNX `{2, 4, 8}`-Bit Exact DP MCKP + `ISO-Muon` / `MAPO` / `MaxRL` Verification (`$0.00`)

### 2.1 Real Binary ONNX Runtime `1.32.0` `{2, 4, 8}`-Bit Exact DP MCKP (`src/bemtevi/v2/mckp_onnx.py`)
Directly closes Gate 3G audit `H4` & `M4`:
1. Implement **Exact DP MCKP** mixed-precision bit allocation strictly constrained to ORT `1.32.0`-native **`bit_choices = (2, 4, 8)`** (zero 3-bit allocations!).
2. Export the winning `41a` folded model (`Conv1d k=63` + folded `direct_ag` + `DynamicRotaryEmbedding` + unrolled 1-step LSTM) to **real binary `.onnx` files** using `onnx` + `onnxscript`:
   - Export **Uniform `W4A8`** (`MatMulNBitsQuantizer(bits=4, block_size=128, is_symmetric=True, accuracy_level=4)`).
   - Export **Mixed `{2, 4, 8}`-bit Exact DP MCKP** using ORT `1.32.0`'s per-node / per-layer `MatMulNBitsQuantizer` (`bits ∈ {2, 4, 8}`, `block_size=128`, `is_symmetric=True`, `accuracy_level=4`) at a strict sub-W4 byte budget (e.g., `~75%` of W4 size).
3. Verify **real `onnxruntime.InferenceSession` CPU execution** on BOTH exported bundles:
   - Assert every `MatMulNBits` node executes on CPU without error, check `max_abs_diff` vs PyTorch fake-quant, measure **actual `.onnx` disk MiB**, **CPU real-time factor (`× RT`)**, and `val.jsonl` greedy WER!

### 2.2 `ISO-Muon` + `MAPO` Branch 1 + `MaxRL` WER-RL Module & Smoke Test (`src/bemtevi/v2/wer_rl.py`)
Implement cleanly from first principles (zero GPL/AGPL):
1. **`ISOMuon`:** On 2D matrices, caches base singular values $\Sigma_0$ (`torch.linalg.svd`) at RL start, projects gradient updates onto the Stiefel tangent / orthogonalizes frame updates via Newton-Schulz, and reconstructs $W = U \Sigma_0 V^T$ keeping base spectrum fixed (`max |S - S_0| < 1e-4` unit test!).
2. **`maxrl_advantages(rewards, eps=1e-4)`:** Exact `adv = (r - mean) / (mean + eps)` with hard assertion **`(r >= 0).all()`** (`r = clamp(1.0 - wer, 0.0, 1.0)` — never negative WER!), zeroing advantages cleanly when `mean == 0` (`C = 0`).
3. **`mapo_branch1_weights(logits_live, logits_text_ref, tau_len=1.0, c_mask=2.0)`:** Computes per-token cross-modal differential entropy $\Delta h_t = H(\pi_{\text{text-ref}}) - H(\pi_{\text{live}})$ using audio-zeroed frozen ref vs live encoder, softmax-scaled and capped at `c_mask` (focusing RL gradients on acoustically informative tokens, zero inference overhead!).
4. Run a **50-step GTX 1650 smoke test** on the winning `41a` checkpoint verifying finite loss, finite grads, `max |S - S_0| < 1e-4` spectrum preservation, `< 3.2 GB` VRAM, and zero collapse!

---

## 3. Gate 4.1C — Runpod Cloud Data Cleaner & Multi-Epoch BF16 Trainer (`$0.00` Local Live Dry-Run)

### 3.1 `src/bemtevi/v2/cloud_prep.py` — Streaming Commercial-Safe PT-BR Cleaner & Opus WebDataset Packer
Must support `--sources` covering all verified commercial-safe corpora (`yodas_granary`, `ytc_granary`, `brspeech`, `cv22`, `fleurs_train`, `mls_relabel`, `cml_relabel`) and:
1. **Strict Zero-Leakage Dedup:** Pre-loads `val.jsonl`, `fleurs_test.jsonl`, `cv_test.jsonl` normalized texts & durations; drops any clip matching a held-out normalized text (exact or substring-collision guard) and logs exact drop counts.
2. **Fast Acoustic & Text Quality Filters:** `1.0 <= dur <= 20.0`, `3.0 <= chars/sec <= 28.0`, RMS energy & clipping guard (`peak > 0.01`, `clipped_frac < 0.02`), `normalize_ptbr_truecase` non-empty check, removes archaic/garbage symbols.
3. **Compact Opus/FLAC WebDataset `.tar` Sharding:** Streams 1 upstream parquet shard at a time, encodes surviving clips to **16 kHz mono 32 kbps Opus** (via `ffmpeg` CLI if available, with clean `soundfile` OGG-VORBIS/FLAC fallback if `ffmpeg` absent on Windows!) into `~250 MB` `.tar` shards (`clip_id.opus` + `clip_id.json`), deletes the raw upstream shard immediately so peak disk stays tiny!
4. **Cross-Family Dual-Teacher Consensus Hook (`--teacher2 parakeet|whisper|none`):** Clean pluggable GPU scorer supporting **`nvidia/parakeet-tdt-0.6b-v3`** (NeMo/ONNX) or `faster-whisper` (`large-v3-turbo`) that computes per-clip `cer_t2` against upstream Granary/Whisper-v3 text, drops `cer_t2 > 0.15`, and re-labels `MLS`/`CML` audio with modern true-case PT-BR!
5. **Incremental Private-HF Upload (`--hf-repo`):** Uploads each completed `.tar` shard + manifest to a private Hugging Face dataset repo (`HfApi.upload_file`) with resume-from-state JSON so interrupted runs never redo finished shards!

### 3.2 `src/bemtevi/v2/train_cloud.py` — Runpod BF16 Multi-Epoch Trainer + Universal Scaling Law Pilot + Auto-Shutdown Safeguard
1. Supports BOTH **streaming `.tar` WebDataset shards** (Opus/OGG/FLAC/WAV) AND local `.jsonl` manifests!
2. Supports **BF16 AMP (`--amp bf16` for RTX 4090/5090/H100)** AND pure FP32 (`--amp fp32` for GTX 1650), `torch.compile` toggle, `HybridMuon` + `CPU EMA`, and **Universal Scaling Law pilot mode** (`--pilot-steps` logging exact `(N, D, lr, wd, val_loss, val_wer)` for `η(T)=η_ref/√T`, `λ(T)=λ_ref/√T`).
3. Supports full 3-stage pipeline: Stage 1 (FP/BF16 + Epoch-1 self-loss outlier logging) → Fold `k=63` + `direct_ag` → Stage 2 (`{2,4,8}`-bit MCKP QAT) → Stage 3 (`ISO-Muon + MAPO + MaxRL`) → real ONNX export → incremental HF checkpoint push → clean completion/crash sentinel + optional `--runpod-stop-on-exit` safeguard (calling Runpod REST API via `RUNPOD_API_KEY` if set so a finished/crashed cloud job NEVER idles!).

### 3.3 Mandatory Local `$0.00` Live End-to-End Dry Run
Run `cloud_prep.py --dry-run-clips 50` streaming real clips from `espnet/yodas-granary` + `youtube-commons-granary` into `phase4/scratch/dryrun_shards/`, verify exact dedup & audio decode, then feed that real `.tar` shard into `train_cloud.py --max-steps 10` on GTX 1650 proving finite loss, zero NaNs, and exact checkpoint save/resume!

---

## 4. Deliverables, Independent Read-Only Audit & Git Hygiene
1. Run an **independent read-only CPU-only `antigravity` audit** (`orca orchestration worker-start --environment local --worktree current --agent antigravity --keep-open --json`) writing **`phase4/REVIEW_41.md`** (verify pre-reg SHA-256, `direct_ag` + `k=63` fold parity, `ISOMuon` spectrum invariance, `MaxRL` sign safety, real `onnxruntime.InferenceSession` `{2,4,8}`-bit MCKP execution & MiB, `cloud_prep.py` zero-leakage dedup, and 10k paired cluster bootstrap stats).
2. Independently verify every audit finding in Python / on GPU before finalizing!
3. Write:
   - `phase4/results_41.tsv` (complete Gate 4.1A/4.1B ledger)
   - `phase4/PHASE4_41_REPORT.md` (full results, architecture lock for `bemtevi v2`, real ONNX `{2,4,8}`-bit MCKP MiB/RTF/WER table, exact Runpod cloud cost/time estimate for `12k–15k h` within `$50`!)
   - `phase4/PHASE4_NOTES.md` (`≤ 60` lines crisp factual handoff for Step 4.2 Runpod execution!)
4. Clean up temporary large `.pt`/`.onnx`/`.tar` files in `phase4/scratch/` (keep only lightweight reports/JSONs & tiny `ptbr_truecase_1536.model`), commit ALL changes cleanly on branch **`v2-phase4`**, and push `origin v2-phase4`!
5. Send `worker_done` summarizing exact verified numbers, winning `bemtevi v2` architecture lock, real ONNX `{2,4,8}`-bit MCKP results, and readiness for Step 4.2 Runpod launch!
