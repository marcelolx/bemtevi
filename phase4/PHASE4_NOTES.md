# Phase 4 Step 4.1 -> Step 4.2 Handoff Notes

## 1. Locked `bemtevi v2` Architecture & Tokenizer
- **Model:** `FastConformerV2ASR` (`src/bemtevi/v2/model_v2.py`) with **`use_g6_attn_gate=True, use_direct_ag=False`** (`41a_g6` winner).
  - Pre-reg SHA-256: `8cdc0b0404643c72162c60fe1b60471b995ec7a0cc9ba99f3c68c74d0d83a547` (committed `c943338` before all GPU runs).
  - Gate 4.1A (40h, 5 arms x 2 seeds, 10k cluster bootstrap): `41a_g6` beats `41a_truecase1536` by **`-8.96 / -7.46 / -8.61 pp` FP32** and **`-8.19 / -6.71 / -6.18 pp` W4A8** (`p < 1e-4` all 3 splits, both seeds), nearly doubles Punct F1 (`9.71% -> 17.20%`), and beats v1.0 anchor on TC WER (`72.43%` vs `74.35%`) at `+0.06%` params.
  - `direct_ag` folds cleanly (`1.9e-6` diff, 0 extra MACs) but adds no gain over `g6` (`+0.81 pp` worse on `val_spk` FP32, `p=0.0468`) -> **dropped**.
- **Tokenizer:** `phase4/tokenizer/ptbr_truecase_1536.model` (1,536-tok Unigram, `<blk>=0`, 94-char clean PT-BR true-case + digits + `. , ? ! : ; - %`, `byte_fallback=False`, **0** held-out overlap, **0** `<unk>`, **0** `T < U` across 18,984 clips; `4.31 tok/s` vs `12.50 frames/s`).
- **Production Scale Target (Step 4.2):** `d_model=512, n_layers=16, ffn_hidden=1280, n_heads=8, pred_dim=512, joint_dim=512, use_g6=True` (~98M params -> ~52 MiB W4A8 / ~42 MiB `{2,4,8}`-bit MCKP).

## 2. Verified Gate 4.1B & 4.1C Modules (All Self-Contained, 0 `whistle_ptbr` Imports)
- **`mckp_onnx.py`:** Exact 256B-GCD DP MCKP strictly over ORT `1.32.0`-native `{2, 4, 8}` bits (0 3-bit nodes). Verified real CPU `InferenceSession` on `41a_g6_s42`:
  - Uniform W4A8: `9.51 MiB` (`enc=8.23`), `107.6x RT`, `val_clean = 66.66%` norm / `68.02%` tc.
  - Mixed `{2,4,8}` MCKP (`{2:54, 4:45, 8:7}`): `7.99 MiB` (`enc=6.71`, `-16%`), `97.7x RT`, `val_clean = 68.83%` zero-shot pre-QAT.
- **`wer_rl.py`:** `ISOMuon` (CPU FP64 SVD retraction, `max |S-S0| = 9.40e-9 < 1e-4`), `maxrl_advantages` (strict `r >= 0`), `mapo_branch1_weights`, + true RNN-T stability anchor. 50-step smoke test on `41a_g6_s42`: `794 MiB` VRAM, `val_clean` `65.45% -> 65.37%` norm / `66.95% -> 66.85%` tc.
- **`cloud_prep.py`:** All 7 commercial-safe corpora (`yodas_granary`, `ytc_granary`, `brspeech`, `cv22`, `fleurs_train`, `mls_relabel`, `cml_relabel`), forbidden NC blocklist (`coraa/nurc/cetuc/tedx/emilia`), `HeldoutDedupGuard` (793 exact/substring), atomic per-shard resume, native Opus `.tar` (`19.3 MiB/h` -> `~231 GB` for 12k h), pluggable `--teacher2 parakeet|whisper`.
- **`train_cloud.py`:** Streams `.tar` shards & `.jsonl`, BF16 AMP, `--compile` with `_unwrap_model`, `max_joint_elems` sub-batching, `--pilot-steps` scaling law, full `--stage 1|2|3|all`, HF checkpoint upload, and hardened Runpod REST API `--runpod-terminate-on-exit`.

## 3. Audit Closure (`phase4/REVIEW_41.md`)
- All 7 core gates passed independent read-only CPU audit; all 4 HIGH + 2 MEDIUM findings (`H1` 7-corpus iterators & per-shard resume, `H2` `--stage 3/all` & zero hardcoded `phase2/` paths, `H3` `--compile` `_orig_mod` unwrap, `H4` true RNN-T RL anchor eliminating `+3.45 pp` drift, `M1` exact 256B-GCD DP MCKP, `M2` Runpod POST body + `max_joint_elems`) are **fixed and verified**.

## 4. Exact Step 4.2 Runpod Execution Plan (`~$27–$32`, < `$50` Hard Cap)
1. **Prep Pod (1x RTX 4090, ~$5, 10–13h):** `python -m bemtevi.v2.cloud_prep --sources yodas_granary brspeech cv22 fleurs_train mls_relabel cml_relabel --teacher2 parakeet --hf-repo <private-hf-dataset>` -> terminate Pod immediately (`$0.00/hr`).
2. **Train Pod (1x RTX 5090 32GB, ~$22–$27, 32–38h):**
   - Pilot: `train_cloud.py --stage 1 --pilot-steps 2000 --amp bf16 --compile --use-g6` -> lock `lr/wd`.
   - Main: `train_cloud.py --stage all --amp bf16 --compile --use-g6 --d-model 512 --n-layers 16 --ffn-hidden 1280 --n-heads 8 --pred-dim 512 --joint-dim 512 --mckp-budget-ratio 0.75 --hf-ckpt-repo <private-hf-model> --runpod-terminate-on-exit`.
3. **Final Eval & Zero-Idle Audit:** Run 2,418-clip FLEURS + CV17 clean/spk benchmark ONLY on final exported `.onnx`, confirm `list-pods`/`list-network-volumes`/`list-endpoints` all empty (`$0.00/hr` ongoing cost).
