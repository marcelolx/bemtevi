# Phase 6 — Gate 6B Independent Read-Only CPU-Only Audit (`REVIEW_6B.md`)

- **Audit Command:** `$env:CUDA_VISIBLE_DEVICES="-1"; .\.venv\Scripts\python.exe -m bemtevi.v2.phase6_6b_audit`
- **Audit Mode:** `read_only_cpu_only` (`cuda_available: false`)
- **Audit Artifact:** [`phase6/results_6b/audit_6b_cpu.json`](results_6b/audit_6b_cpu.json)
- **Overall Result:** **`PASS` (5 / 5 Pillars + Compact Size Check Passed)**

---

## Audit Pillar Verification

| Pillar | Scope Checked | Result | Key Verified Metrics |
|---|---|---|---|
| **Check 1 — Pre-Reg & Chronology** | SHA-256 of `phase6/gate6b_prereg.json` vs `phase6/gate6b_prereg.sha256` & git commit history | **PASS** | SHA-256 `813f428946d7fe31a92aa077b4087599e20b649a2a9185102baa37becd2f9ef4`; committed at `a56a85c` (`2027-01-01 00:41:21 -0300`), strictly preceding all `16` Gate 6B result files (earliest `2027-01-01T00:44:03`). |
| **Check 2 — Strict RFC-8259 JSON** | Every `.json` and `.json.gz` under `phase6/gate6b_prereg.json` and `phase6/results_6b/` parsed with `parse_constant` rejecting `NaN`/`Infinity` | **PASS** | `17 / 17` JSON/JSON.GZ files valid (`0` NaN/Infinity constants). |
| **Check 3 — Live CPU Math Audit** | Independent CPU execution of `6b_zipformer_unet`, `6b_sc_ctc`, and `6b_delib_audio` / `6b_delib_textonly` invariant tests | **PASS** | **Zipformer U-Net:** exact `0.0` valid-frame pad leak (both garbage audio `999.0` and garbage feats `999.0`) & `0.0` padded abs across odd/even `T ∈ {13, 14, 79, 80, 151}`; dual-scale fold `[125,125,63,63,63,63,125,125]` interior diff `1.67e-6`.<br>**SC-CTC:** `248/248` bit-identical shared tensors, step-0 diff **`0.0`** vs `6a_normuon_pe`, `0.0` pad leak, non-zero grads (`sc2=0.0642`, `sc5=0.0431`, `ctc=91.67`), detached backward parity `9.5e-7`.<br>**Delib-K8:** `2.56M` (`1.818 MiB` W4A8), `0.0` audio pad leak, `0.0` causal leak, shared-KV beam parity `9.5e-7`. |
| **Check 4 — Track 6B.1 Recomputation** | Zero blind test access, VRAM `< 3,200 MiB`, independent recomputation of ALL 10,000-resample paired cluster bootstraps (`seed=2026`, 447 clusters) from gzipped utterances | **PASS** | **`72 / 72`** bootstraps matched with **`0.0`** max abs diff; max peak VRAM **`3,166.0 MiB`** (`< 3,200 MiB`). |
| **Check 5 — Track 6B.2 Recomputation** | Independent zero train/eval/blind overlap check, `track6b2_val_lock.json` chronology before blind eval, VRAM `< 3,200 MiB`, independent recomputation of ALL 10k bootstraps (4-split macro + pooled `2,418` + per-split) + FLEURS Keep-Parens WER | **PASS** | `0` audio & `0` text overlap (`train_16a_40h` vs `val`, `fleurs_test`, `cv_test`); `val_lock` strictly precedes blind summary; peak VRAM **`1,340.0 MiB`**; **`72 / 72`** bootstraps & Keep-Parens WER matched with **`0.0`** max abs diff across all `2,418` blind clips. |
| **Compactness & Hygiene** | Total size of `phase6/results_6b/` + temporary `.pt` checkpoint cleanup | **PASS** | `phase6/results_6b/` = **`3.499 MiB`** (`3.505 MiB` incl. `audit_6b_cpu.json`, `< 5.0 MB` limit); all temporary `.pt` checkpoints and caches under `phase6/runs/gate6b/` deleted post-audit. |

---

## Audited Verdicts Sign-Off

1. **`H6B.1b` (`6b_sc_ctc` — Self-Conditioned Intermediate CTC at layers `2, 5` + `HybridNorMuonPE`): `PROMOTE`**
   - 2-seed pooled 3-split FP32 Norm WER vs `6a_normuon_pe`: **`-3.070 pp`** (`55.586% → 52.515%`, CI `[-3.740, -2.403]`, **`p < 2e-4`**)
   - 2-seed pooled 3-split Folded W4A8 Norm WER vs `6a_normuon_pe`: **`-3.056 pp`** (`58.593% → 55.537%`, CI `[-3.763, -2.337]`, **`p < 2e-4`**)
   - CPU B=1 Latency (4T): **`148.5 ms/clip`** (`81.3× RT`, `+2.57%` overhead, well inside `<= +10%`); `9.154 MiB` W4A8 (`15.00M` params).
   - **Promoted to default `bemtevi v3` encoder architecture** (combined cumulative 40h gain with `4× 40ms + TDT + HybridNorMuonPE + SC-CTC`: **`-17.63 pp` FP32 / `-16.86 pp` W4A8** vs `bemtevi v2` `5d_anchor_v2`!).
2. **`H6B.1a` (`6b_zipformer_unet` — Multi-Scale `40ms→80ms→40ms` U-Net): `DROP`**
   - Faster on CPU (`144.8 → 125.4 ms/clip`, `-13.38%`, `96.2× RT`) and `5.5%` faster training (`117.5 min` vs `124.4 min`), but degraded pooled 3-split WER by **`+3.868 pp` FP32 / `+4.042 pp` W4A8** (`p < 2e-4`) vs full-resolution `40ms` `6a_normuon_pe`.
3. **`H6B.2` (`Delib-K8` — `2.56M` / `1.82 MiB` W4A8 Audio-Conditioned Cross-Attention Deliberation Rescorer on frozen `stage3_rl.pt`): `DROP`**
   - Cleared edge footprint & latency bars (`1.818 MiB` W4A8 `<= 3.0 MiB`, `14.82 ms/clip` CPU B=1 `<= 25 ms/clip`), learned strong audio cross-attention (`CE 0.92` vs `TextOnly 3.61`), and significantly outperformed matched `Delib-TextOnly` (`-0.228 pp` FP32 macro `p=0.0310`; `-0.094 pp` W4A8 pooled `p=0.0186`, CER `-0.064 pp` `p<2e-4`), confirming audio conditioning helps relative to text-only at matched `40h` training scale.
   - However, on 2,418 blind clips `4gram + Delib-Audio (W4A8)` was statistically tied with `4gram_only` (`+0.076 pp` 4-split macro `p=0.5278`; `+0.009 pp` pooled `p=0.8592`), missing the pre-registered `-0.35 pp` (`p<0.01`) vs `4gram_only` and `-0.20 pp` (`p<0.05`) vs `Delib-TextOnly` bars.
