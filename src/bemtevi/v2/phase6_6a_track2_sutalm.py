"""Phase 6 — Gate 6A Track 6A.2: `SUTA-LM` (`arXiv:2506.11121`) Stack Test on Production `bemtevi v2.0.1`.

Research Question (`H6A.2`):
  Gate `5C.2` proved 3-step episodic `tta_ctc_ent_div` (`52,352` encoder RMSNorm + G6 bias params on
  `stage3_rl.pt`, `lr=5e-4`, `lambda_div=0.3`, `lambda_blank=2.0`, `l2_anchor=0.01`) cuts blind noisy
  greedy WER by `-0.361 pp` (`10.992% -> 10.630%`, `p < 2e-4`, `0.0%` collapse).
  Does episodic TTA stack additively with external LM rescoring (`5.13 MiB` PT-BR true-case 4-gram LM +
  exact `Zero-Encoder ILM`, since the Mac-trained `5p_ptbr_15m_100mtok` neural ONNX bundle is absent on
  Windows) on pooled blind noisy speech (`fleurs_test_spk` 909 + `cv_test_spk` 300 = `1,209` clips),
  or does LM rescoring already fix the same errors that episodic TTA fixes?

Strict Anti-Leakage Protocol:
  1. Verifies SHA-256 of `phase6/gate6a_prereg.json` BEFORE any GPU run or blind evaluation.
  2. Extracts `K=8` RNN-T beam hypotheses (before TTA and after 3-step episodic `tta_ctc_ent_div`, plus
     exact greedy transcripts) strictly on `val_spk` (`385` clips).
  3. Tunes `(alpha_lm, beta_ilm)` strictly on `val_spk` (`385` clips) under the pre-registered grid &
     selection rule, locking ONE single `(alpha_lm*, beta_ilm*)` BEFORE opening blind test manifests.
  4. Runs ONE locked blind evaluation on `cv_test_spk` (`300`) + `fleurs_test_spk` (`909`) = `1,209`
     clips with 10,000-resample paired cluster bootstraps (`seed=2026`), comparing:
       - Primary (`H6A.2`): `TTA + LM` vs `No-TTA + LM` (must beat by `<= -0.25 pp`, `p < 0.05`, `0%` collapse)
       - Diagnostics: `TTA Greedy` vs `No-TTA Greedy` (reproducing 5C.2), `No-TTA + LM` vs `No-TTA Greedy`,
         `TTA + LM` vs `No-TTA Greedy` (full stack gain), and `K=8` Oracle WER before vs after TTA!
  5. Saves compact gzipped per-utterance JSONs under `phase6/results_6a/utts/` and `track6a2_sutalm_summary.json`.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from bemtevi.lm import SubwordNgramLM, _log_softmax_1d, _logaddexp
from bemtevi.runtime import SAMPLE_RATE, split_audio_at_pauses
from bemtevi.v2.error_autopsy import align_words
from bemtevi.v2.eval_blind_v2 import load_split_waveforms
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, paired_cluster_bootstrap_v2
from bemtevi.v2.phase5_5c_tta import ProductionTTARunner, encode_with_checkpoint, verify_prereg_sha256
from bemtevi.v2.text_norm import normalize_ptbr_eval
from bemtevi.v2.tokenizer import repo_root


def write_json_gz(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
    with gzip.open(path, "wb", compresslevel=6) as f:
        f.write(raw)


class TorchCPUBeamDecoder:
    """Fast CPU PyTorch K=8 RNN-T beam decoder with exact `(ac, lm4g, ilm)` score separation.

    Uses frozen CPU copies of `stage3_rl.pt`'s `pred_net` and `joint_net` (which are NEVER modified
    during encoder-only TTA), avoiding CUDA per-frame kernel launch overhead while preserving bit-exact
    FP32 math with `stage3_rl.pt`.
    """

    def __init__(
        self,
        pred_net: torch.nn.Module,
        joint_net: torch.nn.Module,
        sp: spm.SentencePieceProcessor,
        lm: SubwordNgramLM,
    ) -> None:
        self.pred_net = copy.deepcopy(pred_net).to("cpu").eval()
        self.joint_net = copy.deepcopy(joint_net).to("cpu").eval()
        self.sp = sp
        self.lm = lm
        self.eos_id = lm.eos_id

        with torch.no_grad():
            tok0 = torch.zeros((1, 1), dtype=torch.long)
            pred_h0, (h0, c0) = self.pred_net(tok0, None)
            pred_p0 = self.joint_net.pred_proj(pred_h0[:, 0, :])  # (1, J)
            self._sos_state = (pred_p0, h0, c0)

    @torch.no_grad()
    def decode_greedy(self, enc_proj_cpu: torch.Tensor, max_sym_per_frame: int = 5) -> str:
        """Exact greedy RNN-T decode on CPU from pre-projected `enc_proj_cpu` of shape `(T_b, J)`."""
        T_b = enc_proj_cpu.size(0)
        pred_p, h, c = self._sos_state
        tok = torch.zeros((1, 1), dtype=torch.long)
        hyps: list[int] = []
        for t in range(T_b):
            e_t = enc_proj_cpu[t : t + 1, :]
            emitted = 0
            while emitted < max_sym_per_frame:
                logits = self.joint_net.out_proj(F.silu(e_t + pred_p))
                k = int(logits.argmax(dim=-1).item())
                if k == 0:
                    break
                hyps.append(k)
                emitted += 1
                tok[0, 0] = k
                pred_h, (h, c) = self.pred_net(tok, (h, c))
                pred_p = self.joint_net.pred_proj(pred_h[:, 0, :])
        return self.sp.decode(hyps).strip()

    @torch.no_grad()
    def decode_beam_nbest(
        self,
        enc_proj_cpu: torch.Tensor,
        beam_size: int = 8,
        proposal_lm_weight: float = 0.15,
        proposal_ilm_weight: float = 0.10,
        max_sym_per_frame: int = 3,
        fast_blank_thresh: float = 0.98,
        prune_margin: float = 10.0,
    ) -> list[dict]:
        """Frame-synchronous RNN-T Modified Beam Search returning top-K hypotheses with exact `(ac, lm4g, ilm)`."""
        T_b = enc_proj_cpu.size(0)
        blank_log_thresh = math.log(fast_blank_thresh) if fast_blank_thresh > 0.0 else 1.0
        expand_k = max(beam_size, 6)

        state_cache: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {(): self._sos_state}
        ilm_cache: dict[tuple[int, ...], np.ndarray] = {}

        def _get_state(ys: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            st = state_cache.get(ys)
            if st is not None:
                return st
            _, ph, pc = _get_state(ys[:-1])
            tok = torch.tensor([[ys[-1]]], dtype=torch.long)
            pred_h, (nh, nc) = self.pred_net(tok, (ph, pc))
            pred_p = self.joint_net.pred_proj(pred_h[:, 0, :])
            st = (pred_p, nh, nc)
            state_cache[ys] = st
            return st

        def _get_ilm_lp(ys: tuple[int, ...], pred_p: torch.Tensor) -> np.ndarray:
            lp = ilm_cache.get(ys)
            if lp is not None:
                return lp
            # Zero-Encoder ILM: enc_frame = 0 -> out_proj(silu(pred_p))
            logits = self.joint_net.out_proj(F.silu(pred_p))[0].numpy()
            nb_lp = _log_softmax_1d(logits[1:])
            ilm_cache[ys] = nb_lp
            return nb_lp

        def _tot(v: tuple[float, float, float]) -> float:
            return v[0] + proposal_lm_weight * v[1] - proposal_ilm_weight * v[2]

        B: dict[tuple[int, ...], tuple[float, float, float]] = {(): (0.0, 0.0, 0.0)}

        for t in range(T_b):
            e_t = enc_proj_cpu[t : t + 1, :]  # (1, J)
            A: dict[tuple[int, ...], tuple[float, float, float]] = {}
            frontier = B

            for sym_step in range(max_sym_per_frame + 1):
                if not frontier:
                    break
                next_frontier: dict[tuple[int, ...], tuple[float, float, float]] = {}
                items = sorted(frontier.items(), key=lambda kv: _tot(kv[1]), reverse=True)[:beam_size]

                # Batch joint evaluation over active frontier states for speed!
                pred_ps = [_get_state(ys)[0] for ys, _ in items]
                pred_batch = torch.cat(pred_ps, dim=0)  # (N, J)
                logits_batch = self.joint_net.out_proj(F.silu(e_t + pred_batch))  # (N, V)
                logp_batch = F.log_softmax(logits_batch, dim=-1).numpy()

                for row_i, (ys, (ac_s, lm_s, ilm_s)) in enumerate(items):
                    logp = logp_batch[row_i]
                    blk_ac = ac_s + float(logp[0])
                    if ys in A:
                        o_ac, o_lm, o_ilm = A[ys]
                        A[ys] = (_logaddexp(o_ac, blk_ac), o_lm, o_ilm)
                    else:
                        A[ys] = (blk_ac, lm_s, ilm_s)

                    if sym_step == max_sym_per_frame or float(logp[0]) >= blank_log_thresh:
                        continue

                    nb_logp = logp[1:]
                    top_idx = np.argpartition(nb_logp, -expand_k)[-expand_k:]
                    ilm_lp = _get_ilm_lp(ys, pred_ps[row_i])

                    for idx0 in top_idx:
                        k = int(idx0) + 1
                        new_ys = ys + (k,)
                        new_ac = ac_s + float(logp[k])
                        new_lm = lm_s + self.lm.score_next(ys, k)
                        new_ilm = ilm_s + float(ilm_lp[idx0])

                        if new_ys in next_frontier:
                            o_ac, o_lm, o_ilm = next_frontier[new_ys]
                            next_frontier[new_ys] = (_logaddexp(o_ac, new_ac), o_lm, o_ilm)
                        else:
                            next_frontier[new_ys] = (new_ac, new_lm, new_ilm)

                if next_frontier:
                    best_a = max(_tot(v) for v in A.values()) if A else -math.inf
                    cand = sorted(next_frontier.items(), key=lambda kv: _tot(kv[1]), reverse=True)[:beam_size]
                    frontier = {ys: sc for ys, sc in cand if _tot(sc) >= best_a - prune_margin}
                else:
                    frontier = {}

            B = dict(sorted(A.items(), key=lambda kv: _tot(kv[1]), reverse=True)[:beam_size])

        scored = []
        for ys, (ac_s, lm_s, ilm_s) in B.items():
            eos_lm = self.lm.score_next(ys, self.eos_id)
            tot_lm = lm_s + eos_lm
            tot = ac_s + proposal_lm_weight * tot_lm - proposal_ilm_weight * ilm_s
            txt = self.sp.decode(list(ys)).strip()
            scored.append(
                {
                    "text": txt,
                    "ac": round(ac_s, 4),
                    "lm4g": round(tot_lm, 4),
                    "ilm": round(ilm_s, 4),
                    "proposal_total": round(tot, 4),
                    "n_toks": len(ys),
                }
            )
        scored.sort(key=lambda x: x["proposal_total"], reverse=True)
        dedup = []
        seen: set[str] = set()
        for item in scored:
            if item["text"] not in seen:
                seen.add(item["text"])
                dedup.append(item)
        return dedup[:beam_size]


def _combine_chunk_beams(chunk_nbests: list[list[dict]], beam_size: int) -> list[dict]:
    if len(chunk_nbests) == 1:
        return chunk_nbests[0]
    combined = [{"text": "", "ac": 0.0, "lm4g": 0.0, "ilm": 0.0, "proposal_total": 0.0, "n_toks": 0}]
    for c_hyps in chunk_nbests:
        nxt = []
        for a in combined:
            for b in c_hyps[: min(beam_size, 4)]:
                txt = (a["text"] + " " + b["text"]).strip() if a["text"] else b["text"]
                nxt.append(
                    {
                        "text": txt,
                        "ac": round(a["ac"] + b["ac"], 4),
                        "lm4g": round(a["lm4g"] + b["lm4g"], 4),
                        "ilm": round(a["ilm"] + b["ilm"], 4),
                        "proposal_total": round(a["proposal_total"] + b["proposal_total"], 4),
                        "n_toks": a["n_toks"] + b["n_toks"],
                    }
                )
        nxt.sort(key=lambda x: x["proposal_total"], reverse=True)
        dedup = []
        seen: set[str] = set()
        for item in nxt:
            if item["text"] not in seen:
                seen.add(item["text"])
                dedup.append(item)
        combined = dedup[:beam_size]
    return combined


def extract_pre_and_post_tta_beams(
    runner: ProductionTTARunner,
    beam_dec: TorchCPUBeamDecoder,
    wavs: list[np.ndarray],
    tta_steps: int,
    tta_lr: float,
    beam_size: int,
    proposal_lm_weight: float,
    proposal_ilm_weight: float,
    split_name: str,
) -> dict:
    """Single-pass GPU+CPU extraction yielding BOTH pre-TTA and post-TTA greedy + K=8 beam lists."""
    runner.reset_params()
    if runner.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(runner.device)
        torch.cuda.synchronize(runner.device)

    pre_greedy: list[str] = []
    post_greedy: list[str] = []
    pre_nbests: list[list[dict]] = []
    post_nbests: list[list[dict]] = []

    t_start = time.perf_counter()
    gpu_tta_sec = 0.0
    cpu_beam_sec = 0.0

    for idx, wav in enumerate(wavs):
        runner.reset_params()
        chunks = split_audio_at_pauses(wav, SAMPLE_RATE, min_chunk_sec=8.0, max_chunk_sec=20.0)
        pre_g_parts: list[str] = []
        post_g_parts: list[str] = []
        pre_chunk_nb: list[list[dict]] = []
        post_chunk_nb: list[list[dict]] = []

        for _, _, seg in chunks:
            if len(seg) < 400:
                seg = np.pad(seg, (0, 400 - len(seg)))
            wav_t = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0).to(runner.device)
            wav_len_t = torch.tensor([len(seg)], dtype=torch.long, device=runner.device)

            # 1. Pre-TTA encoder projection
            with torch.no_grad():
                feats, mel_lens = runner.model.frontend(wav_t, wav_len_t, apply_specaug=False)
                enc_pre, el_pre, _ = encode_with_checkpoint(runner.model, feats, mel_lens, use_ckpt=False)
                T_b = int(el_pre[0].item())
                ep_pre = runner.model.joint_net.enc_proj(enc_pre[0, :T_b]).detach().cpu()

            # 2. 3-step episodic TTA (exact audited 5C.2 tta_ctc_ent_div) + Post-TTA encoder projection
            t_g0 = time.perf_counter()
            runner._adapt_chunk_ctc_ent_div(feats, mel_lens, steps=tta_steps, lr=tta_lr, opt=None)
            with torch.no_grad():
                enc_post, el_post, _ = encode_with_checkpoint(runner.model, feats, mel_lens, use_ckpt=False)
                ep_post = runner.model.joint_net.enc_proj(enc_post[0, :T_b]).detach().cpu()
            if runner.device.type == "cuda":
                torch.cuda.synchronize(runner.device)
            gpu_tta_sec += time.perf_counter() - t_g0

            # 3. CPU Greedy + K=8 Beam Search on frozen pred_net + joint_net
            t_b0 = time.perf_counter()
            g_pre = beam_dec.decode_greedy(ep_pre, max_sym_per_frame=5)
            g_post = beam_dec.decode_greedy(ep_post, max_sym_per_frame=5)
            nb_pre = beam_dec.decode_beam_nbest(
                ep_pre,
                beam_size=beam_size,
                proposal_lm_weight=proposal_lm_weight,
                proposal_ilm_weight=proposal_ilm_weight,
            )
            nb_post = beam_dec.decode_beam_nbest(
                ep_post,
                beam_size=beam_size,
                proposal_lm_weight=proposal_lm_weight,
                proposal_ilm_weight=proposal_ilm_weight,
            )
            cpu_beam_sec += time.perf_counter() - t_b0

            if g_pre:
                pre_g_parts.append(g_pre)
            if g_post:
                post_g_parts.append(g_post)
            pre_chunk_nb.append(nb_pre)
            post_chunk_nb.append(nb_post)

        pre_greedy.append(" ".join(pre_g_parts).strip())
        post_greedy.append(" ".join(post_g_parts).strip())
        pre_nbests.append(_combine_chunk_beams(pre_chunk_nb, beam_size=beam_size))
        post_nbests.append(_combine_chunk_beams(post_chunk_nb, beam_size=beam_size))

        if (idx + 1) % 100 == 0 or (idx + 1) == len(wavs):
            el = time.perf_counter() - t_start
            vram = torch.cuda.max_memory_reserved(runner.device) / (1024**2) if runner.device.type == "cuda" else 0.0
            print(
                f"  [6A.2 {split_name}] {idx+1:4d}/{len(wavs)} clips | wall={el:.1f}s "
                f"(tta={gpu_tta_sec:.1f}s, beam={cpu_beam_sec:.1f}s) | peakVRAM={vram:.0f}MiB",
                flush=True,
            )

    runner.reset_params()
    total_wall = time.perf_counter() - t_start
    peak_vram = round(torch.cuda.max_memory_reserved(runner.device) / (1024**2), 1) if runner.device.type == "cuda" else 0.0
    return {
        "split": split_name,
        "n_clips": len(wavs),
        "wall_sec": round(total_wall, 2),
        "gpu_tta_sec": round(gpu_tta_sec, 2),
        "cpu_beam_sec": round(cpu_beam_sec, 2),
        "tta_ms_per_clip": round(1000.0 * gpu_tta_sec / max(1, len(wavs)), 2),
        "beam_ms_per_clip_2x": round(1000.0 * cpu_beam_sec / max(1, len(wavs)), 2),
        "peak_vram_reserved_mib": peak_vram,
        "pre_greedy": pre_greedy,
        "post_greedy": post_greedy,
        "pre_nbests": pre_nbests,
        "post_nbests": post_nbests,
    }


def rescore_nbests(nbests: list[list[dict]], alpha_lm: float, beta_ilm: float) -> list[str]:
    hyps: list[str] = []
    for nb in nbests:
        if not nb:
            hyps.append("")
            continue
        best = max(nb, key=lambda h: float(h["ac"]) + alpha_lm * float(h["lm4g"]) - beta_ilm * float(h["ilm"]))
        hyps.append(str(best["text"]))
    return hyps


def compute_oracle_wer(refs: list[str], nbests: list[list[dict]]) -> float:
    tot_e = 0
    tot_w = 0
    for ref, nb in zip(refs, nbests):
        rw = normalize_ptbr_eval(ref).split()
        tot_w += len(rw)
        cands = [x["text"] for x in nb] if nb else [""]
        best_e = min(
            sum(1 for op, _, _ in align_words(rw, normalize_ptbr_eval(c).split()) if op != "eq") for c in cands
        )
        tot_e += best_e
    return round(100.0 * tot_e / max(1, tot_w), 2)


def compute_collapse_stats(base_hyps: list[str], treat_hyps: list[str]) -> dict:
    n_empty = sum(1 for h in treat_hyps if len(h.strip()) == 0)
    n_base_nonempty = sum(1 for b in base_hyps if len(b.strip()) > 0)
    n_collapsed = sum(1 for b, h in zip(base_hyps, treat_hyps) if len(b.strip()) > 0 and len(h.strip()) == 0)
    return {
        "empty_hyps": n_empty,
        "blank_collapse_clips": n_collapsed,
        "blank_collapse_rate_pct": round(100.0 * n_collapsed / max(1, n_base_nonempty), 3),
    }


def main() -> None:
    root = repo_root()
    ap = argparse.ArgumentParser(description="Gate 6A Track 6A.2: SUTA-LM Stack Test on Production bemtevi v2.0.1")
    ap.add_argument("--skip-blind", action="store_true")
    args = ap.parse_args()

    prereg, prereg_sha = verify_prereg_sha256(
        root / "phase6" / "gate6a_prereg.json",
        root / "phase6" / "gate6a_prereg.sha256",
    )
    print(f"[6A.2 PREREG LOCKED] SHA-256 = {prereg_sha}", flush=True)
    p2 = prereg["track_6a2"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(prereg["hardware"]["cuda_memory_fraction"]), device=0)
        print(f"[CUDA] {torch.cuda.get_device_name(0)} | mem_frac={prereg['hardware']['cuda_memory_fraction']}", flush=True)

    torch.set_num_threads(int(p2["cpu_beam_threads"]))

    out_dir = root / "phase6" / "results_6a"
    utts_out = out_dir / "utts"
    cache_dir = root / "phase6" / "runs" / "gate6a" / "track6a2_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    utts_out.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    data_dir = root / "data"
    tok_path = root / p2["production_assets"]["tokenizer"]
    lm_path = root / p2["production_assets"]["lm_4gram"]
    ckpt_path = root / p2["production_assets"]["fp32_stage3_rl_ckpt"]

    lm = SubwordNgramLM.load(lm_path)
    runner = ProductionTTARunner(
        ckpt_path=ckpt_path,
        tok_path=tok_path,
        device=device,
        tta_cfg=p2["tta_config"],
    )
    beam_dec = TorchCPUBeamDecoder(runner.model.pred_net, runner.model.joint_net, runner.sp, lm)
    print(
        f"[6A.2 READY] stage3_rl.pt + {lm_path.name} ({lm_path.stat().st_size / (1024**2):.3f} MiB) | "
        f"adapt_params={runner.n_adapt_params:,} | steps={p2['tta_config']['steps']} lr={p2['tta_config']['lr']}",
        flush=True,
    )

    tta_steps = int(p2["tta_config"]["steps"])
    tta_lr = float(p2["tta_config"]["lr"])
    beam_size = int(p2["beam_config"]["beam_size"])
    prop_lm = float(p2["beam_config"]["proposal_lm_weight"])
    prop_ilm = float(p2["beam_config"]["proposal_ilm_weight"])

    # 1. STRICT VALIDATION TUNING ON `val_spk` ONLY (385 clips)
    print("\n=== 6A.2 STEP 1: EXTRACT PRE/POST-TTA K=8 BEAMS ON val_spk (385 clips, ZERO BLIND ACCESS) ===", flush=True)
    val_spk_wavs, val_spk_refs, _ = load_split_waveforms(
        root / p2["val_tuning"]["jsonl"], data_dir, speaker_seed=int(p2["val_tuning"]["speaker_eval_seed"])
    )
    val_cache = cache_dir / "val_spk_beams.json.gz"
    if val_cache.exists():
        val_ext = json.loads(gzip.decompress(val_cache.read_bytes()).decode("utf-8"))
        print(f"  [CACHE HIT] {val_cache}", flush=True)
    else:
        val_ext = extract_pre_and_post_tta_beams(
            runner, beam_dec, val_spk_wavs, tta_steps, tta_lr, beam_size, prop_lm, prop_ilm, split_name="val_spk"
        )
        write_json_gz(val_cache, val_ext)

    val_grid = p2["val_tuning"]["grid"]
    grid_rows = []
    for alpha in [float(x) for x in val_grid["alpha_lm"]]:
        for beta in [float(x) for x in val_grid["beta_ilm"]]:
            if beta > alpha + 1e-9:
                continue
            h_pre = rescore_nbests(val_ext["pre_nbests"], alpha, beta)
            h_post = rescore_nbests(val_ext["post_nbests"], alpha, beta)
            s_pre, _ = compute_v2_utterance_stats(val_spk_refs, h_pre)
            s_post, _ = compute_v2_utterance_stats(val_spk_refs, h_post)
            grid_rows.append(
                {
                    "alpha_lm": alpha,
                    "beta_ilm": beta,
                    "pre_tta_val_spk_wer": s_pre["norm_wer_pct"],
                    "post_tta_val_spk_wer": s_post["norm_wer_pct"],
                    "delta_tta_pp": round(s_post["norm_wer_pct"] - s_pre["norm_wer_pct"], 2),
                }
            )

    # Pre-registered selection rule: pick (alpha_lm*, beta_ilm*) minimizing No-TTA val_spk norm WER
    # (tie-break: closest to production (0.15, 0.10), then smallest alpha_lm).
    locked_row = min(
        grid_rows,
        key=lambda r: (
            r["pre_tta_val_spk_wer"],
            abs(r["alpha_lm"] - 0.15) + abs(r["beta_ilm"] - 0.10),
            r["alpha_lm"],
        ),
    )
    alpha_star = float(locked_row["alpha_lm"])
    beta_star = float(locked_row["beta_ilm"])

    # Also record diagnostic of optimal (alpha, beta) if tuned on post-TTA val_spk
    diag_post_best = min(
        grid_rows,
        key=lambda r: (
            r["post_tta_val_spk_wer"],
            abs(r["alpha_lm"] - 0.15) + abs(r["beta_ilm"] - 0.10),
            r["alpha_lm"],
        ),
    )

    val_pre_g_sum, val_pre_g_utts = compute_v2_utterance_stats(val_spk_refs, val_ext["pre_greedy"])
    val_post_g_sum, val_post_g_utts = compute_v2_utterance_stats(val_spk_refs, val_ext["post_greedy"])
    val_pre_lm_hyps = rescore_nbests(val_ext["pre_nbests"], alpha_star, beta_star)
    val_post_lm_hyps = rescore_nbests(val_ext["post_nbests"], alpha_star, beta_star)
    val_pre_lm_sum, val_pre_lm_utts = compute_v2_utterance_stats(val_spk_refs, val_pre_lm_hyps)
    val_post_lm_sum, val_post_lm_utts = compute_v2_utterance_stats(val_spk_refs, val_post_lm_hyps)

    val_summary = {
        "n_clips": len(val_spk_refs),
        "locked_params": {
            "alpha_lm": alpha_star,
            "beta_ilm": beta_star,
            "selection_rule": p2["val_tuning"]["selection_rule"],
        },
        "diagnostic_post_tta_best_val_params": diag_post_best,
        "pre_tta_greedy": val_pre_g_sum,
        "post_tta_greedy": val_post_g_sum,
        "pre_tta_lm": val_pre_lm_sum,
        "post_tta_lm": val_post_lm_sum,
        "pre_tta_k8_oracle_wer": compute_oracle_wer(val_spk_refs, val_ext["pre_nbests"]),
        "post_tta_k8_oracle_wer": compute_oracle_wer(val_spk_refs, val_ext["post_nbests"]),
        "collapse_post_tta_lm": compute_collapse_stats(val_pre_lm_hyps, val_post_lm_hyps),
        "bootstrap_val_spk_tta_lm_vs_notta_lm": paired_cluster_bootstrap_v2(
            val_pre_lm_utts, val_post_lm_utts, metric="wer", n_boot=10000, seed=2026
        ),
        "timing": {
            "wall_sec": val_ext["wall_sec"],
            "tta_ms_per_clip": val_ext["tta_ms_per_clip"],
            "peak_vram_reserved_mib": val_ext["peak_vram_reserved_mib"],
        },
        "grid_results": grid_rows,
    }
    val_lock_path = out_dir / "track6a2_val_lock.json"
    val_lock_path.write_text(json.dumps(val_summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(
        f"\n[6A.2 VAL LOCKED] alpha_lm*={alpha_star:.2f}, beta_ilm*={beta_star:.2f} | "
        f"val_spk Greedy: {val_pre_g_sum['norm_wer_pct']:.2f}% -> {val_post_g_sum['norm_wer_pct']:.2f}% | "
        f"val_spk +LM: {val_pre_lm_sum['norm_wer_pct']:.2f}% -> {val_post_lm_sum['norm_wer_pct']:.2f}% "
        f"(d={val_post_lm_sum['norm_wer_pct'] - val_pre_lm_sum['norm_wer_pct']:+.2f}pp) | "
        f"Oracle K=8: {val_summary['pre_tta_k8_oracle_wer']:.2f}% -> {val_summary['post_tta_k8_oracle_wer']:.2f}%",
        flush=True,
    )

    if args.skip_blind:
        return

    # 2. SINGLE LOCKED BLIND EVALUATION ON `cv_test_spk` (300) + `fleurs_test_spk` (909) = 1,209 CLIPS
    print(
        f"\n=== 6A.2 STEP 2: SINGLE LOCKED BLIND EVALUATION (alpha_lm={alpha_star:.2f}, beta_ilm={beta_star:.2f}) ===",
        flush=True,
    )
    blind_splits_out: dict = {}
    pooled_utts: dict[str, list[dict]] = {
        "notta_greedy": [],
        "tta_greedy": [],
        "notta_lm": [],
        "tta_lm": [],
    }
    pooled_hyps: dict[str, list[str]] = {"notta_lm": [], "tta_lm": [], "notta_greedy": [], "tta_greedy": []}
    pooled_refs: list[str] = []
    pooled_pre_nb: list[list[dict]] = []
    pooled_post_nb: list[list[dict]] = []

    for sp_cfg in p2["blind_splits"]:
        sp_name = sp_cfg["name"]
        wavs, refs, tot_sec = load_split_waveforms(
            root / sp_cfg["jsonl"], data_dir, speaker_seed=int(sp_cfg["speaker_eval_seed"])
        )
        sp_cache = cache_dir / f"{sp_name}_beams.json.gz"
        if sp_cache.exists():
            ext = json.loads(gzip.decompress(sp_cache.read_bytes()).decode("utf-8"))
            print(f"  [CACHE HIT] {sp_cache}", flush=True)
        else:
            ext = extract_pre_and_post_tta_beams(
                runner, beam_dec, wavs, tta_steps, tta_lr, beam_size, prop_lm, prop_ilm, split_name=sp_name
            )
            write_json_gz(sp_cache, ext)

        h_ng = ext["pre_greedy"]
        h_tg = ext["post_greedy"]
        h_nl = rescore_nbests(ext["pre_nbests"], alpha_star, beta_star)
        h_tl = rescore_nbests(ext["post_nbests"], alpha_star, beta_star)

        s_ng, u_ng = compute_v2_utterance_stats(refs, h_ng)
        s_tg, u_tg = compute_v2_utterance_stats(refs, h_tg)
        s_nl, u_nl = compute_v2_utterance_stats(refs, h_nl)
        s_tl, u_tl = compute_v2_utterance_stats(refs, h_tl)

        col_lm = compute_collapse_stats(h_nl, h_tl)
        col_g = compute_collapse_stats(h_ng, h_tg)

        bt_primary = paired_cluster_bootstrap_v2(u_nl, u_tl, metric="wer", n_boot=10000, seed=2026)
        bt_primary_cer = paired_cluster_bootstrap_v2(u_nl, u_tl, metric="cer", n_boot=10000, seed=2026)
        bt_primary_tc = paired_cluster_bootstrap_v2(u_nl, u_tl, metric="tc_wer", n_boot=10000, seed=2026)
        bt_greedy = paired_cluster_bootstrap_v2(u_ng, u_tg, metric="wer", n_boot=10000, seed=2026)
        bt_lm_only = paired_cluster_bootstrap_v2(u_ng, u_nl, metric="wer", n_boot=10000, seed=2026)
        bt_full_stack = paired_cluster_bootstrap_v2(u_ng, u_tl, metric="wer", n_boot=10000, seed=2026)

        write_json_gz(
            utts_out / f"6a2_sutalm_{sp_name}_utts.json.gz",
            {"notta_greedy": u_ng, "tta_greedy": u_tg, "notta_lm": u_nl, "tta_lm": u_tl},
        )

        blind_splits_out[sp_name] = {
            "n_clips": len(refs),
            "audio_sec": round(tot_sec, 2),
            "notta_greedy": s_ng,
            "tta_greedy": s_tg,
            "notta_lm": s_nl,
            "tta_lm": s_tl,
            "k8_oracle_wer_pre_tta": compute_oracle_wer(refs, ext["pre_nbests"]),
            "k8_oracle_wer_post_tta": compute_oracle_wer(refs, ext["post_nbests"]),
            "collapse_greedy": col_g,
            "collapse_lm": col_lm,
            "timing": {
                "wall_sec": ext["wall_sec"],
                "gpu_tta_sec": ext["gpu_tta_sec"],
                "cpu_beam_sec": ext["cpu_beam_sec"],
                "tta_ms_per_clip": ext["tta_ms_per_clip"],
                "peak_vram_reserved_mib": ext["peak_vram_reserved_mib"],
            },
            "bootstraps_10k": {
                "tta_lm_vs_notta_lm_wer": bt_primary,
                "tta_lm_vs_notta_lm_cer": bt_primary_cer,
                "tta_lm_vs_notta_lm_tc_wer": bt_primary_tc,
                "tta_greedy_vs_notta_greedy_wer": bt_greedy,
                "notta_lm_vs_notta_greedy_wer": bt_lm_only,
                "tta_lm_vs_notta_greedy_wer": bt_full_stack,
            },
        }
        pooled_utts["notta_greedy"].extend(u_ng)
        pooled_utts["tta_greedy"].extend(u_tg)
        pooled_utts["notta_lm"].extend(u_nl)
        pooled_utts["tta_lm"].extend(u_tl)
        pooled_hyps["notta_greedy"].extend(h_ng)
        pooled_hyps["tta_greedy"].extend(h_tg)
        pooled_hyps["notta_lm"].extend(h_nl)
        pooled_hyps["tta_lm"].extend(h_tl)
        pooled_refs.extend(refs)
        pooled_pre_nb.extend(ext["pre_nbests"])
        pooled_post_nb.extend(ext["post_nbests"])

        print(
            f"  [{sp_name:16s} ({len(refs):3d})] "
            f"Greedy: {s_ng['norm_wer_pct']:.2f}% -> {s_tg['norm_wer_pct']:.2f}% ({bt_greedy['diff_b_minus_a']:+.3f}pp) | "
            f"+LM: {s_nl['norm_wer_pct']:.2f}% -> {s_tl['norm_wer_pct']:.2f}% "
            f"(d={bt_primary['diff_b_minus_a']:+.3f}pp CI=[{bt_primary['ci95_lo']:+.3f},{bt_primary['ci95_hi']:+.3f}] p={bt_primary['p_value_two_sided']:.4f}, col={col_lm['blank_collapse_rate_pct']:.2f}%) | "
            f"Oracle: {blind_splits_out[sp_name]['k8_oracle_wer_pre_tta']:.2f}% -> {blind_splits_out[sp_name]['k8_oracle_wer_post_tta']:.2f}%",
            flush=True,
        )

    # Pooled 1,209-clip blind noisy evaluation
    p_bt_primary = paired_cluster_bootstrap_v2(
        pooled_utts["notta_lm"], pooled_utts["tta_lm"], metric="wer", n_boot=10000, seed=2026
    )
    p_bt_cer = paired_cluster_bootstrap_v2(
        pooled_utts["notta_lm"], pooled_utts["tta_lm"], metric="cer", n_boot=10000, seed=2026
    )
    p_bt_tc = paired_cluster_bootstrap_v2(
        pooled_utts["notta_lm"], pooled_utts["tta_lm"], metric="tc_wer", n_boot=10000, seed=2026
    )
    p_bt_greedy = paired_cluster_bootstrap_v2(
        pooled_utts["notta_greedy"], pooled_utts["tta_greedy"], metric="wer", n_boot=10000, seed=2026
    )
    p_bt_lm_only = paired_cluster_bootstrap_v2(
        pooled_utts["notta_greedy"], pooled_utts["notta_lm"], metric="wer", n_boot=10000, seed=2026
    )
    p_bt_full_stack = paired_cluster_bootstrap_v2(
        pooled_utts["notta_greedy"], pooled_utts["tta_lm"], metric="wer", n_boot=10000, seed=2026
    )
    pooled_col_lm = compute_collapse_stats(pooled_hyps["notta_lm"], pooled_hyps["tta_lm"])
    pooled_oracle_pre = compute_oracle_wer(pooled_refs, pooled_pre_nb)
    pooled_oracle_post = compute_oracle_wer(pooled_refs, pooled_post_nb)

    h2_cfg = p2["hypothesis_H6A_2"]
    h2_pass = (
        p_bt_primary["diff_b_minus_a"] <= float(h2_cfg["min_gain_tta_lm_vs_notta_lm_pp"])
        and p_bt_primary["p_value_two_sided"] < float(h2_cfg["max_p_value"])
        and pooled_col_lm["blank_collapse_rate_pct"] == 0.0
    )
    h2_cond = (
        not h2_pass
        and p_bt_primary["diff_b_minus_a"] < 0.0
        and p_bt_primary["p_value_two_sided"] < float(h2_cfg["max_p_value"])
        and pooled_col_lm["blank_collapse_rate_pct"] == 0.0
    )

    # Additivity ratio: (TTA gain with LM) / (TTA gain without LM)
    additivity_ratio = round(
        p_bt_primary["diff_b_minus_a"] / p_bt_greedy["diff_b_minus_a"], 3
    ) if abs(p_bt_greedy["diff_b_minus_a"]) > 1e-6 else None

    summary = {
        "prereg_sha256": prereg_sha,
        "lm_used": {
            "type": "bemtevi_v2_truecase_4gram_plus_zero_encoder_ilm",
            "path": p2["production_assets"]["lm_4gram"],
            "size_mib": round(lm_path.stat().st_size / (1024**2), 3),
            "neural_rescorer_status": (
                "5p_ptbr_15m_100mtok ONNX/PT checkpoint was trained & exported on Mac "
                "(/Users/marcelolx/projects/math-for-llms) and is absent on local Windows "
                "(verified in C:/Users/marce/projects/math-for-llms and HuggingFace cache); "
                "scored cleanly with bemtevi's audited 5.133 MiB true-case 4-gram LM + exact Zero-Encoder ILM."
            ),
        },
        "tta_config_used": p2["tta_config"],
        "val_tuning": val_summary,
        "blind_splits": blind_splits_out,
        "pooled_noisy_blind_1209": {
            "splits": [x["name"] for x in p2["blind_splits"]],
            "n_clips": len(pooled_refs),
            "k8_oracle_wer_pre_tta": pooled_oracle_pre,
            "k8_oracle_wer_post_tta": pooled_oracle_post,
            "collapse_lm": pooled_col_lm,
            "tta_lm_vs_notta_lm_wer": p_bt_primary,
            "tta_lm_vs_notta_lm_cer": p_bt_cer,
            "tta_lm_vs_notta_lm_tc_wer": p_bt_tc,
            "tta_greedy_vs_notta_greedy_wer": p_bt_greedy,
            "notta_lm_vs_notta_greedy_wer": p_bt_lm_only,
            "tta_lm_vs_notta_greedy_wer": p_bt_full_stack,
            "tta_additivity_retention_ratio": additivity_ratio,
        },
        "verdict_H6A_2": {
            "passed": bool(h2_pass),
            "verdict": "PROMOTE" if h2_pass else ("CONDITIONAL" if h2_cond else "DROP"),
            "pooled_tta_lm_vs_notta_lm_pp": p_bt_primary["diff_b_minus_a"],
            "pooled_p_value": p_bt_primary["p_value_two_sided"],
            "pooled_ci95": [p_bt_primary["ci95_lo"], p_bt_primary["ci95_hi"]],
            "blank_collapse_rate_pct": pooled_col_lm["blank_collapse_rate_pct"],
            "tta_additivity_retention_ratio": additivity_ratio,
        },
    }
    out_path = out_dir / "track6a2_sutalm_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\n[6A.2 COMPLETE] Saved summary -> {out_path}", flush=True)
    print("H6A.2 Verdict:", json.dumps(summary["verdict_H6A_2"]), flush=True)


if __name__ == "__main__":
    main()
