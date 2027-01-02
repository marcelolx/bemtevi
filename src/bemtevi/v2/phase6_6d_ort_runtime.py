"""Phase 6 — Gate 6D Track 6D.2 Pure Zero-PyTorch ONNX Runtime `MatMulNBits` W4A8 +
Stateless `HAINAN-TDT` (`D={0..4}`) + `5.13 MiB` 4-Gram LM + Zero-Encoder ILM +
Rollback-Safe Hotword Prefix Trie Runtime.

STRICT ZERO-PYTORCH INVARIANT:
  - Imports ZERO `torch` or `torchaudio` anywhere (enforced via `assert "torch" not in sys.modules`!).
  - Uses ONLY `numpy`, `onnxruntime`, `sentencepiece`, `bemtevi.frontend.NumpyLogMelFrontend`,
    `bemtevi.lm.SubwordNgramLM`, `bemtevi.v2.phase5_5w_hotword_trie.SubwordHotwordTrie`, and
    `bemtevi.v2.augment_v2.augment_speaker_eval`.
  - Runs as a standalone fresh subprocess for Track 6D.2 verification & evaluation!
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

from bemtevi.frontend import NumpyLogMelFrontend
from bemtevi.lm import SubwordNgramLM, _log_softmax_1d, _logaddexp
from bemtevi.v2.augment_v2 import augment_speaker_eval
from bemtevi.v2.phase5_5w_hotword_trie import SubwordHotwordTrie

SAMPLE_RATE = 16000


def read_wav_pcm16(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        raw = w.readframes(w.getnframes())
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) * (1.0 / 32768.0)


def load_jsonl_waveforms_numpy(
    jsonl_path: Path,
    data_root: Path,
    speaker_seed: int | None = None,
) -> tuple[list[np.ndarray], list[str], float]:
    wavs: list[np.ndarray] = []
    refs: list[str] = []
    tot_sec = 0.0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            wav_p = str(data_root / r["audio"])
            w = read_wav_pcm16(wav_p)
            if speaker_seed is not None:
                rng = np.random.default_rng(int(speaker_seed) + idx * 7919)
                w = augment_speaker_eval(w, sr=SAMPLE_RATE, rng=rng)
            wavs.append(w)
            refs.append(r.get("text", ""))
            tot_sec += len(w) / float(SAMPLE_RATE)
    return wavs, refs, tot_sec


class V3StatelessTDTORTTranscriber:
    """Zero-PyTorch ONNX Runtime W4A8 transcriber for `bemtevi v3` Stateless `Conv1d(k=2)` + `TDT D={0..4}`."""

    def __init__(
        self,
        enc_path: Path | str,
        pred_path: Path | str,
        jnt_path: Path | str,
        sp_path: Path | str,
        lm_path: Path | str | None = None,
        threads: int = 4,
        durations: tuple[int, ...] = (0, 1, 2, 3, 4),
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        self.enc_sess = ort.InferenceSession(str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.pred_sess = ort.InferenceSession(str(pred_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.jnt_sess = ort.InferenceSession(str(jnt_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sp = spm.SentencePieceProcessor(model_file=str(sp_path))
        self.vocab_size = int(self.sp.get_piece_size())
        self.durations = tuple(int(d) for d in durations)
        self.n_dur = len(self.durations)
        self.d_max = max(self.durations)
        self.frontend = NumpyLogMelFrontend(n_mels=80)
        self.lm = SubwordNgramLM.load(lm_path) if lm_path is not None else None
        self.eos_id = self.lm.eos_id if self.lm is not None else self.vocab_size

        # Infer joint_dim from joint input shape
        joint_dim = 256
        for inp in self.jnt_sess.get_inputs():
            if inp.name == "enc_frame" and inp.shape and isinstance(inp.shape[-1], int):
                joint_dim = int(inp.shape[-1])
        self.joint_dim = joint_dim
        self._zero_enc = np.zeros((1, self.joint_dim), dtype=np.float32)

        # Persistent stateless bigram caches (exact mathematically because Conv1d(k=2) depends ONLY on last 2 tokens!)
        self._pred_cache: dict[tuple[int, int], np.ndarray] = {}
        self._ilm_cache: dict[tuple[int, int], np.ndarray] = {}
        self._sos_pred_p = self._get_pred_p(0, 0)

    def clear_caches(self) -> None:
        self._pred_cache.clear()
        self._ilm_cache.clear()
        self._sos_pred_p = self._get_pred_p(0, 0)

    def _get_pred_p(self, prev_tok: int, curr_tok: int, use_cache: bool = True) -> np.ndarray:
        key = (prev_tok, curr_tok)
        if use_cache:
            cached = self._pred_cache.get(key)
            if cached is not None:
                return cached
        tok_pair = np.array([[prev_tok, curr_tok]], dtype=np.int64)
        pred_p = self.pred_sess.run(None, {"tok_pair": tok_pair})[0]
        if use_cache:
            self._pred_cache[key] = pred_p
        return pred_p

    def _get_ilm_lp(self, prev_tok: int, curr_tok: int, pred_p: np.ndarray) -> np.ndarray:
        key = (prev_tok, curr_tok)
        cached = self._ilm_cache.get(key)
        if cached is not None:
            return cached
        logits = self.jnt_sess.run(None, {"enc_frame": self._zero_enc, "pred_step": pred_p})[0][0]
        # Zero-Encoder ILM strictly over the V-1 non-blank token logits (excluding TDT duration logits!)
        nb_lp = _log_softmax_1d(logits[1 : self.vocab_size])
        self._ilm_cache[key] = nb_lp
        return nb_lp

    def encode_wav(self, wav: np.ndarray) -> tuple[np.ndarray, int]:
        feats, ml = self.frontend(wav)
        enc_proj, enc_lens = self.enc_sess.run(None, {"feats": feats, "mel_lens": ml})
        return enc_proj, int(enc_lens[0])

    def decode_greedy(
        self,
        enc_proj: np.ndarray,
        T_b: int,
        max_sym_per_frame: int = 5,
        use_pred_cache: bool = False,
    ) -> tuple[str, dict]:
        """Exact Stateless `Conv1d(k=2)` TDT (`D={0..4}`) greedy decoder in pure NumPy + ORT."""
        V = self.vocab_size
        prev_tok = 0
        curr_tok = 0
        pred_p = self._sos_pred_p if use_pred_cache else self._get_pred_p(0, 0, use_cache=False)

        hyps: list[int] = []
        t = 0
        emitted_at_t = 0
        frames_eval = 0
        joint_evals = 0
        last_t = -1
        dur_hist = [0] * self.n_dur

        while t < T_b:
            if t != last_t:
                frames_eval += 1
                last_t = t
            e_t = enc_proj[:, t, :]
            logits = self.jnt_sess.run(None, {"enc_frame": e_t, "pred_step": pred_p})[0][0]
            joint_evals += 1

            k = int(np.argmax(logits[:V]))
            if k == 0:
                d = 1 + int(np.argmax(logits[V + 1 :]))
                dur_hist[d] += 1
                t += d
                emitted_at_t = 0
            else:
                hyps.append(k)
                d = int(np.argmax(logits[V:]))
                dur_hist[d] += 1
                prev_tok, curr_tok = curr_tok, k
                pred_p = self._get_pred_p(prev_tok, curr_tok, use_cache=use_pred_cache)
                if d > 0:
                    t += d
                    emitted_at_t = 0
                else:
                    emitted_at_t += 1
                    if emitted_at_t >= max_sym_per_frame:
                        t += 1
                        emitted_at_t = 0

        stats = {
            "total_frames": T_b,
            "frames_evaluated": frames_eval,
            "joint_evals": joint_evals,
            "emitted_tokens": len(hyps),
            "dur_hist": dur_hist,
        }
        return self.sp.decode(hyps).strip(), stats

    def decode_beam_tdt(
        self,
        enc_proj: np.ndarray,
        T_b: int,
        trie: SubwordHotwordTrie | None = None,
        beam_size: int = 4,
        lm_weight: float = 0.20,
        ilm_weight: float = 0.15,
        tok_bonus: float = 0.0,
        max_sym_per_frame: int = 3,
        fast_blank_thresh: float = 0.98,
        prune_margin: float = 8.0,
        dur_prune_margin: float = 3.0,
        trie_acoustic_margin: float = 5.5,
    ) -> str:
        """Exact Duration-Aware TDT Modified Beam Search (`D={0..4}`) + 4-Gram LM +
        Stateless Zero-Encoder ILM + Rollback-Safe Hotword Prefix Trie.

        Exact terminal span invariant:
          - Every blank transition at frame `t` picks `d in {1 .. min(d_max, T_b - t)}`.
          - Every non-blank transition picks `d in {0 .. min(d_max, T_b - t)}`.
          - All completed hypotheses land in `buckets[T_b]` with exact total duration `T_b`!
        Zero-Drift Trie invariant:
          - When `trie is None` or `trie.empty`: exact `0.0` score delta vs plain TDT Beam+LM+ILM.
          - Any hypothesis with zero complete word-boundary-aligned hotwords receives exact `0.0`
            net trie bonus after `finalize_eos`!
        """
        if T_b <= 0:
            return ""
        V = self.vocab_size
        use_lm = (self.lm is not None) and (lm_weight != 0.0)
        use_ilm = ilm_weight != 0.0
        use_trie = (trie is not None) and (not trie.empty)
        blank_log_thresh = math.log(fast_blank_thresh) if fast_blank_thresh > 0.0 else 1.0
        expand_k = max(beam_size, 4)

        # Deterministic trie state per prefix `ys`
        trie_state: dict[tuple[int, ...], tuple[int, float]] = {(): (0, 0.0)}

        # Time-indexed buckets `buckets[t]`: dict[ys -> (ac_score, aux_score)]
        buckets: list[dict[tuple[int, ...], tuple[float, float]]] = [{} for _ in range(T_b + 1)]
        buckets[0][()] = (0.0, 0.0)

        def _merge(target: dict[tuple[int, ...], tuple[float, float]], ys: tuple[int, ...], ac: float, aux: float) -> None:
            old = target.get(ys)
            if old is None:
                target[ys] = (ac, aux)
            else:
                target[ys] = (_logaddexp(old[0], ac), old[1])

        for t in range(T_b):
            cur_bucket = buckets[t]
            if not cur_bucket:
                continue
            buckets[t] = {}  # release memory as time advances

            e_t = enc_proj[:, t, :]
            t_rem = T_b - t
            max_d_allowed = min(self.d_max, t_rem)

            # Prune incoming bucket at frame t to top beam_size
            frontier = dict(
                sorted(cur_bucket.items(), key=lambda kv: kv[1][0] + kv[1][1], reverse=True)[:beam_size]
            )

            for sym_step in range(max_sym_per_frame + 1):
                if not frontier:
                    break
                next_frontier: dict[tuple[int, ...], tuple[float, float]] = {}
                items = sorted(frontier.items(), key=lambda kv: kv[1][0] + kv[1][1], reverse=True)[:beam_size]

                for ys, (ac_s, aux_s) in items:
                    prev_tok = ys[-2] if len(ys) >= 2 else 0
                    curr_tok = ys[-1] if len(ys) >= 1 else 0
                    pred_p = self._get_pred_p(prev_tok, curr_tok, use_cache=True)
                    logits = self.jnt_sess.run(None, {"enc_frame": e_t, "pred_step": pred_p})[0][0]

                    log_p_tok = _log_softmax_1d(logits[:V])
                    log_p_dur_nb = _log_softmax_1d(logits[V:])
                    log_p_dur_b = _log_softmax_1d(logits[V + 1 :])

                    # 1. Blank duration-skipping transitions: d in {1 .. max_d_allowed}
                    lp_blk = float(log_p_tok[0])
                    b_slice = log_p_dur_b[:max_d_allowed]
                    b_max = float(np.max(b_slice))
                    b_floor = b_max - dur_prune_margin
                    for d in range(1, max_d_allowed + 1):
                        lp_d = float(b_slice[d - 1])
                        if lp_d >= b_floor:
                            _merge(buckets[t + d], ys, ac_s + lp_blk + lp_d, aux_s)

                    # 2. Non-blank emissions (+ duration skipping d in {0 .. max_d_allowed})
                    if sym_step == max_sym_per_frame or lp_blk >= blank_log_thresh:
                        continue

                    nb_logp = log_p_tok[1:]
                    top_idx = np.argpartition(nb_logp, -expand_k)[-expand_k:]
                    cand_toks = [int(idx0) + 1 for idx0 in top_idx]

                    if use_trie and trie is not None:
                        cur_node, cur_pend = trie_state[ys]
                        max_nb = float(np.max(nb_logp))
                        ac_floor = max_nb - trie_acoustic_margin
                        cand_set = set(cand_toks)
                        if cur_node > 0:
                            for ctok in trie.nodes[cur_node].children:
                                if ctok not in cand_set and float(log_p_tok[ctok]) >= ac_floor:
                                    cand_toks.append(ctok)
                                    cand_set.add(ctok)
                        root_floor = max_nb - min(trie_acoustic_margin, 3.5)
                        for rtok in trie.nodes[0].children:
                            if rtok not in cand_set and float(log_p_tok[rtok]) >= root_floor:
                                cand_toks.append(rtok)
                                cand_set.add(rtok)
                    else:
                        cur_node, cur_pend = 0, 0.0

                    ilm_lp = self._get_ilm_lp(prev_tok, curr_tok, pred_p) if use_ilm else None

                    # Active non-blank durations within dur_prune_margin of best allowed duration
                    nb_d_slice = log_p_dur_nb[: max_d_allowed + 1]
                    nb_d_max = float(np.max(nb_d_slice))
                    nb_d_floor = nb_d_max - dur_prune_margin
                    active_ds = [d for d in range(0, max_d_allowed + 1) if float(nb_d_slice[d]) >= nb_d_floor]

                    for k in cand_toks:
                        idx0 = k - 1
                        new_ys = ys + (k,)
                        lp_k = float(log_p_tok[k])
                        delta_aux = tok_bonus
                        if use_lm and self.lm is not None:
                            delta_aux += lm_weight * self.lm.score_next(ys, k)
                        if use_ilm and ilm_lp is not None:
                            delta_aux -= ilm_weight * float(ilm_lp[idx0])
                        if use_trie and trie is not None:
                            nxt_node, nxt_pend, d_trie = trie.step(cur_node, cur_pend, k)
                            delta_aux += d_trie
                            if new_ys not in trie_state:
                                trie_state[new_ys] = (nxt_node, nxt_pend)
                        new_aux = aux_s + delta_aux

                        for d in active_ds:
                            new_ac = ac_s + lp_k + float(nb_d_slice[d])
                            if d == 0:
                                if (sym_step + 1) < max_sym_per_frame:
                                    _merge(next_frontier, new_ys, new_ac, new_aux)
                                else:
                                    # Reached max_sym_per_frame: force advance by 1 frame cleanly
                                    _merge(buckets[t + 1], new_ys, new_ac, new_aux)
                            else:
                                _merge(buckets[t + d], new_ys, new_ac, new_aux)

                if next_frontier:
                    ref_best = -math.inf
                    for d_chk in range(1, max_d_allowed + 1):
                        if buckets[t + d_chk]:
                            cand_b = max(v[0] + v[1] for v in buckets[t + d_chk].values())
                            if cand_b > ref_best:
                                ref_best = cand_b
                    cand = sorted(next_frontier.items(), key=lambda kv: kv[1][0] + kv[1][1], reverse=True)[:beam_size]
                    if ref_best == -math.inf:
                        frontier = dict(cand)
                    else:
                        frontier = {ys: sc for ys, sc in cand if (sc[0] + sc[1]) >= ref_best - prune_margin}
                else:
                    frontier = {}

        final_bucket = buckets[T_b]
        best_ys: tuple[int, ...] = ()
        best_sc = -math.inf
        for ys, (ac_s, aux_s) in final_bucket.items():
            sc = ac_s + aux_s
            if use_lm and self.lm is not None:
                sc += lm_weight * self.lm.score_next(ys, self.eos_id)
            if use_trie and trie is not None:
                nd, pd = trie_state[ys]
                sc += trie.finalize_eos(nd, pd)
            if sc > best_sc:
                best_sc = sc
                best_ys = ys
        return self.sp.decode(list(best_ys)).strip()


def benchmark_ort_latency(
    enc_path: Path,
    pred_path: Path,
    jnt_path: Path,
    sp_path: Path,
    wavs: list[np.ndarray],
    threads: int,
    n_clips: int = 50,
    warmup_clips: int = 3,
) -> dict:
    """Measure uncached single-process real ORT W4A8 CPU B=1 latency (enc_ms + dec_ms, xRT)."""
    tr = V3StatelessTDTORTTranscriber(enc_path, pred_path, jnt_path, sp_path, lm_path=None, threads=threads)
    n_use = min(int(n_clips), len(wavs))
    n_warm = min(int(warmup_clips), n_use)

    for i in range(n_warm):
        ep, tb = tr.encode_wav(wavs[i])
        tr.decode_greedy(ep, tb, use_pred_cache=False)

    enc_ms_list: list[float] = []
    dec_ms_list: list[float] = []
    tot_audio_sec = 0.0
    tot_frames = 0
    frames_eval = 0
    joint_evals = 0

    for i in range(n_use):
        w = wavs[i]
        tot_audio_sec += len(w) / float(SAMPLE_RATE)
        t0 = time.perf_counter()
        ep, tb = tr.encode_wav(w)
        t1 = time.perf_counter()
        _, st = tr.decode_greedy(ep, tb, use_pred_cache=False)
        t2 = time.perf_counter()
        enc_ms_list.append((t1 - t0) * 1000.0)
        dec_ms_list.append((t2 - t1) * 1000.0)
        tot_frames += st["total_frames"]
        frames_eval += st["frames_evaluated"]
        joint_evals += st["joint_evals"]

    enc_sum = float(sum(enc_ms_list))
    dec_sum = float(sum(dec_ms_list))
    tot_sum = enc_sum + dec_sum
    tot_wall = tot_sum / 1000.0
    dec_wall = dec_sum / 1000.0
    return {
        "n_clips": n_use,
        "warmup_clips": n_warm,
        "num_threads": int(threads),
        "cpu_model": platform.processor(),
        "ort_version": ort.__version__,
        "total_audio_sec": round(tot_audio_sec, 2),
        "mean_clip_sec": round(tot_audio_sec / max(1, n_use), 3),
        "encode_ms_per_clip": round(enc_sum / max(1, n_use), 2),
        "decode_ms_per_clip": round(dec_sum / max(1, n_use), 2),
        "total_ms_per_clip": round(tot_sum / max(1, n_use), 2),
        "median_total_ms_per_clip": round(float(statistics.median([a + b for a, b in zip(enc_ms_list, dec_ms_list)])), 2),
        "xrt": round(tot_audio_sec / max(1e-6, tot_wall), 2),
        "rtf": round(tot_wall / max(1e-6, tot_audio_sec), 5),
        "decoder_xrt": round(tot_audio_sec / max(1e-6, dec_wall), 2),
        "frames_eval_ratio": round(frames_eval / max(1, tot_frames), 4),
        "joint_evals_per_frame": round(joint_evals / max(1, tot_frames), 4),
    }


def _cli_main() -> None:
    """Fresh zero-PyTorch subprocess entry point driven by a JSON job specification."""
    assert "torch" not in sys.modules, "PyTorch was unexpectedly imported before runtime start!"
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-json", type=str, required=True)
    args = parser.parse_args()

    job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
    mode = job["mode"]
    out_path = Path(job["output_json"])

    if mode == "smoke_check":
        tr = V3StatelessTDTORTTranscriber(
            job["enc_path"], job["pred_path"], job["jnt_path"], job["sp_path"],
            lm_path=job.get("lm_path"), threads=int(job.get("threads", 4)),
        )
        rng = np.random.default_rng(2026)
        wav = rng.standard_normal(32000).astype(np.float32) * 0.05
        ep, tb = tr.encode_wav(wav)
        txt_g, st_g = tr.decode_greedy(ep, tb)
        txt_b0 = tr.decode_beam_tdt(ep, tb, trie=None, beam_size=4, lm_weight=0.20, ilm_weight=0.15)
        empty_trie = SubwordHotwordTrie(tr.sp, [], bias_weight=1.2, min_subword_len=2)
        txt_b_empty = tr.decode_beam_tdt(ep, tb, trie=empty_trie, beam_size=4, lm_weight=0.20, ilm_weight=0.15)
        sample_trie = SubwordHotwordTrie(tr.sp, ["Kubernetes", "PostgreSQL", "Florianópolis"], bias_weight=1.2, min_subword_len=2)
        txt_b_hw = tr.decode_beam_tdt(ep, tb, trie=sample_trie, beam_size=4, lm_weight=0.20, ilm_weight=0.15)

        assert "torch" not in sys.modules, "PyTorch leaked into zero-PyTorch subprocess!"
        res = {
            "torch_in_sys_modules": "torch" in sys.modules,
            "ort_version": ort.__version__,
            "enc_shape": list(ep.shape),
            "T_b": int(tb),
            "enc_finite": bool(np.isfinite(ep).all()),
            "greedy_text": txt_g,
            "greedy_stats": st_g,
            "beam_no_trie_equals_empty_trie": bool(txt_b0 == txt_b_empty),
            "beam_hw_ok": isinstance(txt_b_hw, str),
            "pass": bool(("torch" not in sys.modules) and np.isfinite(ep).all() and (txt_b0 == txt_b_empty)),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if mode == "full_track6d2_eval":
        enc_p = Path(job["enc_path"])
        pred_p = Path(job["pred_path"])
        jnt_p = Path(job["jnt_path"])
        sp_p = Path(job["sp_path"])
        lm_p = Path(job["lm_path"])
        data_root = Path(job["data_root"])

        # 1. Latency benchmark (1T & 4T) on val_clean (uncached, single-process)
        vc_spec = job["splits"]["val_clean"]
        vc_wavs, vc_refs, vc_sec = load_jsonl_waveforms_numpy(
            Path(vc_spec["jsonl"]), data_root, speaker_seed=vc_spec.get("speaker_seed")
        )
        lat_by_threads = {}
        for nt in job["threads_tested"]:
            lat_by_threads[f"{int(nt)}T"] = benchmark_ort_latency(
                enc_p, pred_p, jnt_p, sp_p, vc_wavs,
                threads=int(nt),
                n_clips=int(job["lat_n_clips"]),
                warmup_clips=int(job["lat_warmup_clips"]),
            )
            print(
                f"  [ORT LATENCY {nt}T] total={lat_by_threads[f'{nt}T']['total_ms_per_clip']:.2f} ms/clip "
                f"(enc={lat_by_threads[f'{nt}T']['encode_ms_per_clip']:.2f}, dec={lat_by_threads[f'{nt}T']['decode_ms_per_clip']:.2f}) "
                f"| {lat_by_threads[f'{nt}T']['xrt']:.2f}x RT",
                flush=True,
            )

        # 2. Full 3-split evaluation: ORT Greedy vs ORT TDT Beam-4 + 4-gram LM + Zero-Encoder ILM
        tr = V3StatelessTDTORTTranscriber(enc_p, pred_p, jnt_p, sp_p, lm_path=lm_p, threads=4)
        b_cfg = job["tdt_beam_lm_config"]
        split_outputs: dict[str, dict] = {}
        vc_encoded: list[tuple[np.ndarray, int]] = []

        for sp_name, sp_spec in job["splits"].items():
            if sp_name == "val_clean":
                wavs, refs, tot_sec = vc_wavs, vc_refs, vc_sec
            else:
                wavs, refs, tot_sec = load_jsonl_waveforms_numpy(
                    Path(sp_spec["jsonl"]), data_root, speaker_seed=sp_spec.get("speaker_seed")
                )
            t0 = time.perf_counter()
            hyps_greedy: list[str] = []
            hyps_beam_lm: list[str] = []
            tot_f = eval_f = j_evals = 0
            for w in wavs:
                ep, tb = tr.encode_wav(w)
                if sp_name == "val_clean":
                    vc_encoded.append((ep, tb))
                hg, st = tr.decode_greedy(ep, tb, max_sym_per_frame=5, use_pred_cache=True)
                hb = tr.decode_beam_tdt(
                    ep,
                    tb,
                    trie=None,
                    beam_size=int(b_cfg["beam_size"]),
                    lm_weight=float(b_cfg["lm_weight"]),
                    ilm_weight=float(b_cfg["ilm_weight"]),
                    tok_bonus=float(b_cfg["tok_bonus"]),
                    max_sym_per_frame=int(b_cfg["max_sym_per_frame"]),
                    fast_blank_thresh=float(b_cfg["fast_blank_thresh"]),
                    prune_margin=float(b_cfg["prune_margin"]),
                    dur_prune_margin=float(b_cfg["dur_prune_margin"]),
                )
                hyps_greedy.append(hg)
                hyps_beam_lm.append(hb)
                tot_f += st["total_frames"]
                eval_f += st["frames_evaluated"]
                j_evals += st["joint_evals"]
            elapsed = round(time.perf_counter() - t0, 2)
            print(
                f"  [ORT {sp_name}] {len(wavs)} clips ({tot_sec/60:.1f} min) decoded greedy+beam4+LM in {elapsed:.1f}s "
                f"(frames_eval_ratio={eval_f/max(1,tot_f):.4f})",
                flush=True,
            )
            split_outputs[sp_name] = {
                "n_clips": len(wavs),
                "audio_sec": round(tot_sec, 2),
                "refs": refs,
                "hyps_greedy": hyps_greedy,
                "hyps_beam4_lm": hyps_beam_lm,
                "greedy_frames_eval_ratio": round(eval_f / max(1, tot_f), 4),
                "greedy_joint_evals_per_frame": round(j_evals / max(1, tot_f), 4),
                "elapsed_sec": elapsed,
            }

        # 3. Rollback-Safe Hotword Prefix Trie on TDT Beam-4 + 4-gram LM + ILM (val_clean)
        hw_cfg = job["hotword_trie_config"]
        trie_hyps: dict[str, list[str]] = {}
        trie_meta: dict[str, dict] = {}
        for mode_name, words in job["hotword_lexicons"].items():
            trie_obj = SubwordHotwordTrie(
                tr.sp,
                words,
                bias_weight=float(hw_cfg["bias_weight"]),
                min_subword_len=int(hw_cfg["min_subword_len"]),
                max_phrase_bonus=float(hw_cfg["max_phrase_bonus"]),
            )
            t0 = time.perf_counter()
            hyps_t: list[str] = []
            for ep, tb in vc_encoded:
                hyps_t.append(
                    tr.decode_beam_tdt(
                        ep,
                        tb,
                        trie=trie_obj,
                        beam_size=int(b_cfg["beam_size"]),
                        lm_weight=float(b_cfg["lm_weight"]),
                        ilm_weight=float(b_cfg["ilm_weight"]),
                        tok_bonus=float(b_cfg["tok_bonus"]),
                        max_sym_per_frame=int(b_cfg["max_sym_per_frame"]),
                        fast_blank_thresh=float(b_cfg["fast_blank_thresh"]),
                        prune_margin=float(b_cfg["prune_margin"]),
                        dur_prune_margin=float(b_cfg["dur_prune_margin"]),
                        trie_acoustic_margin=float(hw_cfg["trie_acoustic_margin"]),
                    )
                )
            dt = round(time.perf_counter() - t0, 2)
            trie_hyps[mode_name] = hyps_t
            trie_meta[mode_name] = {
                "n_terms_input": trie_obj.n_terms_input,
                "n_terms_inserted": trie_obj.n_terms_inserted,
                "n_nodes": len(trie_obj.nodes),
                "decode_elapsed_sec": dt,
            }
            print(
                f"  [ORT TRIE {mode_name}] inserted={trie_obj.n_terms_inserted}/{trie_obj.n_terms_input} "
                f"nodes={len(trie_obj.nodes)} decoded {len(vc_encoded)} clips in {dt:.1f}s",
                flush=True,
            )

        # Final zero-PyTorch assertion!
        assert "torch" not in sys.modules, "PyTorch leaked into zero-PyTorch Track 6D.2 runtime!"

        res = {
            "torch_in_sys_modules": "torch" in sys.modules,
            "ort_version": ort.__version__,
            "latency": lat_by_threads,
            "splits": split_outputs,
            "trie_val_clean_hyps": trie_hyps,
            "trie_meta": trie_meta,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"  [ZERO-PYTORCH SUBPROCESS DONE] torch_in_sys_modules={res['torch_in_sys_modules']} -> {out_path}", flush=True)
        return

    raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    _cli_main()
