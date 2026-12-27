"""Compact PT-BR subword 4-gram LM & RNN-T Modified Beam Search with Zero-Encoder ILM.

Pure NumPy + ONNX Runtime — zero PyTorch required.
Supports both Bem-te-vi v2 (1,536-token true-case vocab, pred_dim=384) and
Bem-te-vi v1 (1,024-token lowercase vocab, pred_dim=512) automatically.
"""

from __future__ import annotations

import gzip
import math
import struct
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

BOS_ID = 0
# Legacy v1 constants kept for backwards compatibility
EOS_ID = 1024
VOCAB_WITH_EOS = 1025


class SubwordNgramLM:
    """Compact interpolated absolute-discounting 4-gram subword LM with KN continuation unigram.

    Probabilities are stored in natural log (ln) space to match acoustic log-softmax directly.
    """

    def __init__(
        self,
        order: int = 4,
        vocab_size: int = 1024,
        unigram_lp: np.ndarray | None = None,
        ngram_lp: list[dict[tuple[int, ...], float]] | None = None,
        backoff_lw: list[dict[tuple[int, ...], float]] | None = None,
    ) -> None:
        self.order = order
        self.vocab_size = int(vocab_size)
        self.eos_id = self.vocab_size
        self.vocab_with_eos = self.vocab_size + 1
        self.unigram_lp = (
            unigram_lp
            if unigram_lp is not None
            else np.full(self.vocab_with_eos, -math.log(self.vocab_with_eos), dtype=np.float32)
        )
        self.ngram_lp = ngram_lp if ngram_lp is not None else [{} for _ in range(max(0, order - 1))]
        self.backoff_lw = backoff_lw if backoff_lw is not None else [{} for _ in range(max(0, order - 1))]

    def save(self, path: Path | str) -> Path:
        """Serialize compactly as gzipped uint16 keys + float16 log-probabilities."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wb", compresslevel=6) as f:
            f.write(struct.pack("<II", self.order, self.vocab_with_eos))
            f.write(np.asarray(self.unigram_lp, dtype=np.float32).tobytes())
            for lvl in range(self.order - 1):
                n = lvl + 2
                d_lp = self.ngram_lp[lvl]
                cnt = len(d_lp)
                f.write(struct.pack("<I", cnt))
                if cnt > 0:
                    keys = np.asarray(list(d_lp.keys()), dtype=np.uint16).reshape(cnt, n)
                    vals = np.asarray(list(d_lp.values()), dtype=np.float16)
                    f.write(keys.tobytes())
                    f.write(vals.tobytes())

                d_bw = self.backoff_lw[lvl]
                bcnt = len(d_bw)
                f.write(struct.pack("<I", bcnt))
                if bcnt > 0:
                    bkeys = np.asarray(list(d_bw.keys()), dtype=np.uint16).reshape(bcnt, n - 1)
                    bvals = np.asarray(list(d_bw.values()), dtype=np.float16)
                    f.write(bkeys.tobytes())
                    f.write(bvals.tobytes())
        return p

    @classmethod
    def load(cls, path: Path | str) -> "SubwordNgramLM":
        p = Path(path)
        with gzip.open(p, "rb") as f:
            order, vocab_with_eos = struct.unpack("<II", f.read(8))
            if vocab_with_eos < 3 or vocab_with_eos > 65535:
                raise ValueError(f"Unexpected LM vocab_with_eos size: {vocab_with_eos}")
            unigram_lp = np.frombuffer(f.read(vocab_with_eos * 4), dtype=np.float32).copy()
            ngram_lp: list[dict[tuple[int, ...], float]] = []
            backoff_lw: list[dict[tuple[int, ...], float]] = []
            for lvl in range(order - 1):
                n = lvl + 2
                cnt = struct.unpack("<I", f.read(4))[0]
                d_lp: dict[tuple[int, ...], float] = {}
                if cnt > 0:
                    keys = np.frombuffer(f.read(cnt * n * 2), dtype=np.uint16).reshape(cnt, n)
                    vals = np.frombuffer(f.read(cnt * 2), dtype=np.float16).astype(np.float32)
                    d_lp = dict(zip(map(tuple, keys.tolist()), vals.tolist()))
                ngram_lp.append(d_lp)

                bcnt = struct.unpack("<I", f.read(4))[0]
                d_bw: dict[tuple[int, ...], float] = {}
                if bcnt > 0:
                    bkeys = np.frombuffer(f.read(bcnt * (n - 1) * 2), dtype=np.uint16).reshape(bcnt, n - 1)
                    bvals = np.frombuffer(f.read(bcnt * 2), dtype=np.float16).astype(np.float32)
                    d_bw = dict(zip(map(tuple, bkeys.tolist()), bvals.tolist()))
                backoff_lw.append(d_bw)
        return cls(
            order=order,
            vocab_size=vocab_with_eos - 1,
            unigram_lp=unigram_lp,
            ngram_lp=ngram_lp,
            backoff_lw=backoff_lw,
        )

    def score_next(self, context: tuple[int, ...], tok: int) -> float:
        """Return natural log-probability ln P(tok | context)."""
        max_ctx = self.order - 1
        if len(context) < max_ctx:
            ctx = (BOS_ID,) * (max_ctx - len(context)) + context
        else:
            ctx = context[-max_ctx:]

        bw_acc = 0.0
        for lvl in range(self.order - 2, -1, -1):
            n_ctx = lvl + 1
            sub_ctx = ctx[-n_ctx:]
            lp = self.ngram_lp[lvl].get(sub_ctx + (tok,))
            if lp is not None:
                return bw_acc + lp
            bw = self.backoff_lw[lvl].get(sub_ctx)
            if bw is not None:
                bw_acc += bw
        return bw_acc + float(self.unigram_lp[tok])


def _log_softmax_1d(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    y = x - m
    return y - float(np.log(np.sum(np.exp(y))))


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _infer_last_dim(sess: ort.InferenceSession, input_name: str, fallback: int) -> int:
    for inp in sess.get_inputs():
        if inp.name == input_name and inp.shape and isinstance(inp.shape[-1], int):
            return int(inp.shape[-1])
    return fallback


class RNNTDecoder:
    """Fast CPU ONNX Runtime RNN-T greedy & Modified Beam Search (+ optional LM & Zero-Encoder ILM)."""

    def __init__(
        self,
        dec_sess: ort.InferenceSession,
        jnt_sess: ort.InferenceSession,
        sp: spm.SentencePieceProcessor,
        pred_dim: int | None = None,
        lm: SubwordNgramLM | None = None,
    ) -> None:
        self.dec_sess = dec_sess
        self.jnt_sess = jnt_sess
        self.sp = sp
        self.pred_dim = pred_dim if pred_dim is not None else _infer_last_dim(dec_sess, "h_in", 384)
        self.joint_dim = _infer_last_dim(jnt_sess, "enc_frame", self.pred_dim)
        self.lm = lm
        self.eos_id = lm.eos_id if lm is not None else int(sp.get_piece_size())
        self._zero_enc = np.zeros((1, self.joint_dim), dtype=np.float32)

        h0 = np.zeros((1, 1, self.pred_dim), dtype=np.float32)
        c0 = np.zeros((1, 1, self.pred_dim), dtype=np.float32)
        tok0 = np.zeros((1, 1), dtype=np.int64)
        self._sos_pred_p, self._sos_h, self._sos_c = self.dec_sess.run(None, {"tok": tok0, "h_in": h0, "c_in": c0})

    def decode_greedy(self, enc_proj: np.ndarray, T_b: int, max_sym_per_frame: int = 5) -> str:
        pred_p, h, c = self._sos_pred_p, self._sos_h, self._sos_c
        tok = np.zeros((1, 1), dtype=np.int64)
        hyps: list[int] = []
        for t in range(T_b):
            e_t = enc_proj[:, t, :]
            emitted = 0
            while emitted < max_sym_per_frame:
                logits = self.jnt_sess.run(None, {"enc_frame": e_t, "pred_step": pred_p})[0]
                k = int(np.argmax(logits[0]))
                if k == 0:
                    break
                hyps.append(k)
                emitted += 1
                tok[0, 0] = k
                pred_p, h, c = self.dec_sess.run(None, {"tok": tok, "h_in": h, "c_in": c})
        return self.sp.decode(hyps).strip()

    def decode_beam(
        self,
        enc_proj: np.ndarray,
        T_b: int,
        beam_size: int = 4,
        lm_weight: float = 0.20,
        ilm_weight: float = 0.15,
        tok_bonus: float = 0.0,
        max_sym_per_frame: int = 3,
        fast_blank_thresh: float = 0.98,
        prune_margin: float = 8.0,
    ) -> str:
        """Frame-synchronous RNN-T Modified Beam Search with prefix merging, LM shallow fusion, and ILM subtraction."""
        use_lm = (self.lm is not None) and (lm_weight != 0.0)
        use_ilm = ilm_weight != 0.0
        blank_log_thresh = math.log(fast_blank_thresh) if fast_blank_thresh > 0.0 else 1.0

        state_cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {
            (): (self._sos_pred_p, self._sos_h, self._sos_c)
        }
        ilm_cache: dict[tuple[int, ...], np.ndarray] = {}

        def _get_state(ys: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            st = state_cache.get(ys)
            if st is not None:
                return st
            _, parent_h, parent_c = _get_state(ys[:-1])
            tok_arr = np.array([[ys[-1]]], dtype=np.int64)
            st = tuple(self.dec_sess.run(None, {"tok": tok_arr, "h_in": parent_h, "c_in": parent_c}))
            state_cache[ys] = st  # type: ignore[assignment]
            return st  # type: ignore[return-value]

        def _get_ilm_lp(ys: tuple[int, ...], pred_p: np.ndarray) -> np.ndarray:
            lp = ilm_cache.get(ys)
            if lp is not None:
                return lp
            logits = self.jnt_sess.run(None, {"enc_frame": self._zero_enc, "pred_step": pred_p})[0][0]
            nb_lp = _log_softmax_1d(logits[1:])
            ilm_cache[ys] = nb_lp
            return nb_lp

        B: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, 0.0)}
        expand_k = max(beam_size, 4)

        for t in range(T_b):
            e_t = enc_proj[:, t, :]
            A: dict[tuple[int, ...], tuple[float, float]] = {}
            frontier: dict[tuple[int, ...], tuple[float, float]] = B

            for sym_step in range(max_sym_per_frame + 1):
                if not frontier:
                    break
                next_frontier: dict[tuple[int, ...], tuple[float, float]] = {}
                items = sorted(frontier.items(), key=lambda kv: kv[1][0] + kv[1][1], reverse=True)[:beam_size]

                for ys, (ac_s, aux_s) in items:
                    pred_p, _, _ = _get_state(ys)
                    logits = self.jnt_sess.run(None, {"enc_frame": e_t, "pred_step": pred_p})[0][0]
                    logp = _log_softmax_1d(logits)

                    blk_ac = ac_s + float(logp[0])
                    if ys in A:
                        old_ac, old_aux = A[ys]
                        A[ys] = (_logaddexp(old_ac, blk_ac), old_aux)
                    else:
                        A[ys] = (blk_ac, aux_s)

                    if sym_step == max_sym_per_frame or float(logp[0]) >= blank_log_thresh:
                        continue

                    nb_logp = logp[1:]
                    top_idx = np.argpartition(nb_logp, -expand_k)[-expand_k:]
                    ilm_lp = _get_ilm_lp(ys, pred_p) if use_ilm else None

                    for idx0 in top_idx:
                        k = int(idx0) + 1
                        new_ys = ys + (k,)
                        new_ac = ac_s + float(logp[k])
                        delta_aux = tok_bonus
                        if use_lm and self.lm is not None:
                            delta_aux += lm_weight * self.lm.score_next(ys, k)
                        if use_ilm and ilm_lp is not None:
                            delta_aux -= ilm_weight * float(ilm_lp[idx0])
                        new_aux = aux_s + delta_aux

                        if new_ys in next_frontier:
                            o_ac, o_aux = next_frontier[new_ys]
                            next_frontier[new_ys] = (_logaddexp(o_ac, new_ac), o_aux)
                        else:
                            next_frontier[new_ys] = (new_ac, new_aux)

                if next_frontier:
                    best_a = max(v[0] + v[1] for v in A.values()) if A else -math.inf
                    cand = sorted(next_frontier.items(), key=lambda kv: kv[1][0] + kv[1][1], reverse=True)[:beam_size]
                    frontier = {ys: sc for ys, sc in cand if (sc[0] + sc[1]) >= best_a - prune_margin}
                else:
                    frontier = {}

            B = dict(sorted(A.items(), key=lambda kv: kv[1][0] + kv[1][1], reverse=True)[:beam_size])

        best_ys: tuple[int, ...] = ()
        best_sc = -math.inf
        for ys, (ac_s, aux_s) in B.items():
            sc = ac_s + aux_s
            if use_lm and self.lm is not None:
                sc += lm_weight * self.lm.score_next(ys, self.eos_id)
            if sc > best_sc:
                best_sc = sc
                best_ys = ys
        return self.sp.decode(list(best_ys)).strip()
