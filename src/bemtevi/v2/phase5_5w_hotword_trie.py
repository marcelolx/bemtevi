"""Track 5W.2 Arm A: Zero-Drift Rollback-Safe Subword Prefix Trie Contextual Biasing.

Integrates cleanly into `bemtevi v2.0.1` (`mckp75` `43.35 MiB` + `5.13 MiB` 4-gram LM, `+0 B` neural weights):
  - Encodes a realistic session/domain hotword lexicon (`M = 50, 200, 500` terms) into SentencePiece
    subword token sequences (`ptbr_truecase_1536.model`, all starting at a word boundary `▁`).
  - During RNN-T Modified Beam Search (`beam=4` or `beam=8`), each beam hypothesis tracks its
    active `(trie_node, pending_bonus)` state:
      * Entering / advancing along a trie prefix adds temporary lookahead credit `+bias_weight`
        per matched subword so rare/OOV proper-noun subwords survive beam pruning.
      * Word-Boundary Commitment: When a terminal hotword node is followed by a word-boundary token
        (starts with `▁`, punctuation `. , ? ! : ; - )`, or EOS), `pending_bonus` is permanently
        committed!
      * Exact Failure Rollback: Whenever a partial prefix fails to complete (token is not a child
        of `trie_node`, or non-terminal at EOS), 100% of `pending_bonus` is immediately subtracted
        (`-pending_bonus`) and the state resets to root (or checks if the token starts a fresh hotword).
  - Mathematical Zero-Drift Invariant:
      1. Empty lexicon (`M = 0`): bit-exact `0.0` score delta (`0` output diffs vs baseline).
      2. Any output hypothesis containing ZERO complete word-boundary-aligned hotwords receives
         EXACTLY `0.0000` net trie bonus at EOS!
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import sentencepiece as spm

from bemtevi.lm import RNNTDecoder, _log_softmax_1d, _logaddexp

WORD_BOUNDARY_PUNCT = frozenset(".,?!:;-)\"'")


@dataclass
class _TrieNode:
    children: dict[int, int] = field(default_factory=dict)
    depth: int = 0
    is_terminal: bool = False
    terminal_bonus: float = 0.0


class SubwordHotwordTrie:
    """Word-boundary-verified rollback-safe subword prefix trie for RNN-T beam search."""

    def __init__(
        self,
        sp: spm.SentencePieceProcessor,
        hotwords: list[str],
        bias_weight: float = 1.5,
        min_subword_len: int = 2,
        max_phrase_bonus: float = 12.0,
    ) -> None:
        self.sp = sp
        self.bias_weight = float(bias_weight)
        self.min_subword_len = int(min_subword_len)
        self.max_phrase_bonus = float(max_phrase_bonus)

        vocab_size = int(sp.get_piece_size())
        self.word_boundary_tokens: frozenset[int] = frozenset(
            tid
            for tid in range(1, vocab_size)
            if sp.id_to_piece(tid).startswith("\u2581") or (sp.id_to_piece(tid) in WORD_BOUNDARY_PUNCT)
        )

        self.nodes: list[_TrieNode] = [_TrieNode(depth=0)]
        self.n_terms_input = len(hotwords)
        self.n_terms_inserted = 0
        self.n_terms_skipped_short = 0

        seen_seqs: set[tuple[int, ...]] = set()
        for raw_hw in hotwords:
            hw = raw_hw.strip()
            if not hw:
                continue
            ids = tuple(int(i) for i in sp.encode(hw, out_type=int) if int(i) > 0)
            if len(ids) < self.min_subword_len:
                self.n_terms_skipped_short += 1
                continue
            if ids in seen_seqs:
                continue
            seen_seqs.add(ids)
            self._insert(ids)
            self.n_terms_inserted += 1

        self.empty = (self.n_terms_inserted == 0) or (self.bias_weight == 0.0)

    def _insert(self, seq: tuple[int, ...]) -> None:
        cur = 0
        for step_idx, tok in enumerate(seq, start=1):
            nxt = self.nodes[cur].children.get(tok)
            if nxt is None:
                nxt = len(self.nodes)
                self.nodes[cur].children[tok] = nxt
                self.nodes.append(_TrieNode(depth=step_idx))
            cur = nxt
        self.nodes[cur].is_terminal = True
        self.nodes[cur].terminal_bonus = min(self.max_phrase_bonus, self.bias_weight * float(len(seq)))

    def step(self, node_id: int, pending: float, tok: int) -> tuple[int, float, float]:
        """Advance trie state by one emitted token `tok`.

        Returns:
            (next_node_id, next_pending_bonus, score_delta)
        Invariant:
            Committed bonus + pending_bonus == cumulative score_delta over the sequence.
            Whenever a branch fails without a word-boundary-confirmed terminal match,
            score_delta subtracts `-pending`, driving net bonus for that failed attempt to 0.0!
        """
        if self.empty:
            return 0, 0.0, 0.0

        node = self.nodes[node_id]

        # 1. Continue matching along current trie branch if child exists
        nxt = node.children.get(tok)
        if nxt is not None:
            new_pending = min(self.max_phrase_bonus, self.bias_weight * float(self.nodes[nxt].depth))
            delta = new_pending - pending
            return nxt, new_pending, delta

        # 2. Current branch ended: either COMMIT (if at terminal AND tok is a word boundary) or ROLLBACK!
        if node.is_terminal and (tok in self.word_boundary_tokens):
            # Permanently commit `pending` (already included in hypothesis aux score!)
            delta_exit = 0.0
        else:
            # Exact failure rollback: remove 100% of uncommitted prefix credit!
            delta_exit = -pending

        # 3. Check if `tok` immediately starts a new hotword from root (only possible for word-initial tokens)
        root_nxt = self.nodes[0].children.get(tok)
        if root_nxt is not None:
            new_pending = min(self.max_phrase_bonus, self.bias_weight)
            return root_nxt, new_pending, delta_exit + new_pending
        return 0, 0.0, delta_exit

    def finalize_eos(self, node_id: int, pending: float) -> float:
        """Finalize score at end-of-utterance (EOS acts as a word boundary!).

        If `node_id` is a terminal hotword node, keep `pending` (`delta = 0.0`).
        Otherwise, roll back `-pending` so partial prefixes at EOS get EXACTLY 0.0 bonus!
        """
        if self.empty or node_id == 0:
            return 0.0
        if self.nodes[node_id].is_terminal:
            return 0.0
        return -pending

    def candidate_children(self, node_id: int) -> dict[int, int]:
        """Return active child tokens at `node_id` (and root children if at terminal word boundary)."""
        if self.empty:
            return {}
        return self.nodes[node_id].children


def decode_beam_with_trie(
    decoder: RNNTDecoder,
    enc_proj: np.ndarray,
    T_b: int,
    trie: SubwordHotwordTrie | None = None,
    beam_size: int = 4,
    lm_weight: float = 0.15,
    ilm_weight: float = 0.10,
    tok_bonus: float = 0.0,
    max_sym_per_frame: int = 3,
    fast_blank_thresh: float = 0.98,
    prune_margin: float = 8.0,
    trie_acoustic_margin: float = 5.5,
) -> str:
    """Exact RNN-T Modified Beam Search with optional Rollback-Safe Subword Prefix Trie.

    When `trie is None` or `trie.empty`: executes bit-for-bit identical transitions and scoring
    to `RNNTDecoder.decode_beam`!
    When `trie` is active:
      - Tracks `(trie_node, pending_bonus)` per beam prefix `ys` (uniquely determined by `ys`!).
      - For active non-root trie nodes (`node_id > 0`), considers trie children whose acoustic
        log-prob is within `trie_acoustic_margin` of the best non-blank token so rare subwords
        can enter the beam without allowing acoustically impossible hallucinations.
      - Rolls back 100% of uncommitted prefix credit on mismatch or non-terminal EOS.
    """
    use_lm = (decoder.lm is not None) and (lm_weight != 0.0)
    use_ilm = ilm_weight != 0.0
    use_trie = (trie is not None) and (not trie.empty)
    blank_log_thresh = math.log(fast_blank_thresh) if fast_blank_thresh > 0.0 else 1.0

    state_cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        (): (decoder._sos_pred_p, decoder._sos_h, decoder._sos_c)
    }
    ilm_cache: dict[tuple[int, ...], np.ndarray] = {}
    # Because trie transitions are deterministic given token history `ys`, store (node_id, pending) per ys
    trie_state: dict[tuple[int, ...], tuple[int, float]] = {(): (0, 0.0)}

    def _get_state(ys: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        st = state_cache.get(ys)
        if st is not None:
            return st
        _, parent_h, parent_c = _get_state(ys[:-1])
        tok_arr = np.array([[ys[-1]]], dtype=np.int64)
        st = tuple(decoder.dec_sess.run(None, {"tok": tok_arr, "h_in": parent_h, "c_in": parent_c}))
        state_cache[ys] = st  # type: ignore[assignment]
        return st  # type: ignore[return-value]

    def _get_ilm_lp(ys: tuple[int, ...], pred_p: np.ndarray) -> np.ndarray:
        lp = ilm_cache.get(ys)
        if lp is not None:
            return lp
        logits = decoder.jnt_sess.run(None, {"enc_frame": decoder._zero_enc, "pred_step": pred_p})[0][0]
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
                logits = decoder.jnt_sess.run(None, {"enc_frame": e_t, "pred_step": pred_p})[0][0]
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
                cand_toks = [int(idx0) + 1 for idx0 in top_idx]

                # Add acoustically plausible trie children (only when active inside a trie prefix,
                # or root-starting subwords within strict acoustic margin so rare OOV subwords can enter beam)
                if use_trie and trie is not None:
                    cur_node, cur_pend = trie_state[ys]
                    max_nb = float(np.max(nb_logp))
                    ac_floor = max_nb - trie_acoustic_margin
                    cand_set = set(cand_toks)
                    # Active branch children (high priority for completing a started hotword)
                    if cur_node > 0:
                        for ctok in trie.nodes[cur_node].children:
                            if ctok not in cand_set and float(logp[ctok]) >= ac_floor:
                                cand_toks.append(ctok)
                                cand_set.add(ctok)
                    # Root children only if acoustically strong (tighter margin: top acoustic neighborhood)
                    root_floor = max_nb - min(trie_acoustic_margin, 3.5)
                    for rtok in trie.nodes[0].children:
                        if rtok not in cand_set and float(logp[rtok]) >= root_floor:
                            cand_toks.append(rtok)
                            cand_set.add(rtok)
                else:
                    cur_node, cur_pend = 0, 0.0

                ilm_lp = _get_ilm_lp(ys, pred_p) if use_ilm else None

                for k in cand_toks:
                    idx0 = k - 1
                    new_ys = ys + (k,)
                    new_ac = ac_s + float(logp[k])
                    delta_aux = tok_bonus
                    if use_lm and decoder.lm is not None:
                        delta_aux += lm_weight * decoder.lm.score_next(ys, k)
                    if use_ilm and ilm_lp is not None:
                        delta_aux -= ilm_weight * float(ilm_lp[idx0])
                    if use_trie and trie is not None:
                        nxt_node, nxt_pend, d_trie = trie.step(cur_node, cur_pend, k)
                        delta_aux += d_trie
                        if new_ys not in trie_state:
                            trie_state[new_ys] = (nxt_node, nxt_pend)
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
        if use_lm and decoder.lm is not None:
            sc += lm_weight * decoder.lm.score_next(ys, decoder.eos_id)
        if use_trie and trie is not None:
            nd, pd = trie_state[ys]
            sc += trie.finalize_eos(nd, pd)
        if sc > best_sc:
            best_sc = sc
            best_ys = ys
    return decoder.sp.decode(list(best_ys)).strip()
