"""Evaluation metrics & 10,000-resample paired cluster bootstrap for bemtevi v2.

Computes:
- Normalized Lowercase WER & CER (`normalize_ptbr_eval`, 100% apples-to-apples with bemtevi v1.0)
- True-Case Punctuated WER & CER (`normalize_ptbr_truecase`)
- Punctuation F1 for {'.', ',', '?', '!'} (word-aligned slot evaluation + per-mark breakdown)
- Case Accuracy (exact case match on aligned lowercase-matched words)
- 10,000-resample cluster-level paired bootstrap (clustered by normalized reference text)
"""

from __future__ import annotations

import difflib
import re

import jiwer
import numpy as np
import sentencepiece as spm
import torch

from bemtevi.v2.text_norm import normalize_ptbr_eval, normalize_ptbr_truecase

PUNCT_MARKS = (".", ",", "?", "!")
_TRAIL_PUNCT_RE = re.compile(r"([.,?!]+)$")
_STRIP_PUNCT_RE = re.compile(r"[.,?!:;%\-]+")


def ctc_greedy_decode(
    logits: torch.Tensor,
    enc_lens: torch.Tensor,
    sp: spm.SentencePieceProcessor,
    blank_id: int = 0,
) -> list[str]:
    preds = logits.argmax(dim=-1).cpu().tolist()
    lens = enc_lens.cpu().tolist()
    texts: list[str] = []
    for seq, L in zip(preds, lens):
        collapsed: list[int] = []
        prev = -1
        for tok in seq[:L]:
            if tok != prev:
                if tok != blank_id:
                    collapsed.append(tok)
                prev = tok
        texts.append(sp.decode(collapsed).strip())
    return texts


def _extract_word_punct_case(text_tc: str) -> list[tuple[str, str, str]]:
    """Split true-case text into (lower_word, raw_word_no_punct, trailing_punct_in_set)."""
    out: list[tuple[str, str, str]] = []
    for tok in text_tc.split():
        m = _TRAIL_PUNCT_RE.search(tok)
        p = ""
        if m:
            for ch in m.group(1):
                if ch in PUNCT_MARKS:
                    p = ch
                    break
        w_raw = _STRIP_PUNCT_RE.sub("", tok)
        w_low = w_raw.lower()
        if w_low:
            out.append((w_low, w_raw, p))
        elif p and out:
            # Attach stray punctuation to previous word
            lw, rw, prev_p = out[-1]
            if not prev_p:
                out[-1] = (lw, rw, p)
    return out


def compute_v2_utterance_stats(
    refs_raw: list[str],
    hyps_raw: list[str],
    ctc_losses: list[float] | None = None,
    target_lens: list[int] | None = None,
) -> tuple[dict, list[dict]]:
    """Compute apples-to-apples normalized WER/CER, true-case WER/CER, Punct F1, and Case Acc."""
    n = len(refs_raw)
    assert len(hyps_raw) == n
    if ctc_losses is None:
        ctc_losses = [0.0] * n
    if target_lens is None:
        target_lens = [1] * n

    utt_stats: list[dict] = []
    tot_we, tot_w = 0, 0
    tot_ce, tot_c = 0, 0
    tot_tc_we, tot_tc_w = 0, 0
    tot_tc_ce, tot_tc_c = 0, 0
    tot_loss_sum, tot_toks = 0.0, 0

    p_tp = {m: 0 for m in PUNCT_MARKS}
    p_fp = {m: 0 for m in PUNCT_MARKS}
    p_fn = {m: 0 for m in PUNCT_MARKS}
    case_hits = 0
    case_total = 0

    for i in range(n):
        ref_eval = normalize_ptbr_eval(refs_raw[i])
        hyp_eval = normalize_ptbr_eval(hyps_raw[i])
        ref_tc = normalize_ptbr_truecase(refs_raw[i])
        hyp_tc = normalize_ptbr_truecase(hyps_raw[i])

        # Normalized lowercase WER / CER
        if ref_eval:
            mw = jiwer.process_words(ref_eval, hyp_eval)
            we = int(mw.substitutions + mw.deletions + mw.insertions)
            nw = int(mw.hits + mw.substitutions + mw.deletions)
            mc = jiwer.process_characters(ref_eval, hyp_eval)
            ce = int(mc.substitutions + mc.deletions + mc.insertions)
            nc = int(mc.hits + mc.substitutions + mc.deletions)
        else:
            we, nw, ce, nc = len(hyp_eval.split()), 0, len(hyp_eval), 0

        # True-case punctuated WER / CER
        if ref_tc:
            tmw = jiwer.process_words(ref_tc, hyp_tc)
            twe = int(tmw.substitutions + tmw.deletions + tmw.insertions)
            tnw = int(tmw.hits + tmw.substitutions + tmw.deletions)
            tmc = jiwer.process_characters(ref_tc, hyp_tc)
            tce = int(tmc.substitutions + tmc.deletions + tmc.insertions)
            tnc = int(tmc.hits + tmc.substitutions + tmc.deletions)
        else:
            twe, tnw, tce, tnc = len(hyp_tc.split()), 0, len(hyp_tc), 0

        # Word-aligned Punctuation F1 & Case Accuracy
        r_toks = _extract_word_punct_case(ref_tc)
        h_toks = _extract_word_punct_case(hyp_tc)
        r_low = [x[0] for x in r_toks]
        h_low = [x[0] for x in h_toks]
        sm = difflib.SequenceMatcher(a=r_low, b=h_low, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for ri, hi in zip(range(i1, i2), range(j1, j2)):
                    _, rw, rp = r_toks[ri]
                    _, hw, hp = h_toks[hi]
                    if any(ch.isalpha() for ch in rw):
                        case_total += 1
                        if rw == hw:
                            case_hits += 1
                    if rp == hp:
                        if rp in p_tp:
                            p_tp[rp] += 1
                    else:
                        if rp in p_fn:
                            p_fn[rp] += 1
                        if hp in p_fp:
                            p_fp[hp] += 1
            elif tag == "delete":
                for ri in range(i1, i2):
                    rp = r_toks[ri][2]
                    if rp in p_fn:
                        p_fn[rp] += 1
            elif tag == "insert":
                for hi in range(j1, j2):
                    hp = h_toks[hi][2]
                    if hp in p_fp:
                        p_fp[hp] += 1
            elif tag == "replace":
                # Count ref marks as FN and hyp marks as FP (conservatively penalizing wrong words)
                for ri in range(i1, i2):
                    rp = r_toks[ri][2]
                    if rp in p_fn:
                        p_fn[rp] += 1
                for hi in range(j1, j2):
                    hp = h_toks[hi][2]
                    if hp in p_fp:
                        p_fp[hp] += 1

        tot_we += we
        tot_w += nw
        tot_ce += ce
        tot_c += nc
        tot_tc_we += twe
        tot_tc_w += tnw
        tot_tc_ce += tce
        tot_tc_c += tnc
        ul = max(1, int(target_lens[i]))
        tot_loss_sum += float(ctc_losses[i]) * ul
        tot_toks += ul

        utt_stats.append({
            "idx": i,
            "ref_norm": ref_eval,
            "hyp_norm": hyp_eval,
            "ref_tc": ref_tc,
            "hyp_tc": hyp_tc,
            "w_edits": we,
            "words": nw,
            "c_edits": ce,
            "chars": nc,
            "tc_w_edits": twe,
            "tc_words": tnw,
            "tc_c_edits": tce,
            "tc_chars": tnc,
            "ctc_loss": float(ctc_losses[i]),
            "target_len": ul,
        })

    # Micro-F1 and per-mark F1 over {'.', ',', '?', '!'}
    tp_all = sum(p_tp.values())
    fp_all = sum(p_fp.values())
    fn_all = sum(p_fn.values())
    prec_all = tp_all / max(1, tp_all + fp_all)
    rec_all = tp_all / max(1, tp_all + fn_all)
    f1_all = (2.0 * prec_all * rec_all / max(1e-12, prec_all + rec_all)) if (tp_all > 0) else 0.0

    per_mark_f1 = {}
    for m in PUNCT_MARKS:
        tp, fp, fn = p_tp[m], p_fp[m], p_fn[m]
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        f1 = (2.0 * pr * rc / max(1e-12, pr + rc)) if (tp > 0) else 0.0
        per_mark_f1[m] = {"tp": tp, "fp": fp, "fn": fn, "f1_pct": round(100.0 * f1, 2)}

    summary = {
        "n_clips": n,
        "n_unique_refs": len({u["ref_norm"] for u in utt_stats}),
        "norm_wer_pct": round(100.0 * tot_we / max(1, tot_w), 2),
        "norm_cer_pct": round(100.0 * tot_ce / max(1, tot_c), 2),
        "tc_wer_pct": round(100.0 * tot_tc_we / max(1, tot_tc_w), 2),
        "tc_cer_pct": round(100.0 * tot_tc_ce / max(1, tot_tc_c), 2),
        "punct_f1_pct": round(100.0 * f1_all, 2),
        "punct_prec_pct": round(100.0 * prec_all, 2),
        "punct_rec_pct": round(100.0 * rec_all, 2),
        "punct_per_mark": per_mark_f1,
        "case_acc_pct": round(100.0 * case_hits / max(1, case_total), 2),
        "case_matched_words": case_total,
        "ctc_loss": round(tot_loss_sum / max(1, tot_toks), 4),
    }
    return summary, utt_stats


def paired_cluster_bootstrap_v2(
    utts_a: list[dict],
    utts_b: list[dict],
    metric: str = "wer",
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict:
    """10,000-resample paired cluster bootstrap for metric(B) - metric(A) (negative = B improves over A)."""
    assert len(utts_a) == len(utts_b)
    clusters: dict[str, list[int]] = {}
    for i, u in enumerate(utts_a):
        assert u["ref_norm"] == utts_b[i]["ref_norm"], f"Misaligned ref at idx {i}"
        clusters.setdefault(u["ref_norm"], []).append(i)

    key_map = {
        "wer": ("w_edits", "words", 100.0),
        "cer": ("c_edits", "chars", 100.0),
        "tc_wer": ("tc_w_edits", "tc_words", 100.0),
        "tc_cer": ("tc_c_edits", "tc_chars", 100.0),
    }
    assert metric in key_map, f"Unsupported metric: {metric}"
    num_k, den_k, scale = key_map[metric]

    c_na, c_nb, c_d = [], [], []
    for idxs in clusters.values():
        c_na.append(sum(utts_a[i][num_k] for i in idxs))
        c_nb.append(sum(utts_b[i][num_k] for i in idxs))
        c_d.append(sum(utts_a[i][den_k] for i in idxs))

    na = np.array(c_na, dtype=np.float64)
    nb = np.array(c_nb, dtype=np.float64)
    d = np.array(c_d, dtype=np.float64)
    n_c = len(d)

    val_a = scale * na.sum() / max(1.0, d.sum())
    val_b = scale * nb.sum() / max(1.0, d.sum())
    obs_diff = val_b - val_a

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    sum_d = np.maximum(1.0, d[idx].sum(axis=1))
    boot_diffs = scale * (nb[idx].sum(axis=1) - na[idx].sum(axis=1)) / sum_d

    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    p_pos = float(np.mean(boot_diffs >= 0.0))
    p_neg = float(np.mean(boot_diffs <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))

    return {
        "metric": metric,
        "n_clusters": n_c,
        "val_a": round(float(val_a), 3),
        "val_b": round(float(val_b), 3),
        "diff_b_minus_a": round(float(obs_diff), 3),
        "ci95_lo": round(float(ci_lo), 3),
        "ci95_hi": round(float(ci_hi), 3),
        "p_value_two_sided": round(float(p_two), 4),
        "significant_at_0.05": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }
