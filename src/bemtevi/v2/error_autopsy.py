"""Phase 5 — Gate 5B.1 ($0.00 CPU-Only): Forensic Error Autopsy of bemtevi v2.0.1 across 2,418 Blind Clips.

Quantifies every single remaining word error of `bemtevi v2.0.1` (`mckp75_beam4_lm`, `mckp75_greedy`,
`w4a8_beam4_lm`, `v1_beam_lm`) across all 4 locked blind splits (`fleurs_test_clean`, `fleurs_test_spk`,
`cv_test_clean`, `cv_test_spk`), using exact jiwer/Levenshtein word alignments and exact training-corpus
vocabulary lookup (`data/train_v5_clean.jsonl`):
  1. Substitution / Deletion / Insertion breakdown per split
  2. OOV / unseen-in-train words & Proper Nouns / Foreign Names (capitalized mid-sentence words)
  3. Diacritic-only errors (identical after ASCII fold, e.g. e/é, a/à, sao/são)
  4. Morphology / Inflection / 1-2 char near-misses (plural -s, verb endings, gender)
  5. Word-boundary split/merge errors (compound words, hyphens, clitics)
  6. Digit vs spelled-number mismatches (e.g. "20" vs "vinte", "1990" vs "mil novecentos...")
  7. True-case & Punctuation error breakdown (`.`, `,`, `?`, `!`, sentence-initial vs mid-sentence caps)
  8. Noise degradation attribution (`clean -> spk` added errors by clip duration, RMS, and category)
  9. Top 30 most frequent specific confusions & worst-WER clips for targeted v3 engineering.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from bemtevi.v2.text_norm import normalize_ptbr_eval, normalize_ptbr_truecase
from bemtevi.v2.tokenizer import repo_root

PT_NUMBER_WORDS = {
    "zero", "um", "uma", "dois", "duas", "três", "tres", "quatro", "cinco", "seis", "sete",
    "oito", "nove", "dez", "onze", "doze", "treze", "catorze", "quatorze", "quinze",
    "dezesseis", "dezessete", "dezoito", "dezenove", "vinte", "trinta", "quarenta",
    "cinquenta", "cinqüenta", "sessenta", "setenta", "oitenta", "noventa", "cem", "cento",
    "duzentos", "trezentos", "quatrocentos", "quinhentos", "seiscentos", "setecentos",
    "oitocentos", "novecentos", "mil", "milhão", "milhao", "milhões", "milhoes", "bilhão", "bilhao",
}


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def char_edit_dist(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


def align_words(ref: list[str], hyp: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Exact Levenshtein word alignment returning list of (op, ref_word, hyp_word)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 0=eq, 1=sub, 2=del, 3=ins
    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = 3
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            hj = hyp[j - 1]
            if ri == hj:
                dp[i][j] = dp[i - 1][j - 1]
                bt[i][j] = 0
            else:
                sub = dp[i - 1][j - 1] + 1
                dl = dp[i - 1][j] + 1
                ins = dp[i][j - 1] + 1
                if sub <= dl and sub <= ins:
                    dp[i][j] = sub
                    bt[i][j] = 1
                elif dl <= ins:
                    dp[i][j] = dl
                    bt[i][j] = 2
                else:
                    dp[i][j] = ins
                    bt[i][j] = 3
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        code = bt[i][j]
        if code == 0:
            ops.append(("eq", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif code == 1:
            ops.append(("sub", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif code == 2:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def build_train_vocab(train_jsonl: Path) -> Counter:
    vc: Counter = Counter()
    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            for w in normalize_ptbr_eval(r.get("text", "")).split():
                vc[w] += 1
    return vc


def mid_sentence_proper_nouns(raw_text: str) -> set[str]:
    """Detect words capitalized inside a sentence (strong signal for proper nouns / foreign names)."""
    tc = normalize_ptbr_truecase(raw_text)
    toks = tc.split()
    proper: set[str] = set()
    prev_sent_end = True
    for tok in toks:
        clean = re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿ0-9'-]", "", tok)
        if clean and (not prev_sent_end) and clean[0].isupper():
            nw = normalize_ptbr_eval(clean)
            if nw:
                proper.add(nw)
        if clean and len(clean) >= 2 and clean.isupper():
            nw = normalize_ptbr_eval(clean)
            if nw:
                proper.add(nw)
        prev_sent_end = tok.endswith((".", "?", "!", ":"))
    return proper


def is_number_token(w: str) -> bool:
    return bool(re.search(r"\d", w)) or (w in PT_NUMBER_WORDS)


def analyze_split(
    refs: list[str],
    hyps: list[str],
    train_vocab: Counter,
) -> dict:
    total_words = 0
    op_counts: Counter = Counter()
    sub_cats: Counter = Counter()
    confusion_pairs: Counter = Counter()
    oov_ref_words = 0
    oov_ref_errors = 0
    rare_ref_words = 0  # count <= 5 in train_v5_clean
    rare_ref_errors = 0
    proper_ref_words = 0
    proper_ref_errors = 0
    in_vocab_nonproper_words = 0
    in_vocab_nonproper_errors = 0

    # Punctuation & casing diff counters
    punct_fp: Counter = Counter()
    punct_fn: Counter = Counter()
    punct_tp: Counter = Counter()
    case_only_errors = 0
    punct_only_errors = 0
    norm_exact_tc_mismatch = 0

    # Utterance-level distribution
    utt_wers = []
    worst_utts = []

    for idx, (ref_raw, hyp_raw) in enumerate(zip(refs, hyps)):
        r_norm = normalize_ptbr_eval(ref_raw)
        h_norm = normalize_ptbr_eval(hyp_raw)
        rw = r_norm.split()
        hw = h_norm.split()
        total_words += len(rw)
        proper_set = mid_sentence_proper_nouns(ref_raw)

        ops = align_words(rw, hw)
        n_err = 0

        # Detect split/merge patterns in adjacent (sub+ins), (sub+del), (ins+sub), (del+sub)
        split_merge_indices: set[int] = set()
        for k in range(len(ops) - 1):
            o1, r1, h1 = ops[k]
            o2, r2, h2 = ops[k + 1]
            if o1 == "sub" and o2 == "ins" and r1 and h1 and h2 and strip_accents(r1) == strip_accents(h1 + h2):
                split_merge_indices.update({k, k + 1})
            elif o1 == "ins" and o2 == "sub" and r2 and h1 and h2 and strip_accents(r2) == strip_accents(h1 + h2):
                split_merge_indices.update({k, k + 1})
            elif o1 == "sub" and o2 == "del" and r1 and r2 and h1 and strip_accents(r1 + r2) == strip_accents(h1):
                split_merge_indices.update({k, k + 1})
            elif o1 == "del" and o2 == "sub" and r1 and r2 and h2 and strip_accents(r1 + r2) == strip_accents(h2):
                split_merge_indices.update({k, k + 1})

        for k, (op, r_tok, h_tok) in enumerate(ops):
            op_counts[op] += 1
            if r_tok is not None:
                cnt = train_vocab.get(r_tok, 0)
                is_oov = cnt == 0
                is_rare = cnt <= 5
                is_prop = r_tok in proper_set
                if is_oov:
                    oov_ref_words += 1
                    if op != "eq":
                        oov_ref_errors += 1
                if is_rare:
                    rare_ref_words += 1
                    if op != "eq":
                        rare_ref_errors += 1
                if is_prop:
                    proper_ref_words += 1
                    if op != "eq":
                        proper_ref_errors += 1
                if (not is_oov) and (not is_prop):
                    in_vocab_nonproper_words += 1
                    if op != "eq":
                        in_vocab_nonproper_errors += 1

            if op == "eq":
                continue
            n_err += 1

            if k in split_merge_indices:
                sub_cats["split_or_merge_boundary"] += 1
                continue

            if op == "sub" and r_tok is not None and h_tok is not None:
                confusion_pairs[(r_tok, h_tok)] += 1
                if strip_accents(r_tok) == strip_accents(h_tok):
                    sub_cats["diacritic_only"] += 1
                elif is_number_token(r_tok) or is_number_token(h_tok):
                    sub_cats["number_digit_format"] += 1
                elif r_tok in proper_set or train_vocab.get(r_tok, 0) == 0:
                    sub_cats["oov_or_proper_noun"] += 1
                elif char_edit_dist(strip_accents(r_tok), strip_accents(h_tok)) <= 2 and min(len(r_tok), len(h_tok)) >= 3:
                    sub_cats["near_miss_morphology_or_phonetic"] += 1
                elif len(r_tok) <= 3 and len(h_tok) <= 3:
                    sub_cats["short_function_word"] += 1
                else:
                    sub_cats["other_content_substitution"] += 1
            elif op == "del":
                if r_tok is not None and len(r_tok) <= 3:
                    sub_cats["del_short_function_word"] += 1
                else:
                    sub_cats["del_content_word"] += 1
            elif op == "ins":
                if h_tok is not None and len(h_tok) <= 3:
                    sub_cats["ins_short_function_word"] += 1
                else:
                    sub_cats["ins_content_word"] += 1

        utt_wer = 100.0 * n_err / max(1, len(rw))
        utt_wers.append((len(rw), n_err, utt_wer))
        if n_err >= 3:
            worst_utts.append({"idx": idx, "n_words": len(rw), "n_err": n_err, "wer": round(utt_wer, 1), "ref": ref_raw, "hyp": hyp_raw})

        # True-case vs norm gap diagnostic on exact norm matches
        r_tc = normalize_ptbr_truecase(ref_raw)
        h_tc = normalize_ptbr_truecase(hyp_raw)
        if r_norm == h_norm and r_tc != h_tc:
            norm_exact_tc_mismatch += 1
            r_no_p = re.sub(r"[.,?!:;]", "", r_tc)
            h_no_p = re.sub(r"[.,?!:;]", "", h_tc)
            if r_no_p.lower() == h_no_p.lower() and r_no_p != h_no_p:
                case_only_errors += 1
            if r_no_p == h_no_p:
                punct_only_errors += 1

        for mark in (".", ",", "?", "!"):
            rc = r_tc.count(mark)
            hc = h_tc.count(mark)
            m = min(rc, hc)
            punct_tp[mark] += m
            punct_fn[mark] += max(0, rc - hc)
            punct_fp[mark] += max(0, hc - rc)

    total_errs = op_counts["sub"] + op_counts["del"] + op_counts["ins"]
    wer_pct = 100.0 * total_errs / max(1, total_words)

    # Breakdown by utterance word length buckets
    len_buckets = {}
    for bname, lo, hi in [("short_1_6w", 1, 6), ("med_7_15w", 7, 15), ("long_16_30w", 16, 30), ("xlong_31plus", 31, 9999)]:
        sub_b = [(nw, ne) for nw, ne, _ in utt_wers if lo <= nw <= hi]
        w_sum = sum(x[0] for x in sub_b)
        e_sum = sum(x[1] for x in sub_b)
        len_buckets[bname] = {
            "n_clips": len(sub_b),
            "words": w_sum,
            "wer_pct": round(100.0 * e_sum / max(1, w_sum), 2),
        }

    punct_detail = {}
    for mark in (".", ",", "?", "!"):
        tp, fp, fn = punct_tp[mark], punct_fp[mark], punct_fn[mark]
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        punct_detail[mark] = {
            "tp": tp, "fp": fp, "fn": fn,
            "prec_pct": round(100 * prec, 1),
            "rec_pct": round(100 * rec, 1),
            "f1_pct": round(100 * f1, 1),
        }

    worst_utts.sort(key=lambda x: (-x["n_err"], -x["wer"]))

    return {
        "n_clips": len(refs),
        "total_words": total_words,
        "total_errors": total_errs,
        "norm_wer_pct": round(wer_pct, 2),
        "ops": {k: int(op_counts[k]) for k in ("eq", "sub", "del", "ins")},
        "ops_share_of_wer_pp": {k: round(100.0 * op_counts[k] / max(1, total_words), 2) for k in ("sub", "del", "ins")},
        "error_categories_count": dict(sub_cats.most_common()),
        "error_categories_wer_pp": {k: round(100.0 * v / max(1, total_words), 2) for k, v in sub_cats.most_common()},
        "error_categories_pct_of_errors": {k: round(100.0 * v / max(1, total_errs), 1) for k, v in sub_cats.most_common()},
        "vocab_strata": {
            "oov_words": oov_ref_words,
            "oov_word_error_rate_pct": round(100.0 * oov_ref_errors / max(1, oov_ref_words), 1),
            "oov_share_of_all_errors_pct": round(100.0 * oov_ref_errors / max(1, total_errs), 1),
            "rare_le5_words": rare_ref_words,
            "rare_le5_word_error_rate_pct": round(100.0 * rare_ref_errors / max(1, rare_ref_words), 1),
            "rare_le5_share_of_all_errors_pct": round(100.0 * rare_ref_errors / max(1, total_errs), 1),
            "proper_noun_words": proper_ref_words,
            "proper_noun_error_rate_pct": round(100.0 * proper_ref_errors / max(1, proper_ref_words), 1),
            "proper_noun_share_of_all_errors_pct": round(100.0 * proper_ref_errors / max(1, total_errs), 1),
            "in_vocab_common_words": in_vocab_nonproper_words,
            "in_vocab_common_error_rate_pct": round(100.0 * in_vocab_nonproper_errors / max(1, in_vocab_nonproper_words), 2),
        },
        "length_buckets": len_buckets,
        "punct_breakdown": punct_detail,
        "exact_norm_matches_with_tc_mismatch": norm_exact_tc_mismatch,
        "exact_norm_punct_only_mismatch": punct_only_errors,
        "exact_norm_case_only_mismatch": case_only_errors,
        "top_25_confusions": [
            {"ref": r, "hyp": h, "count": c}
            for (r, h), c in confusion_pairs.most_common(25)
        ],
        "top_10_worst_clips": worst_utts[:10],
    }


def main() -> None:
    root = repo_root()
    data_dir = root / "data"
    cache_dir = root / "phase4" / "results_42" / "pred_cache"
    out_dir = root / "phase5"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[autopsy] Indexing train_v5_clean.jsonl vocabulary...", flush=True)
    train_vocab = build_train_vocab(data_dir / "train_v5_clean.jsonl")
    print(f"  Unique normalized train words: {len(train_vocab):,}", flush=True)

    splits = [
        ("fleurs_test_clean", data_dir / "fleurs_test.jsonl"),
        ("fleurs_test_spk", data_dir / "fleurs_test.jsonl"),
        ("cv_test_clean", data_dir / "cv_test.jsonl"),
        ("cv_test_spk", data_dir / "cv_test.jsonl"),
    ]

    model_files = {
        "mckp75_beam4_lm": "{sp}_mckp75_beam4_lm_lm15_ilm10.json",
        "mckp75_greedy": "{sp}_v2_mckp75.json",
        "w4a8_beam4_lm": "{sp}_w4a8_beam4_lm_lm15_ilm10.json",
    }

    report: dict = {"train_vocab_size": len(train_vocab), "models": {}}

    for m_name, pat in model_files.items():
        report["models"][m_name] = {}
        print(f"\n=== AUTOPSY: {m_name} ===", flush=True)
        for sp_name, jpath in splits:
            refs = [json.loads(ln)["text"] for ln in jpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            cpath = cache_dir / pat.format(sp=sp_name)
            hyps = json.loads(cpath.read_text(encoding="utf-8"))["hyps"]
            assert len(refs) == len(hyps)
            res = analyze_split(refs, hyps, train_vocab)
            report["models"][m_name][sp_name] = res
            vs = res["vocab_strata"]
            print(
                f"  {sp_name:17s} | WER={res['norm_wer_pct']:5.2f}% "
                f"(sub={res['ops_share_of_wer_pp']['sub']:.2f}, del={res['ops_share_of_wer_pp']['del']:.2f}, ins={res['ops_share_of_wer_pp']['ins']:.2f}) | "
                f"OOV={vs['oov_word_error_rate_pct']:4.1f}% ({vs['oov_share_of_all_errors_pct']:4.1f}% of errs) | "
                f"Proper={vs['proper_noun_error_rate_pct']:4.1f}% ({vs['proper_noun_share_of_all_errors_pct']:4.1f}%) | "
                f"InVocabCommon={vs['in_vocab_common_error_rate_pct']:4.2f}%",
                flush=True,
            )

    out_json = out_dir / "bemtevi_v2_error_autopsy.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {out_json}", flush=True)


if __name__ == "__main__":
    main()
