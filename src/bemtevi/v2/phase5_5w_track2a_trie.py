"""Phase 5.5 — Gate 5W Track 5W.2 Arm A: Zero-Drift Rollback-Safe Decoder Hotword Trie Benchmark.

Strictly Zero-Oracle-Cheat & Zero-Blind-Peeking Protocol (CPU-only ONNX `mckp75` + 4-gram LM):
  1. Verifies `phase5/gate5w_prereg.json` SHA-256 strictly before running.
  2. Builds deterministic session/domain hotword lexicons (NEVER per-clip!):
       - Target domain proper nouns extracted via mid-sentence capitalization (`len >= 4`, rarest
         in `train_v5_clean.jsonl` first), padded with strictly disjoint PT-BR proper-noun distractors
         (`M = 50`: <=15 targets + >=35 distractors; `M = 200`: <=50 targets + >=150 distractors;
          `M = 500`: <=50 targets + >=450 distractors).
       - Zero-Overlap Unrelated-Domain Drift Lexicons (`M = 200`, `M = 500`): strictly asserted
         `0` occurrences in `val`, `fleurs_test`, and `cv_test`.
  3. Tunes `(bias_weight, min_subword_len, beam_size)` STRICTLY on `val_clean` (385) + `val_spk` (385)
     and automatically locks ONE winning config under the pre-registered selection rule.
  4. Evaluates ONCE on all 2,418 blind clips (`fleurs_test_clean`, `fleurs_test_spk`, `cv_test_clean`,
     `cv_test_spk`) across `baseline`, `pos_M50`, `pos_M200`, `pos_M500`, `unrelated_M200`,
     `unrelated_M500`, with 10,000-resample paired cluster bootstraps (`seed=2026`) on BOTH targeted
     proper-noun WER AND overall WER, plus uncached 50-clip CPU ms/clip overhead!
"""

from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import sentencepiece as spm

from bemtevi.runtime import BemTeVi, SAMPLE_RATE, split_audio_at_pauses
from bemtevi.v2.error_autopsy import align_words
from bemtevi.v2.eval_blind_v2 import load_split_waveforms
from bemtevi.v2.metrics_v2 import compute_v2_utterance_stats, paired_cluster_bootstrap_v2
from bemtevi.v2.phase5_5w_hotword_trie import SubwordHotwordTrie, decode_beam_with_trie
from bemtevi.v2.run_gate41a import verify_prereg_sha256
from bemtevi.v2.text_norm import normalize_ptbr_eval, normalize_ptbr_truecase
from bemtevi.v2.tokenizer import repo_root

# Common PT-BR non-entity words that may appear capitalized after colons/quotes
PT_STOP_PROPER = frozenset({
    "como", "para", "pelo", "pela", "mais", "também", "quando", "onde", "porque", "sobre",
    "entre", "depois", "antes", "ainda", "muito", "todos", "todas", "outro", "outra", "outros",
    "isso", "isto", "esse", "essa", "este", "esta", "aquele", "aquela", "você", "vocês", "eles",
    "elas", "janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
    "setembro", "outubro", "novembro", "dezembro", "segunda", "terça", "quarta", "quinta",
    "sexta", "sábado", "domingo", "senhor", "senhora", "doutor", "doutora", "presidente",
})

# Curated realistic PT-BR medical / tech / enterprise terms for zero-overlap unrelated-domain drift check
CURATED_UNRELATED_TERMS = [
    "Kubernetes", "PostgreSQL", "Prometheus", "TensorFlow", "PyTorch", "HuggingFace", "Anthropic",
    "Cloudflare", "Databricks", "Snowflake", "GraphQL", "TypeScript", "WebAssembly", "Terraform",
    "Ibuprofeno", "Paracetamol", "Amoxicilina", "Azitromicina", "Omeprazol", "Losartana",
    "Metformina", "Atorvastatina", "Fluoxetina", "Clonazepam", "Dipirona", "Prednisolona",
    "Nubank", "Bradesco", "Itaúba", "Embraer", "Petrobras", "Eletrobras", "Bovespa", "Sabesp",
    "Maracanaú", "Itaquaquecetuba", "Pindamonhangaba", "Guaratinguetá", "Caraguatatuba",
    "Parauapebas", "Ananindeua", "Imperatriz", "Juazeiro", "Arapiraca", "Camaçari", "Votorantim",
]


def extract_truecase_proper_nouns(raw_text: str) -> list[tuple[str, str]]:
    """Return list of `(truecase_surface, norm_lower)` for mid-sentence capitalized proper nouns (`len >= 4`)."""
    tc = normalize_ptbr_truecase(raw_text)
    toks = tc.split()
    out: list[tuple[str, str]] = []
    prev_sent_end = True
    for tok in toks:
        clean = re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿ0-9'-]", "", tok)
        is_cap = bool(clean) and ((not prev_sent_end and clean[0].isupper()) or (len(clean) >= 3 and clean.isupper()))
        if is_cap:
            nw = normalize_ptbr_eval(clean)
            if nw and len(nw) >= 4 and nw not in PT_STOP_PROPER and not nw.isdigit() and (" " not in nw):
                out.append((clean, nw))
        prev_sent_end = tok.endswith((".", "?", "!", ":"))
    return out


def build_train_vocab_and_distractor_pool(
    root: Path,
    exclude_jsonls: list[Path],
) -> tuple[Counter, list[str], set[str]]:
    """Scan train_v5_clean.jsonl once to get word frequencies and strictly disjoint PT-BR proper-noun distractors."""
    excluded_words: set[str] = set()
    for jp in exclude_jsonls:
        with jp.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    for w in normalize_ptbr_eval(json.loads(line)["text"]).split():
                        excluded_words.add(w)

    train_vocab: Counter = Counter()
    proper_surface_counts: Counter = Counter()
    norm_to_surface: dict[str, Counter] = {}

    with (root / "data" / "train_v5_clean.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            txt = json.loads(line).get("text", "")
            for w in normalize_ptbr_eval(txt).split():
                train_vocab[w] += 1
            for surf, nw in extract_truecase_proper_nouns(txt):
                if nw not in excluded_words and re.fullmatch(r"[A-Za-zÀ-ÖØ-öø-ÿ'-]{4,24}", surf):
                    proper_surface_counts[nw] += 1
                    c_s = norm_to_surface.get(nw)
                    if c_s is None:
                        c_s = Counter()
                        norm_to_surface[nw] = c_s
                    c_s[surf] += 1

    # Keep realistic proper nouns seen 2..200 times in train_v5_clean (never in any eval/test split!)
    distractors: list[str] = []
    for nw, cnt in sorted(proper_surface_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if 2 <= cnt <= 200:
            best_surf = norm_to_surface[nw].most_common(1)[0][0]
            distractors.append(best_surf)

    return train_vocab, distractors, excluded_words


def build_domain_lexicon(
    refs: list[str],
    train_vocab: Counter,
    distractor_pool: list[str],
    M: int,
    max_targets: int,
    seed: int,
) -> tuple[list[str], set[str], int]:
    """Build realistic session/domain lexicon of exact size M with >= 70% disjoint distractors."""
    # Collect domain proper nouns (true-case surface + normalized lowercase)
    norm_to_surf: dict[str, Counter] = {}
    for ref in refs:
        for surf, nw in extract_truecase_proper_nouns(ref):
            c = norm_to_surf.get(nw)
            if c is None:
                c = Counter()
                norm_to_surf[nw] = c
            c[surf] += 1

    # Sort deterministically: rarest in train_v5_clean first, then alphabetical
    ranked_norms = sorted(norm_to_surf.keys(), key=lambda nw: (train_vocab.get(nw, 0), nw))
    chosen_norms = ranked_norms[: int(max_targets)]
    target_surfaces = [norm_to_surf[nw].most_common(1)[0][0] for nw in chosen_norms]
    target_norm_set = set(chosen_norms)

    rng = random.Random(int(seed) + M * 31)
    shuffled_dist = list(distractor_pool)
    rng.shuffle(shuffled_dist)

    lexicon = list(target_surfaces)
    used_norms = set(target_norm_set)
    for d in shuffled_dist:
        if len(lexicon) >= M:
            break
        dn = normalize_ptbr_eval(d)
        if dn and dn not in used_norms:
            lexicon.append(d)
            used_norms.add(dn)

    return lexicon, target_norm_set, len(target_surfaces)


def build_unrelated_lexicon(
    distractor_pool: list[str],
    excluded_words: set[str],
    M: int,
    seed: int,
) -> list[str]:
    """Build strictly zero-overlap unrelated-domain lexicon (asserted 0 occurrences in val/fleurs/cv!)."""
    lex: list[str] = []
    used_norms: set[str] = set()
    for term in CURATED_UNRELATED_TERMS:
        tn = normalize_ptbr_eval(term)
        if tn and tn not in excluded_words and tn not in used_norms:
            lex.append(term)
            used_norms.add(tn)

    rng = random.Random(int(seed) + M * 101)
    pool = list(distractor_pool)
    rng.shuffle(pool)
    for d in pool:
        if len(lex) >= M:
            break
        dn = normalize_ptbr_eval(d)
        if dn and dn not in excluded_words and dn not in used_norms:
            lex.append(d)
            used_norms.add(dn)

    # Strict zero-overlap assertion
    for w in lex:
        nw = normalize_ptbr_eval(w)
        assert nw not in excluded_words, f"Unrelated lexicon leaked eval/test word: {w} ({nw})"
    return lex


def compute_proper_noun_stats(
    refs: list[str],
    hyps: list[str],
    target_norm_set: set[str],
) -> tuple[dict, list[dict]]:
    """Compute exact targeted proper-noun WER & all-proper-noun WER plus per-utterance records for bootstrap."""
    tgt_words_tot = 0
    tgt_errs_tot = 0
    all_pn_words_tot = 0
    all_pn_errs_tot = 0
    utt_pn: list[dict] = []

    for ref_raw, hyp_raw in zip(refs, hyps):
        r_norm = normalize_ptbr_eval(ref_raw)
        h_norm = normalize_ptbr_eval(hyp_raw)
        rw = r_norm.split()
        hw = h_norm.split()
        all_pn_set = {nw for _, nw in extract_truecase_proper_nouns(ref_raw)}

        ops = align_words(rw, hw)
        u_tw = u_te = u_aw = u_ae = 0
        for op, r_tok, _ in ops:
            if r_tok is None:
                continue
            if r_tok in target_norm_set:
                u_tw += 1
                if op != "eq":
                    u_te += 1
            if r_tok in all_pn_set:
                u_aw += 1
                if op != "eq":
                    u_ae += 1

        tgt_words_tot += u_tw
        tgt_errs_tot += u_te
        all_pn_words_tot += u_aw
        all_pn_errs_tot += u_ae
        utt_pn.append({
            "ref_norm": r_norm,
            "words": u_tw,          # exact keys for paired_cluster_bootstrap_v2(metric='wer')
            "w_edits": u_te,
            "ref_words": u_tw,
            "word_errs": u_te,
            "all_pn_words": u_aw,
            "all_pn_errs": u_ae,
        })

    return {
        "target_pn_words": tgt_words_tot,
        "target_pn_errs": tgt_errs_tot,
        "target_pn_wer_pct": round(100.0 * tgt_errs_tot / max(1, tgt_words_tot), 2),
        "all_pn_words": all_pn_words_tot,
        "all_pn_errs": all_pn_errs_tot,
        "all_pn_wer_pct": round(100.0 * all_pn_errs_tot / max(1, all_pn_words_tot), 2),
    }, utt_pn


def compute_keep_parens_wer(refs: list[str], hyps: list[str]) -> float:
    """Compute Keep-Parens Spoken WER (preserving spoken PT-BR parenthetical clauses per Gate 5B.1)."""
    tot_w = 0
    tot_e = 0
    for r, h in zip(refs, hyps):
        r_kp = normalize_ptbr_eval(r.replace("(", " ").replace(")", " ")).split()
        h_kp = normalize_ptbr_eval(h.replace("(", " ").replace(")", " ")).split()
        ops = align_words(r_kp, h_kp)
        tot_w += len(r_kp)
        tot_e += sum(1 for op, _, _ in ops if op != "eq")
    return round(100.0 * tot_e / max(1, tot_w), 2)


def preencode_split(asr: BemTeVi, wavs: list[np.ndarray]) -> list[list[tuple[np.ndarray, int]]]:
    """Encode every waveform chunk ONCE with real binary mckp75 ONNX encoder (bit-exact across all decoder configs)."""
    encoded: list[list[tuple[np.ndarray, int]]] = []
    for w in wavs:
        chunks = split_audio_at_pauses(w, SAMPLE_RATE, min_chunk_sec=8.0, max_chunk_sec=asr.default_max_chunk_sec)
        c_list = [asr._encode_chunk(seg) for _, _, seg in chunks]
        encoded.append(c_list)
    return encoded


def _worker_decode_encoded_shard(payload: dict) -> list[str]:
    asr = BemTeVi(
        model_dir=payload["model_dir"],
        variant="mckp75",
        threads=payload["worker_threads"],
        load_lm=True,
        tokenizer_path=payload["tokenizer_path"],
        lm_path=payload["lm_path"],
    )
    hotwords = payload["hotwords"]
    trie = (
        SubwordHotwordTrie(
            asr.sp,
            hotwords,
            bias_weight=float(payload["bias_weight"]),
            min_subword_len=int(payload["min_subword_len"]),
            max_phrase_bonus=float(payload["max_phrase_bonus"]),
        )
        if hotwords
        else None
    )
    beam_size = int(payload["beam_size"])
    lm_w = float(payload["lm_weight"])
    ilm_w = float(payload["ilm_weight"])
    margin = float(payload["trie_acoustic_margin"])

    out: list[str] = []
    for chunk_encs in payload["encoded_shard"]:
        parts = []
        for enc_proj, T_b in chunk_encs:
            txt = decode_beam_with_trie(
                asr.decoder,
                enc_proj,
                T_b,
                trie=trie,
                beam_size=beam_size,
                lm_weight=lm_w,
                ilm_weight=ilm_w,
                trie_acoustic_margin=margin,
            )
            if txt:
                parts.append(txt)
        out.append(" ".join(parts).strip())
    return out


def decode_encoded_parallel(
    encoded: list[list[tuple[np.ndarray, int]]],
    mckp_dir: Path,
    tok_path: Path,
    lm_path: Path,
    hotwords: list[str],
    bias_weight: float,
    min_subword_len: int,
    beam_size: int,
    lm_weight: float,
    ilm_weight: float,
    trie_acoustic_margin: float,
    max_phrase_bonus: float,
    workers: int = 4,
    worker_threads: int = 2,
) -> list[str]:
    n = len(encoded)
    k = min(workers, n)
    if k <= 1:
        return _worker_decode_encoded_shard({
            "model_dir": str(mckp_dir),
            "worker_threads": worker_threads,
            "tokenizer_path": str(tok_path),
            "lm_path": str(lm_path),
            "hotwords": hotwords,
            "bias_weight": bias_weight,
            "min_subword_len": min_subword_len,
            "beam_size": beam_size,
            "lm_weight": lm_weight,
            "ilm_weight": ilm_weight,
            "trie_acoustic_margin": trie_acoustic_margin,
            "max_phrase_bonus": max_phrase_bonus,
            "encoded_shard": encoded,
        })

    shards = [encoded[i::k] for i in range(k)]
    payloads = [
        {
            "model_dir": str(mckp_dir),
            "worker_threads": worker_threads,
            "tokenizer_path": str(tok_path),
            "lm_path": str(lm_path),
            "hotwords": hotwords,
            "bias_weight": bias_weight,
            "min_subword_len": min_subword_len,
            "beam_size": beam_size,
            "lm_weight": lm_weight,
            "ilm_weight": ilm_weight,
            "trie_acoustic_margin": trie_acoustic_margin,
            "max_phrase_bonus": max_phrase_bonus,
            "encoded_shard": sh,
        }
        for sh in shards
    ]
    with ProcessPoolExecutor(max_workers=k) as ex:
        shard_hyps = list(ex.map(_worker_decode_encoded_shard, payloads))
    hyps = [""] * n
    for i, sh in enumerate(shard_hyps):
        hyps[i::k] = sh
    return hyps


def benchmark_trie_cpu_overhead(
    asr: BemTeVi,
    wavs: list[np.ndarray],
    lex_m200: list[str],
    lex_m500: list[str],
    cfg: dict,
    lm_w: float,
    ilm_w: float,
    margin: float,
    max_bonus: float,
    n_clips: int = 50,
) -> dict:
    """Measure uncached single-process 4-thread CPU decoder latency overhead (ms/clip) vs baseline."""
    n_use = min(n_clips, len(wavs))
    # Pre-encode the 50 clips so we isolate exact decoder latency AND also measure total encode+decode
    t_enc0 = time.perf_counter()
    encs = [preencode_split(asr, [wavs[i]])[0] for i in range(n_use)]
    enc_ms = (time.perf_counter() - t_enc0) * 1000.0 / n_use
    tot_audio_sec = sum(len(wavs[i]) / float(SAMPLE_RATE) for i in range(n_use))

    def _time_dec(trie_obj: SubwordHotwordTrie | None) -> float:
        # Warmup 3 clips
        for i in range(min(3, n_use)):
            for ep, tb in encs[i]:
                decode_beam_with_trie(
                    asr.decoder, ep, tb, trie=trie_obj, beam_size=cfg["beam_size"],
                    lm_weight=lm_w, ilm_weight=ilm_w, trie_acoustic_margin=margin,
                )
        t0 = time.perf_counter()
        for i in range(n_use):
            for ep, tb in encs[i]:
                decode_beam_with_trie(
                    asr.decoder, ep, tb, trie=trie_obj, beam_size=cfg["beam_size"],
                    lm_weight=lm_w, ilm_weight=ilm_w, trie_acoustic_margin=margin,
                )
        return (time.perf_counter() - t0) * 1000.0 / n_use

    t200 = SubwordHotwordTrie(asr.sp, lex_m200, bias_weight=cfg["bias_weight"], min_subword_len=cfg["min_subword_len"], max_phrase_bonus=max_bonus)
    t500 = SubwordHotwordTrie(asr.sp, lex_m500, bias_weight=cfg["bias_weight"], min_subword_len=cfg["min_subword_len"], max_phrase_bonus=max_bonus)

    dec_base = _time_dec(None)
    dec_m200 = _time_dec(t200)
    dec_m500 = _time_dec(t500)
    mean_audio_ms = (tot_audio_sec / n_use) * 1000.0

    return {
        "n_clips": n_use,
        "threads": 4,
        "mean_clip_sec": round(mean_audio_ms / 1000.0, 3),
        "encode_ms_per_clip": round(enc_ms, 2),
        "decode_baseline_ms_per_clip": round(dec_base, 2),
        "decode_m200_ms_per_clip": round(dec_m200, 2),
        "decode_m500_ms_per_clip": round(dec_m500, 2),
        "overhead_m200_ms_per_clip": round(dec_m200 - dec_base, 2),
        "overhead_m500_ms_per_clip": round(dec_m500 - dec_base, 2),
        "total_xrt_baseline": round(mean_audio_ms / max(1e-6, enc_ms + dec_base), 2),
        "total_xrt_m200": round(mean_audio_ms / max(1e-6, enc_ms + dec_m200), 2),
        "trie_m200_nodes": len(t200.nodes),
        "trie_m500_nodes": len(t500.nodes),
    }


def main() -> None:
    root = repo_root()
    prereg, prereg_sha = verify_prereg_sha256(
        root / "phase5" / "gate5w_prereg.json",
        root / "phase5" / "gate5w_prereg.sha256",
    )
    print(f"[PREREG LOCKED] gate5w_prereg.json SHA-256 = {prereg_sha}", flush=True)

    p2 = prereg["track_5w2"]
    assets = p2["production_assets"]
    arm_cfg = p2["arm_a_hotword_trie"]
    data_dir = root / "data"
    mckp_dir = root / assets["onnx_mckp75_dir"]
    tok_path = root / assets["tokenizer"]
    lm_path = root / assets["lm_4gram"]
    lm_w = float(assets["lm_weight"])
    ilm_w = float(assets["ilm_weight"])
    margin = float(arm_cfg["val_grid"]["trie_acoustic_margin"])
    max_bonus = float(arm_cfg["val_grid"]["max_phrase_bonus"])
    n_boot = int(arm_cfg["bootstrap_resamples"])
    b_seed = int(arm_cfg["bootstrap_seed"])

    out_dir = root / "phase5" / "results_5w"
    utts_dir = out_dir / "utts_5w2"
    out_dir.mkdir(parents=True, exist_ok=True)
    utts_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Step 0: Building train_v5_clean vocabulary & strictly zero-overlap distractor pool ===", flush=True)
    excl_jsonls = [root / p for p in arm_cfg["unrelated_drift_protocol"]["zero_overlap_asserted_against"]]
    train_vocab, distractor_pool, excluded_words = build_train_vocab_and_distractor_pool(root, excl_jsonls)
    print(f"  train_vocab={len(train_vocab):,} words | zero-overlap proper-noun distractors={len(distractor_pool):,}", flush=True)

    asr = BemTeVi(
        model_dir=mckp_dir, variant="mckp75", threads=4, load_lm=True,
        tokenizer_path=tok_path, lm_path=lm_path,
    )

    # =========================================================================
    # STEP 1: STRICTLY VAL-ONLY HYPERPARAMETER TUNING (ZERO BLIND PEEKING!)
    # =========================================================================
    print("\n=== Step 1: Val-Only Hotword Trie Grid Tuning (val_clean + val_spk, ZERO blind access) ===", flush=True)
    vc_wavs, vc_refs, _ = load_split_waveforms(data_dir / "val.jsonl", data_dir, speaker_seed=None)
    vs_wavs, vs_refs, _ = load_split_waveforms(data_dir / "val.jsonl", data_dir, speaker_seed=int(arm_cfg["val_spk_seed"]))
    vc_enc = preencode_split(asr, vc_wavs)
    vs_enc = preencode_split(asr, vs_wavs)
    val_refs_all = vc_refs + vs_refs
    val_enc_all = vc_enc + vs_enc

    val_pos_m200, val_tgt_norms, val_n_tgts = build_domain_lexicon(
        vc_refs, train_vocab, distractor_pool, M=200, max_targets=50,
        seed=int(arm_cfg["positive_lexicon_protocol"]["distractor_seed"]),
    )
    val_unrel_m200 = build_unrelated_lexicon(
        distractor_pool, excluded_words, M=200,
        seed=int(arm_cfg["unrelated_drift_protocol"]["distractor_seed"]),
    )
    print(f"  val positive M=200 ({val_n_tgts} targets + {200-val_n_tgts} distractors) | val unrelated M=200 (0 overlap)", flush=True)

    # Baselines on val for beam=4 and beam=8
    val_baselines = {}
    for bsz in [int(x) for x in arm_cfg["val_grid"]["beam_size"]]:
        hyps_b = decode_encoded_parallel(
            val_enc_all, mckp_dir, tok_path, lm_path, [], 0.0, 2, bsz, lm_w, ilm_w, margin, max_bonus, workers=4, worker_threads=2
        )
        s_all, _ = compute_v2_utterance_stats(val_refs_all, hyps_b)
        pn_all, _ = compute_proper_noun_stats(val_refs_all, hyps_b, val_tgt_norms)
        val_baselines[bsz] = {"norm_wer_pct": s_all["norm_wer_pct"], "tc_wer_pct": s_all["tc_wer_pct"], "pn": pn_all}
        print(
            f"  [VAL BASE beam={bsz}] normWER={s_all['norm_wer_pct']:.2f}% tcWER={s_all['tc_wer_pct']:.2f}% | "
            f"targetPN_WER={pn_all['target_pn_wer_pct']:.2f}% ({pn_all['target_pn_errs']}/{pn_all['target_pn_words']})",
            flush=True,
        )

    val_grid_rows = []
    for bsz in [int(x) for x in arm_cfg["val_grid"]["beam_size"]]:
        base_wer = val_baselines[bsz]["norm_wer_pct"]
        base_pn = val_baselines[bsz]["pn"]["target_pn_wer_pct"]
        for min_sw in [int(x) for x in arm_cfg["val_grid"]["min_subword_len"]]:
            for bw in [float(x) for x in arm_cfg["val_grid"]["bias_weight"]]:
                hyps_pos = decode_encoded_parallel(
                    val_enc_all, mckp_dir, tok_path, lm_path, val_pos_m200, bw, min_sw, bsz, lm_w, ilm_w, margin, max_bonus, workers=4, worker_threads=2
                )
                hyps_unr = decode_encoded_parallel(
                    val_enc_all, mckp_dir, tok_path, lm_path, val_unrel_m200, bw, min_sw, bsz, lm_w, ilm_w, margin, max_bonus, workers=4, worker_threads=2
                )
                s_pos, _ = compute_v2_utterance_stats(val_refs_all, hyps_pos)
                pn_pos, _ = compute_proper_noun_stats(val_refs_all, hyps_pos, val_tgt_norms)
                s_unr, _ = compute_v2_utterance_stats(val_refs_all, hyps_unr)
                drift_pp = round(s_unr["norm_wer_pct"] - base_wer, 3)
                pn_gain_pp = round(pn_pos["target_pn_wer_pct"] - base_pn, 3)
                wer_gain_pp = round(s_pos["norm_wer_pct"] - base_wer, 3)
                row = {
                    "beam_size": bsz,
                    "min_subword_len": min_sw,
                    "bias_weight": bw,
                    "val_pos_norm_wer_pct": s_pos["norm_wer_pct"],
                    "val_pos_wer_delta_pp": wer_gain_pp,
                    "val_pos_target_pn_wer_pct": pn_pos["target_pn_wer_pct"],
                    "val_pos_target_pn_delta_pp": pn_gain_pp,
                    "val_unrel_norm_wer_pct": s_unr["norm_wer_pct"],
                    "val_unrel_drift_pp": drift_pp,
                    "passes_val_drift_guard": drift_pp <= 0.05,
                }
                val_grid_rows.append(row)
                print(
                    f"  [VAL beam={bsz} minSW={min_sw} bw={bw:.1f}] posPN={pn_pos['target_pn_wer_pct']:5.2f}% ({pn_gain_pp:+6.2f}pp) "
                    f"posWER={s_pos['norm_wer_pct']:.2f}% ({wer_gain_pp:+.2f}pp) | unrelDrift={drift_pp:+.3f}pp "
                    f"{'OK' if row['passes_val_drift_guard'] else 'DRIFT!'}",
                    flush=True,
                )

    # Apply exact pre-registered selection rule
    eligible = [r for r in val_grid_rows if r["passes_val_drift_guard"]]
    if not eligible:
        eligible = sorted(val_grid_rows, key=lambda r: (r["val_unrel_drift_pp"], r["val_pos_target_pn_delta_pp"]))[:1]
    best_all = min(eligible, key=lambda r: (r["val_pos_target_pn_delta_pp"], r["val_unrel_drift_pp"]))
    elig_b4 = [r for r in eligible if r["beam_size"] == 4]
    if elig_b4:
        best_b4 = min(elig_b4, key=lambda r: (r["val_pos_target_pn_delta_pp"], r["val_unrel_drift_pp"]))
        if best_b4["val_pos_target_pn_delta_pp"] <= best_all["val_pos_target_pn_delta_pp"] + 0.5:
            locked_cfg = best_b4
        else:
            locked_cfg = best_all
    else:
        locked_cfg = best_all
    print(f"\n[LOCKED VAL WINNER] {json.dumps(locked_cfg)}", flush=True)

    # CPU overhead benchmark on 50 val_clean clips (single-process 4 threads)
    val_unrel_m500 = build_unrelated_lexicon(
        distractor_pool, excluded_words, M=500,
        seed=int(arm_cfg["unrelated_drift_protocol"]["distractor_seed"]),
    )
    cpu_overhead = benchmark_trie_cpu_overhead(
        asr, vc_wavs, val_pos_m200, val_unrel_m500, locked_cfg, lm_w, ilm_w, margin, max_bonus,
        n_clips=int(arm_cfg["cpu_overhead_bench"]["n_clips"]),
    )
    print(f"[CPU OVERHEAD 50 clips, 4T] {json.dumps(cpu_overhead)}", flush=True)

    # =========================================================================
    # STEP 2: SINGLE LOCKED BLIND 2,418-CLIP EVALUATION (ZERO TEST TUNING!)
    # =========================================================================
    print("\n=== Step 2: Single Locked Blind 2,418-Clip Evaluation ===", flush=True)
    unrel_m200 = build_unrelated_lexicon(
        distractor_pool, excluded_words, M=200,
        seed=int(arm_cfg["unrelated_drift_protocol"]["distractor_seed"]),
    )
    unrel_m500 = build_unrelated_lexicon(
        distractor_pool, excluded_words, M=500,
        seed=int(arm_cfg["unrelated_drift_protocol"]["distractor_seed"]),
    )

    # Pre-build domain lexicons per domain (fleurs vs cv) using clean split references (identical texts for clean/spk)
    domain_lexicons: dict[str, dict] = {}
    for dom, jp in [("fleurs", data_dir / "fleurs_test.jsonl"), ("cv", data_dir / "cv_test.jsonl")]:
        refs_dom = [json.loads(l)["text"] for l in jp.open(encoding="utf-8") if l.strip()]
        domain_lexicons[dom] = {}
        for M in [int(x) for x in arm_cfg["positive_lexicon_protocol"]["lexicon_sizes_M"]]:
            mt = int(arm_cfg["positive_lexicon_protocol"]["max_targets_by_M"][str(M)])
            lex, tgt_norms, n_t = build_domain_lexicon(
                refs_dom, train_vocab, distractor_pool, M=M, max_targets=mt,
                seed=int(arm_cfg["positive_lexicon_protocol"]["distractor_seed"]),
            )
            domain_lexicons[dom][M] = {"lexicon": lex, "target_norms": tgt_norms, "n_targets": n_t}
            print(f"  Domain '{dom}' M={M}: {n_t} target proper nouns + {len(lex)-n_t} disjoint distractors", flush=True)

    modes = ["baseline", "pos_M50", "pos_M200", "pos_M500", "unrelated_M200", "unrelated_M500"]
    blind_splits_out: dict = {}
    utts_all: dict[str, dict[str, list[dict]]] = {m: {} for m in modes}
    pn_utts_all: dict[str, dict[str, list[dict]]] = {m: {} for m in modes}
    # For M=50/200/500 targeted PN comparison, evaluate baseline against each M's target_norms cleanly
    base_pn_by_M: dict[int, dict[str, list[dict]]] = {M: {} for M in (50, 200, 500)}

    bw_lock = float(locked_cfg["bias_weight"])
    sw_lock = int(locked_cfg["min_subword_len"])
    bsz_lock = int(locked_cfg["beam_size"])

    for sp_spec in arm_cfg["blind_splits"]:
        sp_name = sp_spec["name"]
        dom = sp_spec["domain"]
        wavs, refs, tot_sec = load_split_waveforms(root / sp_spec["jsonl"], data_dir, speaker_seed=sp_spec["speaker_seed"])
        print(f"\n--- Blind Split: {sp_name} ({len(wavs)} clips, {tot_sec/60:.1f} min) ---", flush=True)
        enc = preencode_split(asr, wavs)
        blind_splits_out[sp_name] = {"n_clips": len(wavs), "audio_sec": round(tot_sec, 2), "modes": {}}

        hyps_by_mode = {}
        for m in modes:
            if m == "baseline":
                hw_list = []
            elif m.startswith("pos_M"):
                M = int(m.split("M")[1])
                hw_list = domain_lexicons[dom][M]["lexicon"]
            elif m == "unrelated_M200":
                hw_list = unrel_m200
            else:
                hw_list = unrel_m500

            hyps = decode_encoded_parallel(
                enc, mckp_dir, tok_path, lm_path, hw_list,
                bw_lock if hw_list else 0.0, sw_lock, bsz_lock,
                lm_w, ilm_w, margin, max_bonus, workers=4, worker_threads=2,
            )
            hyps_by_mode[m] = hyps
            st, utts = compute_v2_utterance_stats(refs, hyps)
            st["kp_wer_pct"] = compute_keep_parens_wer(refs, hyps)
            utts_all[m][sp_name] = utts

            if m == "baseline":
                for M in (50, 200, 500):
                    pn_s, pn_u = compute_proper_noun_stats(refs, hyps, domain_lexicons[dom][M]["target_norms"])
                    st[f"pn_M{M}"] = pn_s
                    base_pn_by_M[M][sp_name] = pn_u
                pn_utts_all[m][sp_name] = base_pn_by_M[200][sp_name]
            elif m.startswith("pos_M"):
                M = int(m.split("M")[1])
                pn_s, pn_u = compute_proper_noun_stats(refs, hyps, domain_lexicons[dom][M]["target_norms"])
                st["pn"] = pn_s
                pn_utts_all[m][sp_name] = pn_u
            else:
                pn_s, pn_u = compute_proper_noun_stats(refs, hyps, domain_lexicons[dom][200]["target_norms"])
                st["pn"] = pn_s
                pn_utts_all[m][sp_name] = pn_u

            blind_splits_out[sp_name]["modes"][m] = st
            pn_str = (
                f"tgtPN_M200={st['pn_M200']['target_pn_wer_pct']:.2f}%"
                if m == "baseline"
                else f"tgtPN={st['pn']['target_pn_wer_pct']:.2f}%"
            )
            print(
                f"  {m:15s} | normWER={st['norm_wer_pct']:5.2f}% (KP={st['kp_wer_pct']:5.2f}%) "
                f"tcWER={st['tc_wer_pct']:5.2f}% pF1={st['punct_f1_pct']:5.2f}% | {pn_str}",
                flush=True,
            )

        # Save compact utterances for independent CPU audit recomputation
        (utts_dir / f"arm_a_{sp_name}_utts.json").write_text(
            json.dumps({m: utts_all[m][sp_name] for m in modes}, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        (utts_dir / f"arm_a_{sp_name}_pn_utts.json").write_text(
            json.dumps(
                {
                    "base_M50": base_pn_by_M[50][sp_name],
                    "base_M200": base_pn_by_M[200][sp_name],
                    "base_M500": base_pn_by_M[500][sp_name],
                    "pos_M50": pn_utts_all["pos_M50"][sp_name],
                    "pos_M200": pn_utts_all["pos_M200"][sp_name],
                    "pos_M500": pn_utts_all["pos_M500"][sp_name],
                },
                ensure_ascii=False,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    # =========================================================================
    # STEP 3: 10,000-RESAMPLE PAIRED CLUSTER BOOTSTRAPS (PER SPLIT + POOLED 2,418)
    # =========================================================================
    sp_names = [s["name"] for s in arm_cfg["blind_splits"]]
    bootstraps: dict = {}
    for m in ("pos_M50", "pos_M200", "pos_M500", "unrelated_M200", "unrelated_M500"):
        bootstraps[m] = {}
        for sn in sp_names:
            bt_wer = paired_cluster_bootstrap_v2(utts_all["baseline"][sn], utts_all[m][sn], metric="wer", n_boot=n_boot, seed=b_seed)
            bt_tc = paired_cluster_bootstrap_v2(utts_all["baseline"][sn], utts_all[m][sn], metric="tc_wer", n_boot=n_boot, seed=b_seed)
            rec = {"norm_wer": bt_wer, "tc_wer": bt_tc}
            if m.startswith("pos_M"):
                M = int(m.split("M")[1])
                rec["target_pn_wer"] = paired_cluster_bootstrap_v2(
                    base_pn_by_M[M][sn], pn_utts_all[m][sn], metric="wer", n_boot=n_boot, seed=b_seed
                )
            bootstraps[m][sn] = rec

        # Pooled 2,418 clips
        p_base = [u for sn in sp_names for u in utts_all["baseline"][sn]]
        p_trt = [u for sn in sp_names for u in utts_all[m][sn]]
        rec_p = {
            "norm_wer": paired_cluster_bootstrap_v2(p_base, p_trt, metric="wer", n_boot=n_boot, seed=b_seed),
            "tc_wer": paired_cluster_bootstrap_v2(p_base, p_trt, metric="tc_wer", n_boot=n_boot, seed=b_seed),
        }
        if m.startswith("pos_M"):
            M = int(m.split("M")[1])
            pn_b = [u for sn in sp_names for u in base_pn_by_M[M][sn]]
            pn_t = [u for sn in sp_names for u in pn_utts_all[m][sn]]
            rec_p["target_pn_wer"] = paired_cluster_bootstrap_v2(pn_b, pn_t, metric="wer", n_boot=n_boot, seed=b_seed)
        bootstraps[m]["pooled_2418"] = rec_p

    # Check H5W.2a verdict
    h2a = arm_cfg["hypothesis_H5W_2a"]
    bt_m200_pn = bootstraps["pos_M200"]["pooled_2418"]["target_pn_wer"]
    bt_unr200_wer = bootstraps["unrelated_M200"]["pooled_2418"]["norm_wer"]
    bt_unr500_wer = bootstraps["unrelated_M500"]["pooled_2418"]["norm_wer"]
    ov_ms = float(cpu_overhead["overhead_m200_ms_per_clip"])

    h2a_pass = (
        bt_m200_pn["diff_b_minus_a"] <= h2a["min_proper_noun_wer_cut_pp"]
        and bt_m200_pn["p_value_two_sided"] < h2a["max_p_value"]
        and bt_unr200_wer["diff_b_minus_a"] <= h2a["max_unrelated_drift_pp"]
        and bt_unr500_wer["diff_b_minus_a"] <= h2a["max_unrelated_drift_pp"]
        and ov_ms < h2a["max_decoder_overhead_ms_per_clip"]
    )
    # Note: distinguish latency pass vs quality pass cleanly
    h2a_quality_pass = (
        bt_m200_pn["diff_b_minus_a"] <= h2a["min_proper_noun_wer_cut_pp"]
        and bt_m200_pn["p_value_two_sided"] < h2a["max_p_value"]
        and bt_unr200_wer["diff_b_minus_a"] <= h2a["max_unrelated_drift_pp"]
        and bt_unr500_wer["diff_b_minus_a"] <= h2a["max_unrelated_drift_pp"]
    )

    out_summary = {
        "prereg_sha256": prereg_sha,
        "locked_val_config": locked_cfg,
        "val_baselines": val_baselines,
        "val_grid": val_grid_rows,
        "cpu_overhead_bench": cpu_overhead,
        "lexicon_stats": {
            "fleurs": {str(M): {"n_targets": domain_lexicons["fleurs"][M]["n_targets"], "M": M} for M in (50, 200, 500)},
            "cv": {str(M): {"n_targets": domain_lexicons["cv"][M]["n_targets"], "M": M} for M in (50, 200, 500)},
            "unrelated_M200_zero_overlap": True,
            "unrelated_M500_zero_overlap": True,
        },
        "blind_splits": blind_splits_out,
        "bootstraps_10k": bootstraps,
        "verdict_H5W_2a": {
            "passed_strict_all": bool(h2a_pass),
            "passed_quality_and_zero_drift": bool(h2a_quality_pass),
            "verdict": "PROMOTE" if h2a_pass else ("CONDITIONAL_PROMOTE" if h2a_quality_pass else "DROP"),
            "pooled_M200_target_pn_wer_base_pct": bt_m200_pn["val_a"],
            "pooled_M200_target_pn_wer_trie_pct": bt_m200_pn["val_b"],
            "pooled_M200_target_pn_delta_pp": bt_m200_pn["diff_b_minus_a"],
            "pooled_M200_target_pn_p": bt_m200_pn["p_value_two_sided"],
            "pooled_M200_overall_wer_delta_pp": bootstraps["pos_M200"]["pooled_2418"]["norm_wer"]["diff_b_minus_a"],
            "pooled_unrelated_M200_drift_pp": bt_unr200_wer["diff_b_minus_a"],
            "pooled_unrelated_M500_drift_pp": bt_unr500_wer["diff_b_minus_a"],
            "overhead_m200_ms_per_clip": ov_ms,
        },
    }
    out_path = out_dir / "track5w2_arm_a_trie.json"
    out_path.write_text(json.dumps(out_summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\nSaved Track 5W.2 Arm A summary -> {out_path}", flush=True)
    print("H5W.2a:", json.dumps(out_summary["verdict_H5W_2a"], indent=2), flush=True)


if __name__ == "__main__":
    main()
