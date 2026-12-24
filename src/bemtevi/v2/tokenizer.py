"""Self-contained 1,536-token True-Case PT-BR SentencePiece Unigram tokenizer builder & verifier.

Trains `phase4/tokenizer/ptbr_truecase_1536.model` strictly on commercial-safe `data/train_v5_clean.jsonl`
after filtering out ANY utterance whose audio path OR normalized eval text overlaps with
`data/val.jsonl`, `data/fleurs_test.jsonl`, or `data/cv_test.jsonl`.
Verifies token rate vs 12.50 frames/s (8x subsampling) and asserts ZERO `T < U` CTC/RNN-T violations
across `train_16a_40h.jsonl`, `val.jsonl`, and `dev_multidomain_16a.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import wave
from pathlib import Path

import sentencepiece as spm

from bemtevi.v2.text_norm import PTBR_ALLOWED_CHARS, normalize_ptbr_eval, normalize_ptbr_truecase

SAMPLE_RATE = 16000


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def wav_nframes(path: Path) -> int:
    try:
        st = os.stat(path)
        if str(path).lower().endswith(".wav") and st.st_size > 44:
            return (st.st_size - 44) // 2
    except OSError:
        pass
    with wave.open(str(path), "rb") as w:
        return w.getnframes()


def frames_8x(n_samples: int) -> int:
    """Exact encoder frame count for 10ms STFT hop (160) + three stride-2 conv stages (8x)."""
    t = n_samples // 160 + 1
    for _ in range(3):
        t = (t + 1) // 2
    return t


def load_heldout_sets(data_dir: Path) -> tuple[set[str], set[str]]:
    heldout_audios: set[str] = set()
    heldout_norms: set[str] = set()
    for name in ("val.jsonl", "fleurs_test.jsonl", "cv_test.jsonl"):
        p = data_dir / name
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if "audio" in r:
                    heldout_audios.add(r["audio"])
                nt = normalize_ptbr_eval(r.get("text", ""))
                if nt:
                    heldout_norms.add(nt)
    return heldout_audios, heldout_norms


def train_truecase_tokenizer(
    train_jsonl: Path,
    data_dir: Path,
    out_prefix: Path,
    vocab_size: int = 1536,
    character_coverage: float = 0.9999,
) -> dict:
    """Train clean true-case PT-BR SentencePiece Unigram tokenizer with zero held-out overlap."""
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    heldout_audios, heldout_norms = load_heldout_sets(data_dir)

    kept_lines: list[str] = []
    audio_dropped = 0
    text_dropped = 0
    empty_dropped = 0

    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("audio") in heldout_audios:
                audio_dropped += 1
                continue
            raw_text = r.get("text", "")
            ev = normalize_ptbr_eval(raw_text)
            if not ev:
                empty_dropped += 1
                continue
            if ev in heldout_norms:
                text_dropped += 1
                continue
            tc = normalize_ptbr_truecase(raw_text)
            if not tc:
                empty_dropped += 1
                continue
            kept_lines.append(tc)

    # Hard assertion: 0 test/val text overlap in training corpus
    kept_eval_set = {normalize_ptbr_eval(t) for t in kept_lines}
    overlap_after = len(kept_eval_set & heldout_norms)
    assert overlap_after == 0, f"Held-out text overlap remained: {overlap_after}"

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        txt_path = Path(tf.name)
        for line in kept_lines:
            tf.write(line + "\n")

    required_chars = "".join(sorted(PTBR_ALLOWED_CHARS - {" "}))
    try:
        spm.SentencePieceTrainer.train(
            input=str(txt_path),
            model_prefix=str(out_prefix),
            model_type="unigram",
            vocab_size=vocab_size,
            character_coverage=1.0,
            required_chars=required_chars,
            byte_fallback=False,
            pad_id=0,      # Reserved for CTC / RNN-T blank = 0
            unk_id=1,
            bos_id=2,
            eos_id=3,
            pad_piece="<blk>",
            input_sentence_size=300000,
            shuffle_input_sentence=True,
            seed_sentencepiece_size=1000000,
            max_sentence_length=4096,
            normalization_rule_name="identity",
            split_digits=True,
            num_threads=4,
        )
    finally:
        txt_path.unlink(missing_ok=True)

    model_path = Path(str(out_prefix) + ".model")
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    assert sp.get_piece_size() == vocab_size
    assert sp.pad_id() == 0
    assert sp.id_to_piece(0) == "<blk>"

    # Verify round-trip on representative PT-BR true-case + punctuation + digits phrases
    probes = [
        "Olá! A ação do coração em São Paulo custou 100% mais em 2026.",
        "Você poderia manter uma mesa para 4 pessoas, por favor?",
        "O Sundarbans cobre 3.850 km2; cerca de 1/3 é água-doce: incrível!",
    ]
    for ph in probes:
        norm_ph = normalize_ptbr_truecase(ph)
        ids = sp.encode(norm_ph, out_type=int)
        assert 0 not in ids, f"Blank id 0 emitted for {norm_ph!r}"
        assert sp.unk_id() not in ids, f"UNK id emitted for {norm_ph!r}: {sp.encode(norm_ph, out_type=str)}"
        dec = sp.decode(ids)
        assert dec == norm_ph, f"Round-trip mismatch: {norm_ph!r} -> {dec!r}"

    return {
        "model_path": str(model_path),
        "vocab_size": vocab_size,
        "train_lines_used": len(kept_lines),
        "audio_overlap_dropped": audio_dropped,
        "text_overlap_dropped": text_dropped,
        "empty_dropped": empty_dropped,
        "heldout_text_overlap_after": overlap_after,
    }


def verify_tokenizer_on_manifests(
    model_path: Path,
    manifests: dict[str, Path],
    data_dir: Path,
    truecase: bool = True,
) -> dict[str, dict]:
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    report: dict[str, dict] = {}
    for name, mpath in manifests.items():
        tot_sec = 0.0
        tot_tok = 0
        t_lt_u = 0
        has_blank = 0
        has_unk = 0
        n_clips = 0
        max_ratio = 0.0
        with mpath.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                txt = normalize_ptbr_truecase(r["text"]) if truecase else normalize_ptbr_eval(r["text"])
                if not txt:
                    continue
                nf = int(r["nframes"]) if "nframes" in r else wav_nframes(data_dir / r["audio"])
                ids = sp.encode(txt, out_type=int)
                t8 = frames_8x(nf)
                if 0 in ids:
                    has_blank += 1
                if sp.unk_id() in ids:
                    has_unk += 1
                if t8 < len(ids):
                    t_lt_u += 1
                max_ratio = max(max_ratio, len(ids) / max(1, t8))
                tot_sec += nf / SAMPLE_RATE
                tot_tok += len(ids)
                n_clips += 1
        report[name] = {
            "n_clips": n_clips,
            "hours": round(tot_sec / 3600.0, 2),
            "tok_per_sec": round(tot_tok / max(1e-6, tot_sec), 3),
            "max_frame_rate": 12.5,
            "max_u_over_t": round(max_ratio, 3),
            "t_lt_u_violations": t_lt_u,
            "blank_emitted": has_blank,
            "unk_emitted": has_unk,
        }
    return report


def main() -> None:
    root = repo_root()
    p = argparse.ArgumentParser()
    p.add_argument("--train-jsonl", type=str, default=str(root / "data" / "train_v5_clean.jsonl"))
    p.add_argument("--data-dir", type=str, default=str(root / "data"))
    p.add_argument("--out-prefix", type=str, default=str(root / "phase4" / "tokenizer" / "ptbr_truecase_1536"))
    p.add_argument("--vocab-size", type=int, default=1536)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    info = train_truecase_tokenizer(Path(args.train_jsonl), data_dir, Path(args.out_prefix), vocab_size=args.vocab_size)
    manifests = {
        "train_16a_40h": root / "phase2" / "subsets" / "train_16a_40h.jsonl",
        "val": data_dir / "val.jsonl",
        "dev_multidomain_16a": root / "phase2" / "subsets" / "dev_multidomain_16a.jsonl",
    }
    stats = verify_tokenizer_on_manifests(Path(info["model_path"]), manifests, data_dir, truecase=True)
    full = {"train": info, "verification": stats}
    print(json.dumps(full, indent=2, ensure_ascii=False))
    for k, v in stats.items():
        assert v["t_lt_u_violations"] == 0, f"T < U violation in {k}: {v}"
        assert v["blank_emitted"] == 0, f"Blank emitted in {k}: {v}"
        assert v["unk_emitted"] == 0, f"UNK emitted in {k}: {v}"

    rep_path = Path(args.out_prefix).parent / "tokenizer_verification.json"
    rep_path.write_text(json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
