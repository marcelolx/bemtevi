"""Gate 4.1C: Streaming Commercial-Safe PT-BR Cleaner & Compact Opus WebDataset Packer.

Zero `whistle_ptbr` imports; strictly commercial-safe licenses only (`CC0`, `CC-BY-3.0`, `CC-BY-4.0`, `Apache-2.0`).
Explicitly forbids NC/non-commercial corpora (CORAA, NURC-SP, CETUC, TEDx, Emilia core).

Features:
1. Full streaming iterators for ALL 7 registered commercial-safe PT-BR corpora:
   `yodas_granary`, `ytc_granary`, `brspeech`, `cv22`, `fleurs_train`, `mls_relabel`, `cml_relabel`.
2. Strict zero-leakage dedup against `val.jsonl`, `fleurs_test.jsonl`, `cv_test.jsonl`
   (exact normalized-text match + substring-collision guard for >=25-char strings).
3. Fast acoustic & text quality filters (`1.0 <= dur <= 20.0`, `3.0 <= chars/s <= 28.0`,
   `peak > 0.01`, `clipped_frac < 0.02`, `normalize_ptbr_truecase` non-empty).
4. Streams 1 upstream parquet shard at a time, encodes surviving clips to 16 kHz mono 32 kbps Opus
   (via `ffmpeg` if available, else native `soundfile` OGG/OPUS -> OGG/VORBIS -> FLAC fallback) into
   ~250 MB `.tar` WebDataset shards (`clip_id.opus` + `clip_id.json`), deletes the raw parquet
   immediately, and commits every finished upstream shard atomically to `prep_state.json`!
5. Pluggable cross-family dual-teacher consensus hook (`--teacher2 parakeet|whisper|none`):
   computes `cer_t2` against upstream transcript, drops `cer_t2 > 0.15`, and re-labels MLS/CML.
6. Incremental private-HF shard upload (`--hf-repo`) with atomic JSON resume state!
"""

from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

import jiwer
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download
from scipy.signal import resample_poly

from bemtevi.v2.text_norm import normalize_ptbr_eval, normalize_ptbr_truecase
from bemtevi.v2.tokenizer import SAMPLE_RATE, repo_root

# Strictly commercial-safe corpus registry (zero NC / GPL / AGPL sources!)
COMMERCIAL_SAFE_SOURCES: dict[str, dict] = {
    "yodas_granary": {
        "repo_id": "espnet/yodas-granary",
        "license": "CC-BY-4.0",
        "needs_relabel": False,
        "text_cols": ("text",),
        "id_cols": ("utt_id",),
        "include_substrings": ("data/pt", "/asr_only/"),
        "exclude_substrings": ("/test", "/validation", "/dev"),
    },
    "ytc_granary": {
        "repo_id": "nvidia/Granary",
        "manifest_path": "pt/ytc/pt_asr.jsonl",
        "license": "CC-BY-3.0",
        "needs_relabel": False,
    },
    "brspeech": {
        "repo_id": "freds0/BRSpeech",
        "license": "CC-BY-4.0",
        "needs_relabel": False,
        "text_cols": ("text", "transcription", "sentence"),
        "id_cols": ("id", "utt_id", "path"),
        "include_substrings": ("train",),
        "exclude_substrings": ("test", "validation", "val", "dev"),
    },
    "cv22": {
        "repo_id": "fsicoli/common_voice_22_0",
        "license": "CC0-1.0",
        "needs_relabel": False,
        "text_cols": ("sentence", "text"),
        "id_cols": ("client_id", "path", "id"),
        "include_substrings": ("pt", "train"),
        "exclude_substrings": ("test", "validation", "val", "dev", "invalidated"),
    },
    "fleurs_train": {
        "repo_id": "google/fleurs",
        "license": "CC-BY-4.0",
        "needs_relabel": False,
        "text_cols": ("raw_transcription", "transcription", "text"),
        "id_cols": ("id", "path"),
        "include_substrings": ("pt_br", "train"),
        "exclude_substrings": ("test", "validation", "dev"),
    },
    "mls_relabel": {
        "repo_id": "facebook/multilingual_librispeech",
        "license": "CC-BY-4.0",
        "needs_relabel": True,
        "text_cols": ("transcript", "text"),
        "id_cols": ("file", "id"),
        "include_substrings": ("portuguese", "train"),
        "exclude_substrings": ("test", "dev", "validation"),
    },
    "cml_relabel": {
        "repo_id": "ylacombe/cml-tts",
        "license": "CC-BY-4.0",
        "needs_relabel": True,
        "text_cols": ("text", "transcript", "normalized_text"),
        "id_cols": ("id", "client_id", "audio_filepath"),
        "include_substrings": ("portuguese", "train"),
        "exclude_substrings": ("test", "dev", "validation"),
    },
}

FORBIDDEN_CORPORA = frozenset({"coraa", "nurc", "nurc-sp", "cetuc", "tedx", "emilia"})


# ---------------------------------------------------------------------------
# 1. Strict Zero-Leakage Dedup Guard
# ---------------------------------------------------------------------------

class HeldoutDedupGuard:
    """Blocks any training clip matching held-out val/fleurs_test/cv_test texts (exact or substring)."""

    def __init__(self, data_dir: Path, min_substring_chars: int = 25) -> None:
        self.exact_norms: set[str] = set()
        self.long_norms: list[str] = []
        self.heldout_durations: dict[str, list[float]] = {}
        self.min_substring_chars = int(min_substring_chars)

        for fname in ("val.jsonl", "fleurs_test.jsonl", "cv_test.jsonl"):
            p = data_dir / fname
            if not p.exists():
                continue
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    nt = normalize_ptbr_eval(r.get("text", ""))
                    if not nt:
                        continue
                    self.exact_norms.add(nt)
                    if "duration" in r:
                        self.heldout_durations.setdefault(nt, []).append(float(r["duration"]))
        self.long_norms = sorted(t for t in self.exact_norms if len(t) >= self.min_substring_chars)

    def check_leakage(self, raw_text: str) -> str | None:
        nt = normalize_ptbr_eval(raw_text)
        if not nt:
            return "empty_eval_text"
        if nt in self.exact_norms:
            return "exact_heldout"
        if len(nt) >= self.min_substring_chars:
            for ref in self.long_norms:
                if nt in ref or ref in nt:
                    return "substring_heldout"
        return None


# ---------------------------------------------------------------------------
# 2. Acoustic & Text Quality Filters + 16 kHz Opus/OGG/FLAC Encoding
# ---------------------------------------------------------------------------

def resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = np.asarray(wav, dtype=np.float32)
    if sr == SAMPLE_RATE:
        return wav
    g = math.gcd(int(sr), SAMPLE_RATE)
    return resample_poly(wav, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)


def check_clip_quality(wav: np.ndarray, sr: int, raw_text: str) -> tuple[bool, str, str, dict]:
    if len(wav) == 0 or sr <= 0:
        return False, "empty_audio", "", {}
    dur = float(len(wav)) / float(sr)
    if dur < 1.0 or dur > 20.0:
        return False, "duration_out_of_range", "", {"dur": dur}

    peak = float(np.max(np.abs(wav)))
    if peak <= 0.01 or not np.isfinite(peak):
        return False, "too_quiet_or_nonfinite", "", {"peak": peak}
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if rms < 1e-4:
        return False, "near_silence", "", {"rms": rms}
    clipped_frac = float(np.mean(np.abs(wav) >= 0.99))
    if clipped_frac >= 0.02:
        return False, "clipped_audio", "", {"clipped_frac": clipped_frac}

    tc = normalize_ptbr_truecase(raw_text)
    ev = normalize_ptbr_eval(tc)
    if not tc or not ev:
        return False, "empty_clean_text", "", {}

    cps = float(len(tc)) / max(1e-6, dur)
    if cps < 3.0 or cps > 28.0:
        return False, "chars_per_sec_out_of_range", "", {"cps": round(cps, 2)}

    return True, "ok", tc, {
        "dur": round(dur, 3),
        "peak": round(peak, 4),
        "rms": round(rms, 4),
        "clipped_frac": round(clipped_frac, 5),
        "cps": round(cps, 2),
    }


def encode_audio_opus(wav_16k: np.ndarray, use_ffmpeg: bool = True) -> tuple[bytes, str]:
    wav_c = np.clip(np.asarray(wav_16k, dtype=np.float32), -1.0, 1.0)
    if use_ffmpeg and shutil.which("ffmpeg"):
        pcm16 = (wav_c * 32767.0).astype(np.int16).tobytes()
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "pipe:0",
                "-c:a", "libopus", "-b:a", "32k", "-vbr", "on", "-f", "ogg", "pipe:1",
            ],
            input=pcm16,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode == 0 and len(proc.stdout) > 64:
            return proc.stdout, "opus"

    for fmt, subtype, ext in (("OGG", "OPUS", "opus"), ("OGG", "VORBIS", "ogg"), ("FLAC", "PCM_16", "flac")):
        try:
            buf = io.BytesIO()
            sf.write(buf, wav_c, SAMPLE_RATE, format=fmt, subtype=subtype)
            return buf.getvalue(), ext
        except Exception:
            continue
    raise RuntimeError("No audio encoder available (ffmpeg, OGG/OPUS, OGG/VORBIS, FLAC all failed)!")


# ---------------------------------------------------------------------------
# 3. Pluggable Cross-Family Dual-Teacher Consensus Hook
# ---------------------------------------------------------------------------

class DualTeacherScorer:
    """Cross-family Teacher-2 scorer (`parakeet` = nvidia/parakeet-tdt-0.6b-v3, `whisper` = faster-whisper, `none`)."""

    def __init__(self, mode: str = "none", device: str = "cuda") -> None:
        assert mode in ("none", "parakeet", "whisper"), f"Unsupported teacher2 mode: {mode}"
        self.mode = mode
        self.device = device
        self._engine = None
        if mode == "whisper":
            from faster_whisper import WhisperModel
            compute = "float16" if device == "cuda" else "int8"
            self._engine = WhisperModel("large-v3-turbo", device=device, compute_type=compute)
        elif mode == "parakeet":
            import nemo.collections.asr as nemo_asr
            self._engine = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3").to(device).eval()

    def score_or_relabel(self, wav_16k: np.ndarray, upstream_text: str, needs_relabel: bool = False) -> tuple[str, float | None]:
        if self.mode == "none":
            return upstream_text, None

        if self.mode == "whisper":
            segs, _ = self._engine.transcribe(wav_16k, language="pt", beam_size=1, vad_filter=False)
            t2_raw = " ".join(s.text.strip() for s in segs).strip()
        else:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_w = Path(tf.name)
            try:
                sf.write(str(tmp_w), wav_16k, SAMPLE_RATE, subtype="PCM_16")
                res = self._engine.transcribe([str(tmp_w)], batch_size=1, verbose=False)
                t2_raw = res[0].text if hasattr(res[0], "text") else str(res[0])
            finally:
                tmp_w.unlink(missing_ok=True)

        t2_tc = normalize_ptbr_truecase(t2_raw)
        if needs_relabel:
            return t2_tc, 0.0
        ref_e = normalize_ptbr_eval(upstream_text)
        hyp_e = normalize_ptbr_eval(t2_tc)
        cer = float(jiwer.cer(ref_e, hyp_e)) if ref_e else 1.0
        return upstream_text, round(cer, 4)


# ---------------------------------------------------------------------------
# 4. Streaming WebDataset Shard Writer + Incremental Private-HF Uploader
# ---------------------------------------------------------------------------

class WebDatasetShardWriter:
    """Packs surviving clips (`clip_id.<ext>` + `clip_id.json`) into ~250 MB `.tar` shards with HF upload resume."""

    def __init__(
        self,
        out_dir: Path,
        shard_max_bytes: int = 250 * 1024 * 1024,
        hf_repo: str = "",
        prefix: str = "ptbr_v2",
    ) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_max_bytes = int(shard_max_bytes)
        self.hf_repo = hf_repo.strip()
        self.prefix = prefix
        self.api = HfApi() if self.hf_repo else None
        self.state_path = out_dir / "prep_state.json"
        self.state = self._load_state()
        self.shard_idx = int(self.state.get("next_shard_idx", 0))
        self._tar: tarfile.TarFile | None = None
        self._cur_path: Path | None = None
        self._cur_bytes = 0
        self._cur_clips = 0
        self._cur_sec = 0.0
        self.completed_shards: list[dict] = list(self.state.get("completed_shards", []))

    def _load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"next_shard_idx": 0, "done_upstream_shards": [], "completed_shards": []}

    def mark_upstream_shard_done(self, shard_key: str) -> None:
        """Record a finished upstream parquet shard atomically in prep_state.json (fixes H1 resume!)."""
        done_list = self.state.setdefault("done_upstream_shards", [])
        if shard_key not in done_list:
            done_list.append(shard_key)
            self.save_state()

    def save_state(self) -> None:
        self.state["next_shard_idx"] = self.shard_idx
        self.state["completed_shards"] = self.completed_shards
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.state_path)

    def _open_new(self) -> None:
        self._cur_path = self.out_dir / f"{self.prefix}_{self.shard_idx:05d}.tar"
        self._tar = tarfile.open(self._cur_path, "w")
        self._cur_bytes = 0
        self._cur_clips = 0
        self._cur_sec = 0.0

    def add_clip(self, clip_id: str, audio_bytes: bytes, ext: str, meta: dict) -> None:
        if self._tar is None:
            self._open_new()
        meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")

        ti_a = tarfile.TarInfo(name=f"{clip_id}.{ext}")
        ti_a.size = len(audio_bytes)
        self._tar.addfile(ti_a, io.BytesIO(audio_bytes))

        ti_m = tarfile.TarInfo(name=f"{clip_id}.json")
        ti_m.size = len(meta_bytes)
        self._tar.addfile(ti_m, io.BytesIO(meta_bytes))

        self._cur_bytes += len(audio_bytes) + len(meta_bytes) + 1024
        self._cur_clips += 1
        self._cur_sec += float(meta.get("duration", 0.0))

        if self._cur_bytes >= self.shard_max_bytes:
            self.flush_shard()

    def flush_shard(self) -> dict | None:
        if self._tar is None or self._cur_path is None:
            return None
        self._tar.close()
        self._tar = None
        if self._cur_clips == 0:
            self._cur_path.unlink(missing_ok=True)
            return None
        rec = {
            "shard": self._cur_path.name,
            "path": str(self._cur_path),
            "n_clips": self._cur_clips,
            "hours": round(self._cur_sec / 3600.0, 4),
            "size_mib": round(self._cur_path.stat().st_size / (1024**2), 3),
            "uploaded_hf": False,
        }
        if self.api is not None and self.hf_repo:
            self.api.upload_file(
                path_or_fileobj=str(self._cur_path),
                path_in_repo=f"shards/{self._cur_path.name}",
                repo_id=self.hf_repo,
                repo_type="dataset",
            )
            rec["uploaded_hf"] = True
        self.completed_shards.append(rec)
        self.shard_idx += 1
        self.save_state()
        return rec


# ---------------------------------------------------------------------------
# 5. Streaming Source Iterators for ALL 7 Commercial-Safe Corpora (Fixes H1!)
# ---------------------------------------------------------------------------

def iter_hf_parquet_corpus(
    source_name: str,
    spec: dict,
    max_clips: int = 0,
    done_shards: set[str] | None = None,
    on_shard_done: Callable[[str], None] | None = None,
    tmp_dir: Path | None = None,
) -> Iterator[tuple[str, str, np.ndarray, int, str]]:
    """Generic streaming 1-parquet-shard-at-a-time iterator for HF commercial-safe speech corpora.

    Covers `yodas_granary`, `brspeech`, `cv22`, `fleurs_train`, `mls_relabel`, `cml_relabel`.
    Deletes each upstream parquet immediately after reading and invokes `on_shard_done(shard_key)`
    so interrupted runs resume at exact shard granularity.
    """
    api = HfApi()
    repo_id = spec["repo_id"]
    inc = tuple(s.lower() for s in spec.get("include_substrings", ()))
    exc = tuple(s.lower() for s in spec.get("exclude_substrings", ()))
    all_files = sorted(
        f for f in api.list_repo_files(repo_id, repo_type="dataset")
        if f.lower().endswith(".parquet")
        and all(tok in f.lower() for tok in inc)
        and not any(bad in f.lower() for bad in exc)
    )
    if not all_files:
        # Relax to any non-excluded parquet if repo layout differs
        all_files = sorted(
            f for f in api.list_repo_files(repo_id, repo_type="dataset")
            if f.lower().endswith(".parquet")
            and not any(bad in f.lower() for bad in exc)
        )

    yielded = 0
    work_dir = tmp_dir or Path(tempfile.mkdtemp(prefix=f"{source_name}_stream_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    text_candidates = spec.get("text_cols", ("text", "sentence", "transcript"))
    id_candidates = spec.get("id_cols", ("utt_id", "id", "path"))

    for shard_i, rel_path in enumerate(all_files):
        shard_key = f"{source_name}:{rel_path}"
        if done_shards is not None and shard_key in done_shards:
            continue
        local_p = Path(
            hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset", local_dir=str(work_dir))
        )
        finished_full_shard = True
        try:
            schema_names = set(pq.read_schema(str(local_p)).names)
            txt_col = next((c for c in text_candidates if c in schema_names), None)
            id_col = next((c for c in id_candidates if c in schema_names), None)
            if "audio" not in schema_names or txt_col is None:
                continue
            read_cols = ["audio", txt_col] + ([id_col] if id_col else [])
            tbl = pq.read_table(str(local_p), columns=read_cols)
            for idx in range(tbl.num_rows):
                raw_id = str(tbl[id_col][idx].as_py()) if id_col else f"s{shard_i:04d}_{idx:06d}"
                safe_id = "".join(c if c.isalnum() or c in "_-" else "_" for c in raw_id)[-64:]
                text = str(tbl[txt_col][idx].as_py() or "")
                aud = tbl["audio"][idx].as_py()
                if not aud or not aud.get("bytes"):
                    continue
                wav, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32", always_2d=False)
                yield shard_key, f"{source_name}_{safe_id}", wav, int(sr), text
                yielded += 1
                if max_clips > 0 and yielded >= max_clips:
                    finished_full_shard = False
                    return
        finally:
            local_p.unlink(missing_ok=True)
            if finished_full_shard and on_shard_done is not None:
                on_shard_done(shard_key)


def iter_ytc_granary_clips(
    ytc_audio_root: Path | None,
    max_clips: int = 0,
) -> Iterator[tuple[str, str, np.ndarray, int, str]]:
    """Stream `nvidia/Granary` `pt/ytc/pt_asr.jsonl` clips when local/mounted YTC audio root is provided."""
    if ytc_audio_root is None or not ytc_audio_root.exists():
        return
    url = "https://huggingface.co/datasets/nvidia/Granary/resolve/main/pt/ytc/pt_asr.jsonl"
    req = urllib.request.Request(url, headers={"User-Agent": "bemtevi-v2-prep/1.0"})
    yielded = 0
    with urllib.request.urlopen(req, timeout=30) as resp:
        for idx, raw_line in enumerate(resp):
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            r = json.loads(line)
            rel_aud = r.get("audio_filepath") or r.get("audio") or ""
            txt = r.get("text", "")
            if not rel_aud or not txt:
                continue
            ap = ytc_audio_root / rel_aud
            if not ap.exists():
                continue
            wav, sr = sf.read(str(ap), dtype="float32", always_2d=False)
            yield "ytc_granary:pt_asr.jsonl", f"ytc_{idx:08d}", wav, int(sr), txt
            yielded += 1
            if max_clips > 0 and yielded >= max_clips:
                return


def verify_ytc_granary_manifest(dedup: HeldoutDedupGuard, max_lines: int = 500) -> dict:
    url = "https://huggingface.co/datasets/nvidia/Granary/resolve/main/pt/ytc/pt_asr.jsonl"
    checked = clean = leaked = empty = 0
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "bemtevi-v2-prep/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            for raw_line in resp:
                if checked >= max_lines:
                    break
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                r = json.loads(line)
                txt = r.get("text", "")
                checked += 1
                reason = dedup.check_leakage(txt)
                if reason in ("exact_heldout", "substring_heldout"):
                    leaked += 1
                elif not normalize_ptbr_truecase(txt):
                    empty += 1
                else:
                    clean += 1
        return {"source": "nvidia/Granary:pt/ytc/pt_asr.jsonl", "checked": checked, "clean": clean, "leaked_dropped": leaked, "empty": empty, "status": "verified_live"}
    except Exception as e:
        return {"source": "nvidia/Granary:pt/ytc/pt_asr.jsonl", "status": f"unreachable ({e})"}


def run_cloud_prep(
    sources: list[str],
    out_dir: Path,
    data_dir: Path,
    teacher2_mode: str = "none",
    max_cer_t2: float = 0.15,
    shard_max_mb: int = 250,
    hf_repo: str = "",
    dry_run_clips: int = 0,
    ytc_audio_root: str = "",
) -> dict:
    for s in sources:
        sl = s.strip().lower()
        if any(bad in sl for bad in FORBIDDEN_CORPORA):
            raise ValueError(f"FORBIDDEN non-commercial corpus requested: {s!r}!")
        if sl not in COMMERCIAL_SAFE_SOURCES:
            raise ValueError(f"Unknown source {s!r}. Allowed commercial-safe sources: {sorted(COMMERCIAL_SAFE_SOURCES)}")

    t0 = time.perf_counter()
    dedup = HeldoutDedupGuard(data_dir=data_dir)
    scorer = DualTeacherScorer(mode=teacher2_mode)
    writer = WebDatasetShardWriter(
        out_dir=out_dir,
        shard_max_bytes=shard_max_mb * 1024 * 1024,
        hf_repo=hf_repo,
    )

    stats: dict[str, int | float | str | dict | list] = {
        "sources": sources,
        "teacher2": teacher2_mode,
        "heldout_exact_texts_loaded": len(dedup.exact_norms),
        "seen": 0,
        "kept": 0,
        "kept_sec": 0.0,
        "kept_by_source": {},
        "drop_reasons": {},
    }

    def _drop(reason: str) -> None:
        d = stats["drop_reasons"]
        d[reason] = int(d.get(reason, 0)) + 1

    def _process_stream(src_name: str, spec: dict, clip_iter: Iterator[tuple[str, str, np.ndarray, int, str]], max_keep: int) -> None:
        kept_src = 0
        for _, clip_id, wav, sr, raw_text in clip_iter:
            stats["seen"] = int(stats["seen"]) + 1
            leak_reason = dedup.check_leakage(raw_text)
            if leak_reason is not None:
                _drop(leak_reason)
                continue
            wav_16k = resample_to_16k(wav, sr)
            ok, reason, tc_text, qmeta = check_clip_quality(wav_16k, SAMPLE_RATE, raw_text)
            if not ok:
                _drop(reason)
                continue
            final_tc, cer_t2 = scorer.score_or_relabel(wav_16k, tc_text, needs_relabel=bool(spec.get("needs_relabel", False)))
            if cer_t2 is not None and cer_t2 > max_cer_t2:
                _drop("teacher2_cer_gt_thresh")
                continue
            audio_bytes, ext = encode_audio_opus(wav_16k)
            meta = {
                "clip_id": clip_id,
                "source": src_name,
                "license": spec["license"],
                "text": final_tc,
                "norm_text": normalize_ptbr_eval(final_tc),
                "duration": qmeta["dur"],
                "sr": SAMPLE_RATE,
                "codec": ext,
                "cer_t2": cer_t2,
                "quality": qmeta,
            }
            writer.add_clip(clip_id, audio_bytes, ext, meta)
            stats["kept"] = int(stats["kept"]) + 1
            kept_src += 1
            stats["kept_sec"] = round(float(stats["kept_sec"]) + float(qmeta["dur"]), 3)
            if max_keep > 0 and int(stats["kept"]) >= max_keep:
                break
        stats["kept_by_source"][src_name] = kept_src

    with tempfile.TemporaryDirectory(prefix="bemtevi_prep_") as tmp_s:
        tmp_dir = Path(tmp_s)
        done_set = set(writer.state.get("done_upstream_shards", []))
        target_kept = dry_run_clips if dry_run_clips > 0 else 0
        on_done = (lambda sk: writer.mark_upstream_shard_done(sk)) if target_kept == 0 else None

        for src in sources:
            sl = src.strip().lower()
            spec = COMMERCIAL_SAFE_SOURCES[sl]
            if sl == "ytc_granary":
                stats["ytc_granary_manifest_check"] = verify_ytc_granary_manifest(dedup, max_lines=250 if dry_run_clips else 2000)
                if ytc_audio_root:
                    _process_stream(sl, spec, iter_ytc_granary_clips(Path(ytc_audio_root), max_clips=0 if target_kept == 0 else target_kept * 4), target_kept)
                else:
                    stats["kept_by_source"][sl] = 0
            else:
                if target_kept > 0 and int(stats["kept"]) >= target_kept:
                    break
                stream = iter_hf_parquet_corpus(
                    sl,
                    spec,
                    max_clips=0 if target_kept == 0 else target_kept * 4,
                    done_shards=done_set,
                    on_shard_done=on_done,
                    tmp_dir=tmp_dir,
                )
                _process_stream(sl, spec, stream, target_kept)

    writer.flush_shard()
    stats["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    stats["kept_hours"] = round(float(stats["kept_sec"]) / 3600.0, 4)
    stats["shards"] = writer.completed_shards

    rep_p = out_dir / "prep_report.json"
    rep_p.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[CLOUD PREP DONE] {json.dumps(stats, indent=2, ensure_ascii=False)}", flush=True)
    return stats


def main() -> None:
    root = repo_root()
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", default=["yodas_granary", "ytc_granary"])
    p.add_argument("--out-dir", type=str, default=str(root / "phase4" / "scratch" / "dryrun_shards"))
    p.add_argument("--data-dir", type=str, default=str(root / "data"))
    p.add_argument("--teacher2", type=str, default="none", choices=["none", "parakeet", "whisper"])
    p.add_argument("--max-cer-t2", type=float, default=0.15)
    p.add_argument("--shard-max-mb", type=int, default=250)
    p.add_argument("--hf-repo", type=str, default="")
    p.add_argument("--ytc-audio-root", type=str, default="", help="Optional mounted root dir for YTC Granary raw audio")
    p.add_argument("--dry-run-clips", type=int, default=0, help="If >0, pack N real surviving clips for local dry-run")
    args = p.parse_args()

    run_cloud_prep(
        sources=args.sources,
        out_dir=Path(args.out_dir),
        data_dir=Path(args.data_dir),
        teacher2_mode=args.teacher2,
        max_cer_t2=args.max_cer_t2,
        shard_max_mb=args.shard_max_mb,
        hf_repo=args.hf_repo,
        dry_run_clips=args.dry_run_clips,
        ytc_audio_root=args.ytc_audio_root,
    )


if __name__ == "__main__":
    main()
