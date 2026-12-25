"""Gate 4.1C / Step 4.2A: Production Streaming Commercial-Safe PT-BR Cleaner & Opus WebDataset Packer.

Zero `whistle_ptbr` imports; strictly commercial-safe licenses only (`CC0`, `CC-BY-3.0`, `CC-BY-4.0`, `Apache-2.0`).
Explicitly forbids NC/non-commercial corpora (`CORAA`, `NURC-SP`, `CETUC`, `TEDx`, `Emilia` core).

Upgrades for Runpod Step 4.2A (12k-15k h production speed & <15 GB peak disk):
1. `yodas_granary` targets the full `13,180h` `data/pt*/ast/` sentence split (2,084 shards, `CC-BY-3.0`);
   `yodas_granary_asr` optionally adds the `245h` `asr_only` split.
2. `ytc_granary` (`806.5h`), `cv22` (`train`), `fleurs_train`, `mls_relabel`, `cml_relabel`, and `brspeech`
   all stream embedded-audio parquet shards directly (1 shard at a time, deleted immediately after reading).
3. In-process `soundfile` `OGG/OPUS` encoding first (zero `ffmpeg` subprocess-per-clip overhead!) with
   `ThreadPoolExecutor` parallel encoding (~100x faster than spawning ffmpeg per utterance).
4. True batched GPU cross-family Teacher-2 scoring (`score_batch(wavs, texts, batch_size=64)`) directly
   on in-memory float32 waveforms (zero temp `.wav` files!) for `nvidia/parakeet-tdt-0.6b-v3` (Apache-2.0)
   or `faster-whisper` (`large-v3-turbo`).
5. Zero-disk-bloat incremental private-HF upload: auto-creates private HF dataset repo, pulls prior
   `prep_state.json` from HF on resume, deletes each local `.tar` shard immediately after verified HF
   upload (peak disk < 15 GB for 15,000h!), and supports `--runpod-terminate-on-exit`.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import queue
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.request
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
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

# Strictly commercial-safe corpus registry (zero NC / research-only / GPL / AGPL sources!)
COMMERCIAL_SAFE_SOURCES: dict[str, dict] = {
    "yodas_granary": {
        "repo_id": "espnet/yodas-granary",
        "license": "CC-BY-3.0",
        "needs_relabel": False,
        "text_cols": ("text",),
        "id_cols": ("utt_id",),
        "include_substrings": ("data/pt", "/ast/"),
        "exclude_substrings": ("/test", "/validation", "/dev"),
    },
    "yodas_granary_asr": {
        "repo_id": "espnet/yodas-granary",
        "license": "CC-BY-3.0",
        "needs_relabel": False,
        "text_cols": ("text",),
        "id_cols": ("utt_id",),
        "include_substrings": ("data/pt", "/asr_only/"),
        "exclude_substrings": ("/test", "/validation", "/dev"),
    },
    "ytc_granary": {
        "repo_id": "opedromartins/ASR-datasets-ptbr",
        "license": "CC-BY-4.0",
        "needs_relabel": False,
        "text_cols": ("transcription", "text"),
        "id_cols": ("audio_filename", "utt_id", "id"),
        "include_substrings": ("youtube-commons-granary/", "train"),
        "exclude_substrings": ("test", "validation", "val", "dev"),
    },
    "brspeech": {
        "repo_id": "freds0/BRSpeech",
        "license": "CC-BY-4.0",
        "needs_relabel": False,
        "text_cols": ("text", "transcription", "sentence"),
        "id_cols": ("filepath", "id", "utt_id", "path"),
        "include_substrings": ("train",),
        "exclude_substrings": ("test", "validation", "val", "dev"),
    },
    "cv22": {
        "repo_id": "opedromartins/ASR-datasets-ptbr",
        "license": "CC0-1.0",
        "needs_relabel": False,
        "text_cols": ("transcription", "sentence", "text"),
        "id_cols": ("audio_filename", "path", "id"),
        "include_substrings": ("common-voice-22/", "train"),
        "exclude_substrings": ("test", "validation", "val", "dev", "invalidated"),
    },
    "fleurs_train": {
        "repo_id": "opedromartins/ASR-datasets-ptbr",
        "license": "CC-BY-4.0",
        "needs_relabel": False,
        "text_cols": ("transcription", "raw_transcription", "text"),
        "id_cols": ("audio_filename", "id", "path"),
        "include_substrings": ("fleurs/", "train"),
        "exclude_substrings": ("test", "validation", "dev"),
    },
    "mls_relabel": {
        "repo_id": "opedromartins/ASR-datasets-ptbr",
        "license": "CC-BY-4.0",
        "needs_relabel": True,
        "text_cols": ("transcription", "transcript", "text"),
        "id_cols": ("audio_filename", "file", "id"),
        "include_substrings": ("mls/", "train"),
        "exclude_substrings": ("test", "dev", "validation"),
    },
    "cml_relabel": {
        "repo_id": "opedromartins/ASR-datasets-ptbr",
        "license": "CC-BY-4.0",
        "needs_relabel": True,
        "text_cols": ("transcription", "text", "transcript"),
        "id_cols": ("audio_filename", "id", "client_id"),
        "include_substrings": ("cml/", "train"),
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
                    if nt:
                        self.exact_norms.add(nt)
        if not self.exact_norms:
            fallback = repo_root() / "phase4" / "heldout_dedup_texts.json"
            if fallback.exists():
                for nt in json.loads(fallback.read_text(encoding="utf-8")).get("exact_norms", []):
                    if nt:
                        self.exact_norms.add(nt)
        if not self.exact_norms:
            raise RuntimeError("HeldoutDedupGuard loaded 0 held-out texts! Refusing to run without leakage guard.")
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
# 2. Fast Acoustic & Text Quality Filters + In-Process 16 kHz Opus Encoding
# ---------------------------------------------------------------------------

def resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = np.asarray(wav, dtype=np.float32)
    if sr == SAMPLE_RATE:
        return wav
    g = math.gcd(int(sr), SAMPLE_RATE)
    return resample_poly(wav, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)


def check_clip_quality(wav: np.ndarray, sr: int, raw_text: str, needs_relabel: bool = False) -> tuple[bool, str, str, dict]:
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

    if needs_relabel:
        return True, "ok", "", {
            "dur": round(dur, 3),
            "peak": round(peak, 4),
            "rms": round(rms, 4),
            "clipped_frac": round(clipped_frac, 5),
            "cps": 0.0,
        }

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


def encode_audio_fast(wav_16k: np.ndarray, codec: str = "vorbis") -> tuple[bytes, str]:
    """Encode 16 kHz mono float32 waveform in-process via libsndfile.

    Benchmarked on Runpod A40 (8 threads):
      - `vorbis` (OGG/VORBIS): ~2,163x RT, ~14-18 MiB/hr (21.4x faster than libsndfile OGG/OPUS!)
      - `flac`   (FLAC/PCM16): ~10,156x RT, ~95 MiB/hr (lossless)
      - `opus`   (OGG/OPUS):   ~101x RT, ~11 MiB/hr (libsndfile complexity=10)
    """
    wav_c = np.clip(np.asarray(wav_16k, dtype=np.float32), -1.0, 1.0)
    order = (
        (("OGG", "VORBIS", "ogg"), ("FLAC", "PCM_16", "flac"), ("OGG", "OPUS", "opus"))
        if codec == "vorbis"
        else (("FLAC", "PCM_16", "flac"), ("OGG", "VORBIS", "ogg"))
        if codec == "flac"
        else (("OGG", "OPUS", "opus"), ("OGG", "VORBIS", "ogg"), ("FLAC", "PCM_16", "flac"))
    )
    for fmt, subtype, ext in order:
        try:
            buf = io.BytesIO()
            sf.write(buf, wav_c, SAMPLE_RATE, format=fmt, subtype=subtype)
            return buf.getvalue(), ext
        except Exception:
            continue
    raise RuntimeError(f"No audio encoder available for codec={codec!r}!")


def encode_audio_opus(wav_16k: np.ndarray) -> tuple[bytes, str]:
    return encode_audio_fast(wav_16k, codec="vorbis")


# ---------------------------------------------------------------------------
# 3. Batched GPU Cross-Family Dual-Teacher Consensus Scorer
# ---------------------------------------------------------------------------

class DualTeacherScorer:
    """Batched GPU Teacher-2 scorer (`parakeet` = nvidia/parakeet-tdt-0.6b-v3, `whisper` = faster-whisper, `none`)."""

    def __init__(self, mode: str = "none", device: str = "cuda", batch_size: int = 64) -> None:
        assert mode in ("none", "parakeet", "whisper"), f"Unsupported teacher2 mode: {mode}"
        self.mode = mode
        self.device = device
        self.batch_size = int(batch_size)
        self._calls = 0
        self._engine = None
        if mode == "whisper":
            from faster_whisper import WhisperModel
            compute = "float16" if device == "cuda" else "int8"
            self._engine = WhisperModel("large-v3-turbo", device=device, compute_type=compute)
        elif mode == "parakeet":
            import torch
            import nemo.collections.asr as nemo_asr
            from omegaconf import open_dict
            model = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
            # Disable CUDA-graph TDT greedy decoder (known illegal memory access on CUDA 12.8+/PyTorch 2.8 w/ variable batch sizes)
            try:
                with open_dict(model.cfg.decoding):
                    if hasattr(model.cfg.decoding, "greedy"):
                        model.cfg.decoding.greedy.use_cuda_graph_decoder = False
                model.change_decoding_strategy(model.cfg.decoding)
            except Exception as e:
                print(f"[prep] Note: could not disable cuda_graph_decoder: {e}", flush=True)
            if device == "cuda" and torch.cuda.is_available():
                model = model.to("cuda")
            model.eval()
            self._engine = model

    def score_batch(
        self,
        wavs_16k: list[np.ndarray],
        upstream_texts: list[str],
        needs_relabel: bool = False,
    ) -> list[tuple[str, float | None]]:
        n = len(wavs_16k)
        if n == 0:
            return []
        if self.mode == "none":
            return [(t, None) for t in upstream_texts]

        t2_raws: list[str] = []
        if self.mode == "parakeet":
            import torch
            # Sort by length inside batch to minimize padding waste, then unsort
            order = sorted(range(n), key=lambda i: len(wavs_16k[i]))
            sorted_wavs = [wavs_16k[i] for i in order]
            sorted_raws: list[str] = []
            use_bf16 = (self.device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                for off in range(0, n, self.batch_size):
                    chunk = sorted_wavs[off : off + self.batch_size]
                    hyps = self._engine.transcribe(chunk, batch_size=len(chunk), verbose=False)
                    for h in hyps:
                        sorted_raws.append(h.text if hasattr(h, "text") else str(h))
            t2_raws = [""] * n
            for pos, orig_i in enumerate(order):
                t2_raws[orig_i] = sorted_raws[pos]
            self._calls += 1
            if self._calls % 400 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            for w in wavs_16k:
                segs, _ = self._engine.transcribe(w, language="pt", beam_size=1, vad_filter=False)
                t2_raws.append(" ".join(s.text.strip() for s in segs).strip())

        out: list[tuple[str, float | None]] = []
        for up_txt, raw2 in zip(upstream_texts, t2_raws):
            t2_tc = normalize_ptbr_truecase(raw2)
            if needs_relabel:
                out.append((t2_tc, 0.0 if t2_tc else 1.0))
            else:
                ref_e = normalize_ptbr_eval(up_txt)
                hyp_e = normalize_ptbr_eval(t2_tc)
                cer = float(jiwer.cer(ref_e, hyp_e)) if ref_e else 1.0
                out.append((up_txt, round(cer, 4)))
        return out

    def score_or_relabel(self, wav_16k: np.ndarray, upstream_text: str, needs_relabel: bool = False) -> tuple[str, float | None]:
        return self.score_batch([wav_16k], [upstream_text], needs_relabel=needs_relabel)[0]


# ---------------------------------------------------------------------------
# 4. Zero-Disk-Bloat WebDataset Shard Writer + Private-HF Resume Sync
# ---------------------------------------------------------------------------

class WebDatasetShardWriter:
    """Packs surviving clips (`clip_id.<ext>` + `clip_id.json`) into ~250 MB `.tar` shards with HF upload & disk cleanup."""

    def __init__(
        self,
        out_dir: Path,
        shard_max_bytes: int = 250 * 1024 * 1024,
        hf_repo: str = "",
        prefix: str = "ptbr_v2",
        delete_after_upload: bool = True,
    ) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_max_bytes = int(shard_max_bytes)
        self.hf_repo = hf_repo.strip()
        self.prefix = prefix
        self.delete_after_upload = bool(delete_after_upload)
        self.api = HfApi() if self.hf_repo else None
        self.state_filename = "prep_state.json" if prefix == "ptbr_v2" else f"prep_state_{prefix}.json"
        self.state_path = out_dir / self.state_filename

        if self.api is not None and self.hf_repo:
            self.api.create_repo(repo_id=self.hf_repo, repo_type="dataset", private=True, exist_ok=True)
            # Pull remote state json if local state is missing (seamless Pod resume!)
            if not self.state_path.exists():
                try:
                    dl = hf_hub_download(repo_id=self.hf_repo, filename=self.state_filename, repo_type="dataset")
                    shutil.copy2(dl, self.state_path)
                    print(f"[prep] Resumed {self.state_filename} from hf://{self.hf_repo}", flush=True)
                except Exception:
                    pass

        self.state = self._load_state()
        self.shard_idx = int(self.state.get("next_shard_idx", 0))
        self._tar: tarfile.TarFile | None = None
        self._cur_path: Path | None = None
        self._cur_bytes = 0
        self._cur_clips = 0
        self._cur_sec = 0.0
        self.completed_shards: list[dict] = list(self.state.get("completed_shards", []))
        self._shards_since_state_push = 0
        self._state_lock = threading.Lock()
        self._pending_upstream_shards: list[str] = []
        self._upload_sem = threading.Semaphore(2)
        self._upload_pool = ThreadPoolExecutor(max_workers=1) if (self.api is not None and self.hf_repo) else None
        self._upload_futs: list[Future] = []
        self._start_t = time.perf_counter()
        self._start_hours = sum(float(s.get("hours", 0.0)) for s in self.completed_shards)

    def _load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"next_shard_idx": 0, "done_upstream_shards": [], "completed_shards": []}

    def mark_upstream_shard_done(self, shard_key: str) -> None:
        with self._state_lock:
            if self._upload_pool is not None:
                if shard_key not in self._pending_upstream_shards:
                    self._pending_upstream_shards.append(shard_key)
                return
            done_list = self.state.setdefault("done_upstream_shards", [])
            if shard_key not in done_list:
                done_list.append(shard_key)
                self._save_state_locked(push_hf=False)

    def _save_state_locked(self, push_hf: bool = False, next_idx: int | None = None) -> None:
        self.state["next_shard_idx"] = int(self.shard_idx if next_idx is None else next_idx)
        self.state["completed_shards"] = self.completed_shards
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.state_path)
        if push_hf and self.api is not None and self.hf_repo:
            for attempt in range(3):
                try:
                    self.api.upload_file(
                        path_or_fileobj=str(self.state_path),
                        path_in_repo=self.state_filename,
                        repo_id=self.hf_repo,
                        repo_type="dataset",
                    )
                    break
                except Exception as e:
                    if attempt == 2:
                        raise
                    print(f"[prep] HF state upload retry {attempt+1}/3: {e}", flush=True)
                    time.sleep(5 * (attempt + 1))

    def save_state(self, push_hf: bool = False) -> None:
        with self._state_lock:
            self._save_state_locked(push_hf=push_hf)

    def _check_upload_errors(self) -> None:
        still: list[Future] = []
        for f in self._upload_futs:
            if f.done():
                f.result()
            else:
                still.append(f)
        self._upload_futs = still

    def wait_uploads(self) -> None:
        for f in self._upload_futs:
            f.result()
        self._upload_futs.clear()
        if self._upload_pool is not None:
            self._upload_pool.shutdown(wait=True)
            self._upload_pool = None
        # Flush any trailing upstream shards that completed right at the end
        with self._state_lock:
            if self._pending_upstream_shards:
                done_list = self.state.setdefault("done_upstream_shards", [])
                for sk in self._pending_upstream_shards:
                    if sk not in done_list:
                        done_list.append(sk)
                self._pending_upstream_shards.clear()
                self._save_state_locked(push_hf=False)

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

    def _commit_uploaded_shard(self, rec: dict, done_upstream: list[str], next_idx: int) -> None:
        with self._state_lock:
            self.completed_shards.append(rec)
            if done_upstream:
                done_list = self.state.setdefault("done_upstream_shards", [])
                for sk in done_upstream:
                    if sk not in done_list:
                        done_list.append(sk)
            self._shards_since_state_push += 1
            push_now = self._shards_since_state_push >= 5
            if push_now:
                self._shards_since_state_push = 0
            self._save_state_locked(push_hf=push_now, next_idx=next_idx)
            tot_h = sum(float(s["hours"]) for s in self.completed_shards)
            wall_hr = max(1e-6, (time.perf_counter() - self._start_t) / 3600.0)
            rate_h = (tot_h - self._start_hours) / wall_hr
            print(
                f"[prep] Flushed {rec['shard']} ({rec['n_clips']} clips, {rec['hours']:.2f}h, {rec['size_mib']:.1f} MiB, "
                f"hf={rec['uploaded_hf']}) | cumulative={tot_h:.1f}h across {len(self.completed_shards)} shards "
                f"| rate={rate_h:.0f} aud_h/hr",
                flush=True,
            )

    def flush_shard(self) -> dict | None:
        if self._tar is None or self._cur_path is None:
            return None
        self._tar.close()
        self._tar = None
        cur_path = self._cur_path
        self._cur_path = None
        if self._cur_clips == 0:
            cur_path.unlink(missing_ok=True)
            return None
        size_mib = round(cur_path.stat().st_size / (1024**2), 3)
        rec = {
            "shard": cur_path.name,
            "path": str(cur_path),
            "n_clips": self._cur_clips,
            "hours": round(self._cur_sec / 3600.0, 4),
            "size_mib": size_mib,
            "uploaded_hf": False,
        }
        with self._state_lock:
            next_idx = self.shard_idx + 1
            self.shard_idx = next_idx
            done_upstream = list(self._pending_upstream_shards)
            self._pending_upstream_shards.clear()

        if self._upload_pool is not None and self.api is not None and self.hf_repo:
            self._check_upload_errors()
            self._upload_sem.acquire()

            def _do_upload(p: Path, r: dict, up_keys: list[str], n_idx: int) -> None:
                try:
                    for attempt in range(3):
                        try:
                            self.api.upload_file(
                                path_or_fileobj=str(p),
                                path_in_repo=f"shards/{p.name}",
                                repo_id=self.hf_repo,
                                repo_type="dataset",
                            )
                            r["uploaded_hf"] = True
                            break
                        except Exception as e:
                            if attempt == 2:
                                raise
                            print(f"[prep] HF upload retry {attempt+1}/3 for {p.name}: {e}", flush=True)
                            time.sleep(5 * (attempt + 1))
                    if r["uploaded_hf"] and self.delete_after_upload:
                        p.unlink(missing_ok=True)
                    self._commit_uploaded_shard(r, up_keys, n_idx)
                finally:
                    self._upload_sem.release()

            self._upload_futs.append(self._upload_pool.submit(_do_upload, cur_path, rec, done_upstream, next_idx))
            return rec

        self._commit_uploaded_shard(rec, done_upstream, next_idx)
        return rec


# ---------------------------------------------------------------------------
# 5. Streaming Parquet Batch Iterator (1 Upstream Shard at a Time)
# ---------------------------------------------------------------------------

def iter_hf_parquet_raw_batches(
    source_name: str,
    spec: dict,
    batch_size: int = 256,
    max_clips: int = 0,
    done_shards: set[str] | None = None,
    tmp_dir: Path | None = None,
    max_shards: int = 0,
    prefetch_shards: int = 2,
    shard_start: int = 0,
    shard_end: int = 0,
) -> Iterator[tuple[list[tuple[str, str, bytes, str]], str | None]]:
    """Yield `(raw_batch, completed_shard_key)` streaming 1 upstream parquet at a time with 2-shard prefetch."""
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
    if shard_start > 0 or shard_end > 0:
        all_files = all_files[shard_start : (shard_end if shard_end > 0 else None)]
    if max_shards > 0:
        all_files = all_files[:max_shards]
    print(
        f"[prep] Source '{source_name}' ({repo_id}): {len(all_files)} upstream parquet shards queued "
        f"(slice={shard_start}:{shard_end if shard_end > 0 else 'end'})",
        flush=True,
    )

    yielded = 0
    work_dir = tmp_dir or Path(tempfile.mkdtemp(prefix=f"{source_name}_stream_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    text_candidates = spec.get("text_cols", ("text", "transcription", "sentence", "transcript"))
    id_candidates = spec.get("id_cols", ("utt_id", "audio_filename", "filepath", "id", "path"))

    todo = [
        (shard_i, rel_path, f"{source_name}:{rel_path}")
        for shard_i, rel_path in enumerate(all_files)
        if not (done_shards is not None and f"{source_name}:{rel_path}" in done_shards)
    ]

    def _download_shard(rel_path: str, shard_key: str) -> Path | None:
        for attempt in range(3):
            try:
                return Path(
                    hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset", local_dir=str(work_dir))
                )
            except Exception as e:
                if attempt == 2:
                    print(f"[prep] WARN skipping {shard_key} after 3 download errors: {e}", flush=True)
                else:
                    time.sleep(5 * (attempt + 1))
        return None

    pf_k = max(1, int(prefetch_shards))
    with ThreadPoolExecutor(max_workers=pf_k) as dl_pool:
        q_futs: deque[tuple[int, str, str, Future]] = deque()
        next_enq = 0
        while next_enq < min(len(todo), pf_k):
            si, rp, sk = todo[next_enq]
            q_futs.append((si, rp, sk, dl_pool.submit(_download_shard, rp, sk)))
            next_enq += 1

        while q_futs:
            shard_i, rel_path, shard_key, fut = q_futs.popleft()
            if next_enq < len(todo):
                si, rp, sk = todo[next_enq]
                q_futs.append((si, rp, sk, dl_pool.submit(_download_shard, rp, sk)))
                next_enq += 1

            local_p = fut.result()
            if local_p is None or not local_p.exists():
                continue

            finished_full_shard = True
            pf = None
            try:
                schema_names = set(pq.read_schema(str(local_p)).names)
                txt_col = next((c for c in text_candidates if c in schema_names), None)
                id_col = next((c for c in id_candidates if c in schema_names), None)
                if "audio" not in schema_names or txt_col is None:
                    yield [], shard_key
                    continue
                read_cols = ["audio", txt_col] + ([id_col] if id_col else [])
                pf = pq.ParquetFile(str(local_p))
                buf: list[tuple[str, str, bytes, str]] = []
                row_base = 0
                for rg_idx in range(pf.num_row_groups):
                    tbl = pf.read_row_group(rg_idx, columns=read_cols)
                    aud_list = tbl["audio"].to_pylist()
                    txt_list = tbl[txt_col].to_pylist()
                    id_list = tbl[id_col].to_pylist() if id_col else None
                    for i in range(len(aud_list)):
                        aud = aud_list[i]
                        if not aud or not aud.get("bytes"):
                            continue
                        raw_id = str(id_list[i]) if id_list is not None else f"s{shard_i:04d}_{row_base + i:06d}"
                        safe_id = "".join(c if c.isalnum() or c in "_-" else "_" for c in raw_id)[-64:]
                        text = str(txt_list[i] or "")
                        buf.append((shard_key, f"{source_name}_{safe_id}", aud["bytes"], text))
                        yielded += 1
                        if len(buf) >= batch_size:
                            yield buf, None
                            buf = []
                        if max_clips > 0 and yielded >= max_clips:
                            if buf:
                                yield buf, None
                                buf = []
                            finished_full_shard = False
                            return
                    row_base += len(aud_list)
                yield buf, shard_key
            finally:
                if pf is not None:
                    try:
                        pf.close()
                    except Exception:
                        pass
                    del pf
                try:
                    local_p.unlink(missing_ok=True)
                except OSError:
                    pass
                if not finished_full_shard:
                    break


def iter_hf_parquet_batches(
    source_name: str,
    spec: dict,
    batch_size: int = 128,
    max_clips: int = 0,
    done_shards: set[str] | None = None,
    on_shard_done: Callable[[str], None] | None = None,
    tmp_dir: Path | None = None,
    max_shards: int = 0,
) -> Iterator[list[tuple[str, str, np.ndarray, int, str]]]:
    """Back-compat decoded parquet batch iterator."""
    gen = iter_hf_parquet_raw_batches(
        source_name,
        spec,
        batch_size=batch_size,
        max_clips=max_clips,
        done_shards=done_shards,
        tmp_dir=tmp_dir,
        max_shards=max_shards,
    )
    try:
        for raw_batch, done_sk in gen:
            out: list[tuple[str, str, np.ndarray, int, str]] = []
            for sk, cid, aud_bytes, txt in raw_batch:
                try:
                    wav, sr = sf.read(io.BytesIO(aud_bytes), dtype="float32", always_2d=False)
                except Exception:
                    continue
                out.append((sk, cid, wav, int(sr), txt))
            if out:
                yield out
            if done_sk is not None and on_shard_done is not None:
                on_shard_done(done_sk)
    finally:
        gen.close()


def _runpod_shutdown(terminate: bool = True) -> None:
    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not pod_id or not api_key:
        print("[prep] Runpod auto-shutdown skipped (RUNPOD_POD_ID or RUNPOD_API_KEY unset).", flush=True)
        return
    url = f"https://rest.runpod.io/v1/pods/{pod_id}" + ("" if terminate else "/stop")
    method = "DELETE" if terminate else "POST"
    req = urllib.request.Request(
        url,
        data=(None if terminate else b"{}"),
        method=method,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "bemtevi-v2-prep/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            print(f"[prep] Runpod {method} {url} -> HTTP {resp.status}", flush=True)
    except Exception as e:
        print(f"[prep] Runpod shutdown error: {e}", flush=True)


def run_cloud_prep(
    sources: list[str],
    out_dir: Path,
    data_dir: Path,
    teacher2_mode: str = "none",
    teacher2_batch_size: int = 64,
    max_cer_t2: float = 0.15,
    shard_max_mb: int = 250,
    hf_repo: str = "",
    dry_run_clips: int = 0,
    max_hours: float = 0.0,
    num_encode_workers: int = 8,
    delete_after_upload: bool = True,
    max_shards_per_source: int = 0,
    codec: str = "vorbis",
    prefix: str = "ptbr_v2",
    shard_start: int = 0,
    shard_end: int = 0,
) -> dict:
    for s in sources:
        sl = s.strip().lower()
        if any(bad in sl for bad in FORBIDDEN_CORPORA):
            raise ValueError(f"FORBIDDEN non-commercial corpus requested: {s!r}!")
        if sl not in COMMERCIAL_SAFE_SOURCES:
            raise ValueError(f"Unknown source {s!r}. Allowed commercial-safe sources: {sorted(COMMERCIAL_SAFE_SOURCES)}")

    t0 = time.perf_counter()
    dedup = HeldoutDedupGuard(data_dir=data_dir)
    scorer = DualTeacherScorer(mode=teacher2_mode, batch_size=teacher2_batch_size)
    writer = WebDatasetShardWriter(
        out_dir=out_dir,
        shard_max_bytes=shard_max_mb * 1024 * 1024,
        hf_repo=hf_repo,
        prefix=prefix,
        delete_after_upload=delete_after_upload,
    )

    prior_hours = sum(s.get("hours", 0.0) for s in writer.completed_shards)
    prior_clips = sum(s.get("n_clips", 0) for s in writer.completed_shards)
    stats: dict = {
        "sources": sources,
        "teacher2": teacher2_mode,
        "heldout_exact_texts_loaded": len(dedup.exact_norms),
        "seen": 0,
        "kept": prior_clips,
        "kept_sec": round(prior_hours * 3600.0, 3),
        "kept_by_source": {},
        "drop_reasons": {},
    }

    stats_lock = threading.Lock()

    def _drop(reason: str, n: int = 1) -> None:
        with stats_lock:
            d = stats["drop_reasons"]
            d[reason] = int(d.get(reason, 0)) + n

    stop_event = threading.Event()
    worker_errors: list[BaseException] = []
    decode_workers = max(2, min(4, num_encode_workers))
    encode_workers = max(2, min(6, num_encode_workers))

    with (
        tempfile.TemporaryDirectory(prefix="bemtevi_prep_", ignore_cleanup_errors=True) as tmp_s,
        ThreadPoolExecutor(max_workers=decode_workers) as decode_pool,
        ThreadPoolExecutor(max_workers=encode_workers) as encode_pool,
    ):
        tmp_dir = Path(tmp_s)
        done_set = set(writer.state.get("done_upstream_shards", []))
        target_kept = dry_run_clips if dry_run_clips > 0 else 0
        q_in: queue.Queue = queue.Queue(maxsize=2)
        q_out: queue.Queue = queue.Queue(maxsize=2)

        def _decode_one(item: tuple[str, str, bytes, str], needs_relabel: bool):
            _, clip_id, aud_bytes, raw_text = item
            if not needs_relabel:
                leak_reason = dedup.check_leakage(raw_text)
                if leak_reason is not None:
                    return (False, leak_reason, None)
            try:
                wav, sr = sf.read(io.BytesIO(aud_bytes), dtype="float32", always_2d=False)
            except Exception:
                return (False, "audio_decode_error", None)
            wav_16k = resample_to_16k(wav, int(sr))
            ok, reason, tc_text, qmeta = check_clip_quality(wav_16k, SAMPLE_RATE, raw_text, needs_relabel=needs_relabel)
            if not ok:
                return (False, reason, None)
            return (True, "ok", (clip_id, wav_16k, tc_text, qmeta))

        def _producer() -> None:
            try:
                for src in sources:
                    if stop_event.is_set():
                        break
                    sl = src.strip().lower()
                    spec = COMMERCIAL_SAFE_SOURCES[sl]
                    needs_relabel = bool(spec.get("needs_relabel", False))
                    if needs_relabel and teacher2_mode == "none":
                        print(f"[prep] Skipping '{sl}' because needs_relabel=True and teacher2_mode='none'.", flush=True)
                        with stats_lock:
                            stats["kept_by_source"][sl] = 0
                        continue
                    with stats_lock:
                        stats["kept_by_source"].setdefault(sl, 0)
                    gen = iter_hf_parquet_raw_batches(
                        sl,
                        spec,
                        batch_size=max(64, teacher2_batch_size * 2),
                        max_clips=0 if target_kept == 0 else target_kept * 6,
                        done_shards=done_set,
                        tmp_dir=tmp_dir,
                        max_shards=max_shards_per_source,
                        prefetch_shards=2,
                        shard_start=shard_start,
                        shard_end=shard_end,
                    )
                    try:
                        for raw_batch, done_sk in gen:
                            if stop_event.is_set():
                                break
                            cand_ids: list[str] = []
                            cand_wavs: list[np.ndarray] = []
                            cand_texts: list[str] = []
                            cand_qmetas: list[dict] = []
                            if raw_batch:
                                with stats_lock:
                                    stats["seen"] = int(stats["seen"]) + len(raw_batch)
                                results = list(decode_pool.map(lambda it: _decode_one(it, needs_relabel), raw_batch))
                                for ok, reason, payload in results:
                                    if not ok:
                                        _drop(reason)
                                    elif payload is not None:
                                        cid, w16, tct, qm = payload
                                        cand_ids.append(cid)
                                        cand_wavs.append(w16)
                                        cand_texts.append(tct)
                                        cand_qmetas.append(qm)
                            if cand_wavs or done_sk is not None:
                                while not stop_event.is_set():
                                    try:
                                        q_in.put((sl, spec["license"], needs_relabel, cand_ids, cand_wavs, cand_texts, cand_qmetas, done_sk), timeout=0.5)
                                        break
                                    except queue.Full:
                                        continue
                    finally:
                        gen.close()
            except BaseException as e:
                worker_errors.append(e)
                stop_event.set()
            finally:
                q_in.put(None)

        def _consumer() -> None:
            try:
                while True:
                    pkg = q_out.get()
                    if pkg is None:
                        break
                    sl, lic, keep_ids, keep_wavs, keep_texts, keep_cers, keep_qmetas, done_sk = pkg
                    if keep_wavs and not stop_event.is_set():
                        encoded = list(encode_pool.map(lambda w: encode_audio_fast(w, codec=codec), keep_wavs))
                        for k in range(len(keep_wavs)):
                            audio_bytes, ext = encoded[k]
                            final_tc = keep_texts[k]
                            qmeta = keep_qmetas[k]
                            meta = {
                                "clip_id": keep_ids[k],
                                "source": sl,
                                "license": lic,
                                "text": final_tc,
                                "norm_text": normalize_ptbr_eval(final_tc),
                                "duration": qmeta["dur"],
                                "sr": SAMPLE_RATE,
                                "codec": ext,
                                "cer_t2": keep_cers[k],
                                "quality": qmeta,
                            }
                            writer.add_clip(keep_ids[k], audio_bytes, ext, meta)
                            with stats_lock:
                                stats["kept"] = int(stats["kept"]) + 1
                                stats["kept_by_source"][sl] = int(stats["kept_by_source"].get(sl, 0)) + 1
                                stats["kept_sec"] = round(float(stats["kept_sec"]) + float(qmeta["dur"]), 3)
                                cur_kept = int(stats["kept"])
                                cur_hrs = float(stats["kept_sec"]) / 3600.0
                            if (target_kept > 0 and cur_kept >= target_kept) or (max_hours > 0 and cur_hrs >= max_hours):
                                stop_event.set()
                                break
                    if done_sk is not None and target_kept == 0 and not stop_event.is_set():
                        writer.mark_upstream_shard_done(done_sk)
            except BaseException as e:
                worker_errors.append(e)
                stop_event.set()

        t_prod = threading.Thread(target=_producer, name="prep-producer", daemon=True)
        t_cons = threading.Thread(target=_consumer, name="prep-consumer", daemon=True)
        t_prod.start()
        t_cons.start()

        try:
            while True:
                item = q_in.get()
                if item is None:
                    break
                if stop_event.is_set():
                    continue
                sl, lic, needs_relabel, cand_ids, cand_wavs, cand_texts, cand_qmetas, done_sk = item
                keep_ids: list[str] = []
                keep_wavs: list[np.ndarray] = []
                keep_texts: list[str] = []
                keep_cers: list[float | None] = []
                keep_qmetas: list[dict] = []

                if cand_wavs:
                    scored = scorer.score_batch(cand_wavs, cand_texts, needs_relabel=needs_relabel)
                    for j, (final_tc, cer_t2) in enumerate(scored):
                        if not final_tc:
                            _drop("empty_t2_text")
                            continue
                        if needs_relabel:
                            leak_r = dedup.check_leakage(final_tc)
                            if leak_r is not None:
                                _drop(leak_r)
                                continue
                            dur_j = float(cand_qmetas[j]["dur"])
                            cps_j = len(final_tc) / max(1e-6, dur_j)
                            if cps_j < 3.0 or cps_j > 28.0:
                                _drop("chars_per_sec_out_of_range")
                                continue
                            cand_qmetas[j]["cps"] = round(cps_j, 2)
                        if cer_t2 is not None and cer_t2 > max_cer_t2:
                            _drop("teacher2_cer_gt_thresh")
                            continue
                        keep_ids.append(cand_ids[j])
                        keep_wavs.append(cand_wavs[j])
                        keep_texts.append(final_tc)
                        keep_cers.append(cer_t2)
                        keep_qmetas.append(cand_qmetas[j])

                if keep_wavs or done_sk is not None:
                    while not stop_event.is_set():
                        try:
                            q_out.put((sl, lic, keep_ids, keep_wavs, keep_texts, keep_cers, keep_qmetas, done_sk), timeout=0.5)
                            break
                        except queue.Full:
                            continue
        except BaseException:
            stop_event.set()
            while True:
                try:
                    q_in.get_nowait()
                except queue.Empty:
                    break
            raise
        finally:
            try:
                q_out.put(None, timeout=30.0)
            except queue.Full:
                stop_event.set()
            t_cons.join(timeout=300.0)
            t_prod.join(timeout=60.0)

        if worker_errors:
            raise worker_errors[0]

    writer.flush_shard()
    writer.wait_uploads()
    writer.save_state(push_hf=True)
    stats["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    stats["kept_hours"] = round(float(stats["kept_sec"]) / 3600.0, 4)
    stats["shards"] = writer.completed_shards
    report_name = "prep_report.json" if prefix == "ptbr_v2" else f"prep_report_{prefix}.json"
    report_p = out_dir / report_name
    report_p.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    if writer.api is not None and writer.hf_repo:
        writer.api.upload_file(
            path_or_fileobj=str(report_p),
            path_in_repo=report_name,
            repo_id=writer.hf_repo,
            repo_type="dataset",
        )
    print(f"PREP_COMPLETE hours={stats['kept_hours']} shards={len(writer.completed_shards)} elapsed={stats['elapsed_sec']}s", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 4.1C / Step 4.2A Commercial-Safe PT-BR Opus WebDataset Cleaner")
    ap.add_argument(
        "--sources",
        nargs="+",
        default=["yodas_granary", "ytc_granary", "brspeech", "cv22", "fleurs_train", "mls_relabel", "cml_relabel"],
    )
    ap.add_argument("--out-dir", type=Path, default=repo_root() / "phase4" / "scratch" / "dryrun_shards")
    ap.add_argument("--data-dir", type=Path, default=repo_root() / "data")
    ap.add_argument("--teacher2", choices=("none", "parakeet", "whisper"), default="none")
    ap.add_argument("--teacher2-batch-size", type=int, default=64)
    ap.add_argument("--max-cer-t2", type=float, default=0.15)
    ap.add_argument("--shard-max-mb", type=int, default=250)
    ap.add_argument("--hf-repo", type=str, default="")
    ap.add_argument("--dry-run-clips", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=0.0)
    ap.add_argument("--encode-workers", type=int, default=8)
    ap.add_argument("--codec", choices=("vorbis", "opus", "flac"), default="vorbis")
    ap.add_argument("--keep-local-shards", action="store_true")
    ap.add_argument("--max-shards-per-source", type=int, default=0)
    ap.add_argument("--prefix", type=str, default="ptbr_v2")
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--shard-end", type=int, default=0)
    ap.add_argument("--runpod-terminate-on-exit", action="store_true")
    args = ap.parse_args()

    try:
        stats = run_cloud_prep(
            sources=args.sources,
            out_dir=args.out_dir,
            data_dir=args.data_dir,
            teacher2_mode=args.teacher2,
            teacher2_batch_size=args.teacher2_batch_size,
            max_cer_t2=args.max_cer_t2,
            shard_max_mb=args.shard_max_mb,
            hf_repo=args.hf_repo,
            dry_run_clips=args.dry_run_clips,
            max_hours=args.max_hours,
            num_encode_workers=args.encode_workers,
            delete_after_upload=not args.keep_local_shards,
            max_shards_per_source=args.max_shards_per_source,
            codec=args.codec,
            prefix=args.prefix,
            shard_start=args.shard_start,
            shard_end=args.shard_end,
        )
        print(json.dumps({k: v for k, v in stats.items() if k != "shards"}, indent=2, ensure_ascii=False))
    finally:
        if args.runpod_terminate_on_exit:
            _runpod_shutdown(terminate=True)


if __name__ == "__main__":
    main()
