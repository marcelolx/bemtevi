"""Bem-te-vi on-device CPU runtime (zero PyTorch required).

Automatically downloads the compact W4A8 ONNX bundle (~46.1 MiB), SentencePiece tokenizer,
and optional 3.23 MiB PT-BR 4-gram LM from Hugging Face (`marcelolx/bemtevi`), with built-in
pause-aware long-form chunking (`<=16s` chunks) for multi-minute recordings.
"""

from __future__ import annotations

import io
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sentencepiece as spm
import soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly

from bemtevi.frontend import NumpyLogMelFrontend
from bemtevi.lm import RNNTDecoder, SubwordNgramLM

SAMPLE_RATE = 16000
DEFAULT_HF_REPO = "marcelolx/bemtevi"

MODEL_FILES = {
    "encoder": "onnx/encoder_w4a8.onnx",
    "decoder": "onnx/decoder_step_w4a8.onnx",
    "joint": "onnx/joint_out_w4a8.onnx",
    "tokenizer": "tokenizer/ptbr_unigram_1024.model",
    "lm": "lm/ptbr_subword_4gram_lm.bin.gz",
}


def download_weights(
    repo_id: str = DEFAULT_HF_REPO,
    local_dir: str | Path | None = None,
    include_lm: bool = True,
) -> dict[str, Path]:
    """Download Bem-te-vi ONNX W4A8 weights, tokenizer, and optional PT-BR 4-gram LM from Hugging Face."""
    keys = ["encoder", "decoder", "joint", "tokenizer"] + (["lm"] if include_lm else [])
    paths: dict[str, Path] = {}
    for k in keys:
        p = hf_hub_download(
            repo_id=repo_id,
            filename=MODEL_FILES[k],
            local_dir=str(local_dir) if local_dir else None,
        )
        paths[k] = Path(p)
    return paths


def _resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if sr == SAMPLE_RATE:
        return np.ascontiguousarray(wav, dtype=np.float32)
    g = math.gcd(sr, SAMPLE_RATE)
    up = SAMPLE_RATE // g
    down = sr // g
    return np.ascontiguousarray(resample_poly(wav, up, down).astype(np.float32))


def load_audio_16k(source: str | Path | bytes) -> np.ndarray:
    """Load an audio file path or raw bytes into 16 kHz mono float32 in [-1, 1]."""
    if isinstance(source, (bytes, bytearray)):
        wav, sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=False)
    else:
        wav, sr = sf.read(str(source), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = _resample_to_16k(wav, sr)
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 1.0:
        wav = wav / peak
    return wav


def split_audio_at_pauses(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    min_chunk_sec: float = 8.0,
    max_chunk_sec: float = 16.0,
    win_ms: float = 250.0,
    hop_ms: float = 50.0,
) -> list[tuple[float, float, np.ndarray]]:
    """Split arbitrarily long audio into <= max_chunk_sec chunks at the quietest natural pause."""
    n = len(wav)
    max_s = int(max_chunk_sec * sr)
    min_s = int(min_chunk_sec * sr)
    if n <= max_s:
        return [(0.0, n / sr, wav)]

    win = max(1, int(win_ms * sr / 1000.0))
    hop = max(1, int(hop_ms * sr / 1000.0))
    chunks: list[tuple[float, float, np.ndarray]] = []
    start = 0
    while start < n:
        if n - start <= max_s:
            chunks.append((start / sr, n / sr, wav[start:n]))
            break
        search_lo = start + min_s
        search_hi = min(n, start + max_s)
        best_cut = search_hi
        best_rms = float("inf")
        pos = search_lo
        while pos + win <= search_hi:
            seg = wav[pos : pos + win]
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            if rms < best_rms:
                best_rms = rms
                best_cut = pos + win // 2
            pos += hop
        chunks.append((start / sr, best_cut / sr, wav[start:best_cut]))
        start = best_cut
    return chunks


class BemTeVi:
    """High-level Brazilian Portuguese on-device ASR engine (ONNX Runtime W4A8, zero PyTorch)."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        repo_id: str = DEFAULT_HF_REPO,
        threads: int = 4,
        load_lm: bool = True,
    ) -> None:
        if model_dir is not None:
            md = Path(model_dir)
            # Support either flat export folder or HF repo layout
            enc_p = md / "encoder_w4a8.onnx" if (md / "encoder_w4a8.onnx").exists() else md / MODEL_FILES["encoder"]
            dec_p = md / "decoder_step_w4a8.onnx" if (md / "decoder_step_w4a8.onnx").exists() else md / MODEL_FILES["decoder"]
            jnt_p = md / "joint_out_w4a8.onnx" if (md / "joint_out_w4a8.onnx").exists() else md / MODEL_FILES["joint"]
            tok_p = md / "ptbr_unigram_1024.model" if (md / "ptbr_unigram_1024.model").exists() else md / MODEL_FILES["tokenizer"]
            lm_c1 = md / "ptbr_subword_4gram_lm.bin.gz"
            lm_c2 = md / MODEL_FILES["lm"]
            lm_p = lm_c1 if lm_c1.exists() else (lm_c2 if lm_c2.exists() else None)
            paths = {"encoder": enc_p, "decoder": dec_p, "joint": jnt_p, "tokenizer": tok_p}
            if load_lm and lm_p is not None and lm_p.exists():
                paths["lm"] = lm_p
        else:
            paths = download_weights(repo_id=repo_id, include_lm=load_lm)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.enc_sess = ort.InferenceSession(str(paths["encoder"]), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(paths["decoder"]), sess_options=opts, providers=["CPUExecutionProvider"])
        self.jnt_sess = ort.InferenceSession(str(paths["joint"]), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sp = spm.SentencePieceProcessor(model_file=str(paths["tokenizer"]))
        self.lm = SubwordNgramLM.load(paths["lm"]) if (load_lm and "lm" in paths) else None
        self.frontend = NumpyLogMelFrontend(n_mels=80)
        self.decoder = RNNTDecoder(self.dec_sess, self.jnt_sess, self.sp, pred_dim=512, lm=self.lm)

        self.bundle_mib = round(sum(paths[k].stat().st_size for k in ("encoder", "decoder", "joint")) / (1024**2), 2)
        self.lm_mib = round(paths["lm"].stat().st_size / (1024**2), 2) if self.lm is not None else 0.0

    def _encode_chunk(self, wav_chunk: np.ndarray) -> tuple[np.ndarray, int]:
        if len(wav_chunk) < 400:
            wav_chunk = np.pad(wav_chunk, (0, 400 - len(wav_chunk)))
        abs_w = np.abs(wav_chunk)
        nz = np.flatnonzero(abs_w > 1e-4)
        if len(nz) > 0:
            pad_s = int(0.10 * SAMPLE_RATE)
            lo = max(0, int(nz[0]) - pad_s)
            hi = min(len(wav_chunk), int(nz[-1]) + pad_s)
            wav_chunk = wav_chunk[lo:hi]
        if np.any(wav_chunk == 0.0):
            rng = np.random.default_rng(0)
            wav_chunk = (wav_chunk + rng.normal(0.0, 2e-4, size=len(wav_chunk))).astype(np.float32)
        feats, ml = self.frontend(wav_chunk)
        enc_proj, enc_lens = self.enc_sess.run(None, {"feats": feats, "mel_lens": ml})
        return enc_proj, int(enc_lens[0])

    def transcribe_array(
        self,
        wav_16k: np.ndarray,
        mode: str = "beam_lm",
        max_chunk_sec: float = 16.0,
        min_chunk_sec: float = 8.0,
    ) -> dict:
        """Transcribe a 16 kHz mono float32 waveform of any duration.

        mode:
          - "beam_lm": Beam=4 + 3.23 MiB PT-BR 4-gram LM (0.20) + Zero-Encoder ILM (0.15) [Best WER]
          - "beam"   : Pure RNN-T Beam=4, no external LM (46.1 MiB)
          - "greedy" : Fastest greedy RNN-T decoding (~39x RT)
        """
        t0 = time.perf_counter()
        dur = len(wav_16k) / float(SAMPLE_RATE)
        chunks = split_audio_at_pauses(wav_16k, SAMPLE_RATE, min_chunk_sec=min_chunk_sec, max_chunk_sec=max_chunk_sec)

        out_chunks = []
        texts = []
        for s_t, e_t, seg in chunks:
            enc_proj, T_b = self._encode_chunk(seg)
            if mode == "greedy":
                txt = self.decoder.decode_greedy(enc_proj, T_b)
            elif mode == "beam":
                txt = self.decoder.decode_beam(enc_proj, T_b, beam_size=4, lm_weight=0.0, ilm_weight=0.0)
            elif mode == "beam_lm":
                lm_w = 0.20 if self.lm is not None else 0.0
                ilm_w = 0.15 if self.lm is not None else 0.0
                txt = self.decoder.decode_beam(enc_proj, T_b, beam_size=4, lm_weight=lm_w, ilm_weight=ilm_w)
            else:
                raise ValueError(f"Unknown mode: {mode!r} (expected 'beam_lm', 'beam', or 'greedy')")
            if txt:
                texts.append(txt)
            out_chunks.append({"start_s": round(s_t, 2), "end_s": round(e_t, 2), "text": txt})

        wall = time.perf_counter() - t0
        return {
            "text": " ".join(texts).strip(),
            "duration_sec": round(dur, 2),
            "wall_sec": round(wall, 3),
            "xrt": round(dur / max(1e-6, wall), 1),
            "n_chunks": len(out_chunks),
            "chunks": out_chunks,
        }

    def transcribe(
        self,
        audio: str | Path | bytes | np.ndarray,
        mode: str = "beam_lm",
        max_chunk_sec: float = 16.0,
    ) -> dict:
        """Transcribe an audio file path, raw bytes, or 16 kHz numpy array."""
        if isinstance(audio, np.ndarray):
            wav = np.ascontiguousarray(audio, dtype=np.float32)
        else:
            wav = load_audio_16k(audio)
        return self.transcribe_array(wav, mode=mode, max_chunk_sec=max_chunk_sec)
