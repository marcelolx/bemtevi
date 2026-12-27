"""Bem-te-vi on-device CPU runtime (zero PyTorch required).

Automatically downloads the Bem-te-vi v2.0 champion `{2,4,8}`-bit MCKP ONNX bundle
(43.35 MiB, 97.9M params, true-case PT-BR with punctuation & digits), or optional
`w4a8` (55.23 MiB) and legacy `v1` (46.11 MiB + 3.23 MiB LM) bundles from Hugging Face
(`marcelolx/bemtevi`), with built-in pause-aware long-form chunking for multi-minute audio.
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
from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError
from scipy.signal import resample_poly

from bemtevi.frontend import NumpyLogMelFrontend
from bemtevi.lm import RNNTDecoder, SubwordNgramLM

SAMPLE_RATE = 16000
DEFAULT_HF_REPO = "marcelolx/bemtevi"
DEFAULT_VARIANT = "mckp75"

VARIANTS: dict[str, dict[str, str | None]] = {
    "mckp75": {
        "encoder": "v2/mckp75/encoder_mckp248.onnx",
        "decoder": "v2/mckp75/decoder_step_w4a8.onnx",
        "joint": "v2/mckp75/joint_out_w4a8.onnx",
        "tokenizer": "v2/tokenizer/ptbr_truecase_1536.model",
        "lm": "v2/lm/ptbr_truecase_4gram_lm.bin.gz",
    },
    "w4a8": {
        "encoder": "v2/w4a8/encoder_w4a8.onnx",
        "decoder": "v2/w4a8/decoder_step_w4a8.onnx",
        "joint": "v2/w4a8/joint_out_w4a8.onnx",
        "tokenizer": "v2/tokenizer/ptbr_truecase_1536.model",
        "lm": "v2/lm/ptbr_truecase_4gram_lm.bin.gz",
    },
    "v1": {
        "encoder": "onnx/encoder_w4a8.onnx",
        "decoder": "onnx/decoder_step_w4a8.onnx",
        "joint": "onnx/joint_out_w4a8.onnx",
        "tokenizer": "tokenizer/ptbr_unigram_1024.model",
        "lm": "lm/ptbr_subword_4gram_lm.bin.gz",
    },
}

VARIANT_DESCRIPTIONS: dict[str, str] = {
    "mckp75": "Bem-te-vi v2.0 97.9M {2,4,8}-bit MCKP (43.35 MiB, True-Case & Punctuation)",
    "w4a8": "Bem-te-vi v2.0 97.9M Uniform W4A8 (55.23 MiB, True-Case & Punctuation)",
    "v1": "Bem-te-vi v1.0 81.1M W4A8 Legacy (46.11 MiB + 3.23 MiB LM, Lowercase)",
}

# Legacy v1 alias preserved for backwards compatibility
MODEL_FILES = {k: str(v) for k, v in VARIANTS["v1"].items() if v is not None}


def download_weights(
    repo_id: str = DEFAULT_HF_REPO,
    local_dir: str | Path | None = None,
    include_lm: bool = True,
    variant: str = DEFAULT_VARIANT,
) -> dict[str, Path]:
    """Download Bem-te-vi ONNX weights, SentencePiece tokenizer, and optional PT-BR 4-gram LM from Hugging Face."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant!r} (expected one of {sorted(VARIANTS)})")
    spec = VARIANTS[variant]
    paths: dict[str, Path] = {}
    for k in ("encoder", "decoder", "joint", "tokenizer"):
        fn = spec[k]
        assert fn is not None
        p = hf_hub_download(
            repo_id=repo_id,
            filename=fn,
            local_dir=str(local_dir) if local_dir else None,
        )
        paths[k] = Path(p)

    lm_fn = spec.get("lm")
    if include_lm and lm_fn is not None:
        try:
            p = hf_hub_download(
                repo_id=repo_id,
                filename=lm_fn,
                local_dir=str(local_dir) if local_dir else None,
            )
            paths["lm"] = Path(p)
        except (EntryNotFoundError, HfHubHTTPError):
            # Optional LM (e.g. v2 runs zero-LM natively)
            pass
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
    max_chunk_sec: float = 20.0,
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


def _first_existing(candidates: list[Path | None]) -> Path | None:
    for c in candidates:
        if c is not None and c.exists():
            return c
    return None


def _resolve_local_bundle(
    md: Path,
    variant: str,
    tokenizer_path: str | Path | None = None,
    lm_path: str | Path | None = None,
    load_lm: bool = True,
) -> dict[str, Path]:
    spec = VARIANTS[variant]
    enc_name = Path(str(spec["encoder"])).name
    dec_name = Path(str(spec["decoder"])).name
    jnt_name = Path(str(spec["joint"])).name
    tok_name = Path(str(spec["tokenizer"])).name
    lm_name = Path(str(spec["lm"])).name if spec.get("lm") else None

    enc_p = _first_existing([
        md / enc_name,
        md / str(spec["encoder"]),
        md / "encoder_mckp248.onnx" if variant == "mckp75" else None,
        md / "encoder_w4a8.onnx",
    ])
    dec_p = _first_existing([md / dec_name, md / str(spec["decoder"]), md / "decoder_step_w4a8.onnx"])
    jnt_p = _first_existing([md / jnt_name, md / str(spec["joint"]), md / "joint_out_w4a8.onnx"])
    tok_p = _first_existing([
        Path(tokenizer_path) if tokenizer_path is not None else None,
        md / tok_name,
        md / str(spec["tokenizer"]),
        md.parent / tok_name,
        md.parent.parent / tok_name,
        Path(__file__).resolve().parents[2] / "phase4" / "tokenizer" / tok_name,
    ])
    if enc_p is None or dec_p is None or jnt_p is None or tok_p is None:
        raise FileNotFoundError(
            f"Incomplete local Bem-te-vi bundle in {md} (variant={variant!r}): "
            f"encoder={enc_p}, decoder={dec_p}, joint={jnt_p}, tokenizer={tok_p}"
        )

    paths: dict[str, Path] = {"encoder": enc_p, "decoder": dec_p, "joint": jnt_p, "tokenizer": tok_p}
    if load_lm:
        lm_cands: list[Path | None] = [Path(lm_path) if lm_path is not None else None]
        if lm_name:
            lm_cands.extend([md / lm_name, md / str(spec["lm"]), md.parent / lm_name])
        resolved_lm = _first_existing(lm_cands)
        if resolved_lm is not None:
            paths["lm"] = resolved_lm
    return paths


class BemTeVi:
    """High-level Brazilian Portuguese on-device ASR engine (ONNX Runtime, zero PyTorch).

    Variants:
      - ``"mckp75"`` (default): Bem-te-vi v2.0 97.9M `{2,4,8}`-bit MCKP champion (43.35 MiB, true-case + punctuation).
      - ``"w4a8"``: Bem-te-vi v2.0 97.9M uniform W4A8 flagship (55.23 MiB, true-case + punctuation).
      - ``"v1"``: Bem-te-vi v1.0 81.1M legacy W4A8 + 3.23 MiB LM (lowercase, unpunctuated).
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        repo_id: str = DEFAULT_HF_REPO,
        variant: str = DEFAULT_VARIANT,
        threads: int = 4,
        load_lm: bool = True,
        tokenizer_path: str | Path | None = None,
        lm_path: str | Path | None = None,
        lm_weight: float | None = None,
        ilm_weight: float | None = None,
        tok_bonus: float = 0.0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant!r} (expected one of {sorted(VARIANTS)})")
        self.variant = variant
        self.is_v2 = variant != "v1"

        if model_dir is not None:
            paths = _resolve_local_bundle(
                Path(model_dir),
                variant=variant,
                tokenizer_path=tokenizer_path,
                lm_path=lm_path,
                load_lm=load_lm,
            )
        else:
            paths = download_weights(repo_id=repo_id, include_lm=load_lm, variant=variant)
            if lm_path is not None and load_lm and Path(lm_path).exists():
                paths["lm"] = Path(lm_path)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.enc_sess = ort.InferenceSession(str(paths["encoder"]), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(paths["decoder"]), sess_options=opts, providers=["CPUExecutionProvider"])
        self.jnt_sess = ort.InferenceSession(str(paths["joint"]), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sp = spm.SentencePieceProcessor(model_file=str(paths["tokenizer"]))

        self.lm: SubwordNgramLM | None = None
        if load_lm and "lm" in paths:
            candidate_lm = SubwordNgramLM.load(paths["lm"])
            if candidate_lm.vocab_size == int(self.sp.get_piece_size()):
                self.lm = candidate_lm

        self.frontend = NumpyLogMelFrontend(n_mels=80)
        self.decoder = RNNTDecoder(self.dec_sess, self.jnt_sess, self.sp, lm=self.lm)

        self.default_lm_weight = (0.15 if self.is_v2 else 0.20) if lm_weight is None else float(lm_weight)
        self.default_ilm_weight = (0.10 if self.is_v2 else 0.15) if ilm_weight is None else float(ilm_weight)
        self.default_tok_bonus = float(tok_bonus)
        self.default_max_chunk_sec = 20.0 if self.is_v2 else 16.0

        self.bundle_mib = round(sum(paths[k].stat().st_size for k in ("encoder", "decoder", "joint")) / (1024**2), 2)
        self.lm_mib = round(paths["lm"].stat().st_size / (1024**2), 2) if self.lm is not None else 0.0
        self.description = VARIANT_DESCRIPTIONS[variant]

    def _encode_chunk(self, wav_chunk: np.ndarray) -> tuple[np.ndarray, int]:
        if len(wav_chunk) < 400:
            wav_chunk = np.pad(wav_chunk, (0, 400 - len(wav_chunk)))
        if not self.is_v2:
            # Preserve exact v1.0 preprocessing parity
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

    def _resolve_mode(self, mode: str) -> str:
        if mode == "auto":
            if self.lm is not None:
                return "beam_lm"
            return "greedy" if self.is_v2 else "beam"
        if mode == "beam_lm" and self.lm is None:
            return "beam"
        return mode

    def transcribe_array(
        self,
        wav_16k: np.ndarray,
        mode: str = "auto",
        max_chunk_sec: float | None = None,
        min_chunk_sec: float = 8.0,
        beam_size: int = 4,
        lm_weight: float | None = None,
        ilm_weight: float | None = None,
        tok_bonus: float | None = None,
    ) -> dict:
        """Transcribe a 16 kHz mono float32 waveform of any duration.

        mode:
          - "auto"   : Uses "beam_lm" when a compatible LM is loaded, else "greedy" (v2) / "beam" (v1).
          - "greedy" : Fastest greedy RNN-T decoding (34–38x RT on CPU for v2 MCKP75).
          - "beam"   : Pure RNN-T Modified Beam Search (beam=4, no external LM).
          - "beam_lm": Beam=4 + PT-BR 4-gram Subword LM + Zero-Encoder ILM.
        """
        t0 = time.perf_counter()
        eff_mode = self._resolve_mode(mode)
        eff_max_chunk = self.default_max_chunk_sec if max_chunk_sec is None else float(max_chunk_sec)
        dur = len(wav_16k) / float(SAMPLE_RATE)
        chunks = split_audio_at_pauses(wav_16k, SAMPLE_RATE, min_chunk_sec=min_chunk_sec, max_chunk_sec=eff_max_chunk)

        eff_lm_w = self.default_lm_weight if lm_weight is None else float(lm_weight)
        eff_ilm_w = self.default_ilm_weight if ilm_weight is None else float(ilm_weight)
        eff_tok_b = self.default_tok_bonus if tok_bonus is None else float(tok_bonus)

        out_chunks = []
        texts = []
        for s_t, e_t, seg in chunks:
            enc_proj, T_b = self._encode_chunk(seg)
            if eff_mode == "greedy":
                txt = self.decoder.decode_greedy(enc_proj, T_b)
            elif eff_mode == "beam":
                txt = self.decoder.decode_beam(enc_proj, T_b, beam_size=beam_size, lm_weight=0.0, ilm_weight=0.0)
            elif eff_mode == "beam_lm":
                txt = self.decoder.decode_beam(
                    enc_proj,
                    T_b,
                    beam_size=beam_size,
                    lm_weight=eff_lm_w if self.lm is not None else 0.0,
                    ilm_weight=eff_ilm_w if self.lm is not None else 0.0,
                    tok_bonus=eff_tok_b,
                )
            else:
                raise ValueError(f"Unknown mode: {mode!r} (expected 'auto', 'greedy', 'beam', or 'beam_lm')")
            if txt:
                texts.append(txt)
            out_chunks.append({"start_s": round(s_t, 2), "end_s": round(e_t, 2), "text": txt})

        wall = time.perf_counter() - t0
        return {
            "text": " ".join(texts).strip(),
            "variant": self.variant,
            "mode": eff_mode,
            "duration_sec": round(dur, 2),
            "wall_sec": round(wall, 3),
            "xrt": round(dur / max(1e-6, wall), 1),
            "n_chunks": len(out_chunks),
            "chunks": out_chunks,
        }

    def transcribe(
        self,
        audio: str | Path | bytes | np.ndarray,
        mode: str = "auto",
        max_chunk_sec: float | None = None,
    ) -> dict:
        """Transcribe an audio file path, raw bytes, or 16 kHz numpy array."""
        if isinstance(audio, np.ndarray):
            wav = np.ascontiguousarray(audio, dtype=np.float32)
        else:
            wav = load_audio_16k(audio)
        return self.transcribe_array(wav, mode=mode, max_chunk_sec=max_chunk_sec)
