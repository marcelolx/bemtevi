"""Pure-NumPy Slaney 80-bin Log-Mel frontend matching PyTorch training features bit-tight.

Zero PyTorch dependency required for on-device CPU inference.
"""

from __future__ import annotations

import numpy as np


def mel_filterbank_slaney(
    sr: int = 16000,
    n_fft: int = 400,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: float = 8000.0,
) -> np.ndarray:
    """Slaney-scale triangular Mel filterbank, shape (n_fft // 2 + 1, n_mels), float32."""
    def hz_to_mel(f: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep, f / f_sp)

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), m * f_sp)

    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    m_min = float(hz_to_mel(np.array([f_min]))[0])
    m_max = float(hz_to_mel(np.array([f_max]))[0])
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]

    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / np.maximum(f_diff[:-1][None, :], 1e-12)
    up = slopes[:, 2:] / np.maximum(f_diff[1:][None, :], 1e-12)
    fb = np.maximum(0.0, np.minimum(down, up))

    enorm = 2.0 / np.maximum(f_pts[2 : n_mels + 2] - f_pts[:n_mels], 1e-12)
    fb *= enorm[None, :]
    return fb.astype(np.float32)


class NumpyLogMelFrontend:
    """Padding-invariant normalized 80-bin Log-Mel extractor (matches torch.stft center=True, constant pad)."""

    def __init__(
        self,
        sr: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        win_length: int = 400,
        n_mels: int = 80,
    ) -> None:
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        # Periodic Hann window matching torch.hann_window(win_length, periodic=True)
        n = np.arange(win_length, dtype=np.float64)
        self.window = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / win_length)).astype(np.float32)
        self.mel_fb = mel_filterbank_slaney(sr, n_fft, n_mels)

    def __call__(self, wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Extract normalized log-Mel features from 1D float32 waveform (N,).

        Returns:
            feats: (1, T_mel, 80) float32
            mel_lens: (1,) int64
        """
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim != 1:
            wav = wav.reshape(-1)
        N = len(wav)
        pad = self.n_fft // 2
        padded = np.pad(wav, (pad, pad), mode="constant", constant_values=0.0)
        n_frames = 1 + (len(padded) - self.n_fft) // self.hop_length

        # Strided framing view (n_frames, n_fft)
        stride = padded.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(n_frames, self.n_fft),
            strides=(self.hop_length * stride, stride),
        )
        windowed = frames * self.window[None, :]
        spec = np.fft.rfft(windowed, n=self.n_fft, axis=-1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        mel = power @ self.mel_fb  # (T_mel, 80)
        log_mel = np.log(np.maximum(mel, 1e-6))

        mel_len = min(n_frames, N // self.hop_length + 1)
        valid = log_mel[:mel_len]
        mean = float(valid.mean())
        diff = valid - mean
        var = float((diff * diff).mean())
        normed = np.zeros_like(log_mel, dtype=np.float32)
        normed[:mel_len] = (diff / np.sqrt(var + 1e-5)).astype(np.float32)
        return normed[None, :, :], np.array([mel_len], dtype=np.int64)
