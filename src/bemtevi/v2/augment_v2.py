"""Self-contained acoustic augmentations for bemtevi v2 (zero external repo imports).

Two strictly DISJOINT DSP families:
1. Training augmentation (`make_disjoint_noisy_view`):
   - Zero-phase parametric biquad peaking/notch EQ (`scipy.signal.sosfiltfilt`)
   - Direct-path-locked sparse multi-tap comb reflections
   - Speech-band AM-modulated babble noise + 60Hz Brazil mains hum harmonics
   - 8-bit mu-law telephony companding + gain jitter
2. Held-out speaker-playback evaluation (`augment_speaker_eval`):
   - Exact self-contained port of the `speaker_eval` DSP family (FFT Butterworth bandpass
     + spectral tilt + exponential synthetic RIR + 1/f pink/brown/white room noise)
     used for unseen robustness evaluation (`val_spk`).
"""

from __future__ import annotations

import math
import numpy as np
from scipy import signal


# ---------------------------------------------------------------------------
# 1. Training Augmentation (Disjoint DSP Family, Strictly Length-Preserving)
# ---------------------------------------------------------------------------

def _biquad_peaking_sos(sr: int, f0: float, q: float, gain_db: float) -> np.ndarray:
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / float(sr)
    alpha = math.sin(w0) / (2.0 * max(0.2, q))
    cos_w0 = math.cos(w0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _apply_zero_phase_parametric_eq(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    if len(wav) < 64:
        return wav
    n_bands = int(rng.integers(2, 4))
    sos_list = []
    for _ in range(n_bands):
        f0 = float(np.exp(rng.uniform(math.log(220.0), math.log(4800.0))))
        q = float(rng.uniform(0.8, 3.5))
        gain_db = float(rng.uniform(-9.0, 9.0))
        sos_list.append(_biquad_peaking_sos(sr, f0, q, gain_db))
    sos = np.vstack(sos_list)
    out = signal.sosfiltfilt(sos, wav.astype(np.float64)).astype(np.float32)
    rms_in = float(np.sqrt(np.mean(wav * wav) + 1e-10))
    rms_out = float(np.sqrt(np.mean(out * out) + 1e-10))
    return (out * (rms_in / rms_out)).astype(np.float32)


def _apply_direct_aligned_multitap_echo(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    n = len(wav)
    out = wav.astype(np.float32).copy()
    n_taps = int(rng.integers(3, 7))
    for _ in range(n_taps):
        delay = int(rng.uniform(0.015, 0.140) * sr)
        if 0 < delay < n:
            atten = float(rng.uniform(0.08, 0.28)) * (1.0 if rng.random() < 0.5 else -1.0)
            out[delay:] += atten * wav[: n - delay]
    rms_in = float(np.sqrt(np.mean(wav * wav) + 1e-10))
    rms_out = float(np.sqrt(np.mean(out * out) + 1e-10))
    return (out * (rms_in / rms_out)).astype(np.float32)


def _apply_disjoint_additive_noise(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    n = len(wav)
    t = np.arange(n, dtype=np.float32) / float(sr)
    raw = rng.standard_normal(n).astype(np.float64)
    bp_lo = float(rng.uniform(250.0, 500.0))
    bp_hi = float(rng.uniform(2400.0, 4200.0))
    sos_bp = signal.butter(2, [bp_lo, bp_hi], btype="bandpass", fs=sr, output="sos")
    band_noise = signal.sosfilt(sos_bp, raw).astype(np.float32)

    mod_f1 = float(rng.uniform(2.5, 6.5))
    mod_f2 = float(rng.uniform(0.4, 1.8))
    ph1 = float(rng.uniform(0.0, 2.0 * math.pi))
    ph2 = float(rng.uniform(0.0, 2.0 * math.pi))
    env = (0.55 + 0.30 * np.sin(2.0 * math.pi * mod_f1 * t + ph1) + 0.15 * np.sin(2.0 * math.pi * mod_f2 * t + ph2)).astype(np.float32)
    noise = band_noise * np.clip(env, 0.1, 1.5)

    if rng.random() < 0.45:
        hum_f = float(rng.uniform(59.5, 60.5))
        hum_ph = float(rng.uniform(0.0, 2.0 * math.pi))
        hum = (
            0.6 * np.sin(2.0 * math.pi * hum_f * t + hum_ph)
            + 0.3 * np.sin(2.0 * math.pi * 2.0 * hum_f * t + 1.7 * hum_ph)
            + 0.1 * np.sin(2.0 * math.pi * 3.0 * hum_f * t + 2.3 * hum_ph)
        ).astype(np.float32)
        hum_rms = float(np.sqrt(np.mean(hum * hum) + 1e-10))
        noi_rms = float(np.sqrt(np.mean(noise * noise) + 1e-10))
        noise = noise + hum * (float(rng.uniform(0.2, 0.6)) * noi_rms / hum_rms)

    rms_sig = float(np.sqrt(np.mean(wav * wav) + 1e-10))
    rms_noi = float(np.sqrt(np.mean(noise * noise) + 1e-10))
    snr_db = float(rng.uniform(8.0, 26.0))
    scale = (rms_sig / rms_noi) / (10.0 ** (snr_db / 20.0))
    return (wav + noise * scale).astype(np.float32)


def _apply_mulaw_codec(wav: np.ndarray, mu: float = 255.0) -> np.ndarray:
    x = np.clip(wav, -1.0, 1.0)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / math.log1p(mu)
    yq = np.round(y * 127.0) / 127.0
    x_rec = np.sign(yq) * ((1.0 + mu) ** np.abs(yq) - 1.0) / mu
    return x_rec.astype(np.float32)


def make_disjoint_noisy_view(wav: np.ndarray, sr: int = 16000, rng: np.random.Generator | None = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    orig_len = len(wav)
    out = wav.astype(np.float32, copy=True)

    did_any = False
    if rng.random() < 0.70:
        out = _apply_zero_phase_parametric_eq(out, sr, rng)
        did_any = True
    if rng.random() < 0.55:
        out = _apply_direct_aligned_multitap_echo(out, sr, rng)
        did_any = True
    if (rng.random() < 0.85) or (not did_any):
        out = _apply_disjoint_additive_noise(out, sr, rng)
    if rng.random() < 0.30:
        out = _apply_mulaw_codec(out)

    gain = float(10.0 ** (rng.uniform(-10.0, 4.0) / 20.0))
    out = np.clip(out * gain, -1.0, 1.0).astype(np.float32)
    assert len(out) == orig_len, f"Length changed: {orig_len} -> {len(out)}"
    return out


# ---------------------------------------------------------------------------
# 2. Held-Out Unseen Speaker-Playback Evaluation DSP (Bit-Exact Port)
# ---------------------------------------------------------------------------

def _apply_room_reverb_eval(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    rt60 = float(rng.uniform(0.10, 0.45))
    rir_len = int(sr * min(0.32, rt60))
    if rir_len < 64:
        return wav
    t = np.arange(rir_len, dtype=np.float32) / float(sr)
    decay = np.exp(-6.907755 * t / max(0.05, rt60)).astype(np.float32)
    tail = rng.standard_normal(rir_len).astype(np.float32) * decay
    tail = np.convolve(tail, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
    tail_norm = float(np.sqrt(np.sum(tail * tail) + 1e-12))
    wet = float(rng.uniform(0.15, 0.45))
    rir = tail * (wet / tail_norm)
    rir[0] += 1.0
    for _ in range(int(rng.integers(2, 5))):
        d = int(rng.uniform(0.005, 0.035) * sr)
        if d < rir_len:
            rir[d] += float(rng.uniform(-0.35, 0.35))
    n_fft = 1 << (len(wav) + rir_len - 1).bit_length()
    out = np.fft.irfft(np.fft.rfft(wav, n=n_fft) * np.fft.rfft(rir, n=n_fft), n=n_fft)[: len(wav)]
    rms_in = float(np.sqrt(np.mean(wav * wav) + 1e-10))
    rms_out = float(np.sqrt(np.mean(out * out) + 1e-10))
    return (out * (rms_in / rms_out)).astype(np.float32)


def _apply_speaker_eq_eval(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    n = len(wav)
    n_fft = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(wav, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr).astype(np.float32)
    hp = float(rng.uniform(100.0, 450.0))
    hp_resp = 1.0 / np.sqrt(1.0 + (hp / np.maximum(freqs, 1.0)) ** 4)
    lp = float(rng.uniform(3200.0, 6800.0))
    lp_resp = 1.0 / np.sqrt(1.0 + (freqs / lp) ** 4)
    tilt_db = float(rng.uniform(-3.0, 3.0))
    norm_f = np.log2(np.maximum(freqs, 100.0) / 1000.0)
    tilt = 10.0 ** (tilt_db * np.clip(norm_f, -2.5, 2.5) / 40.0)
    resp = (hp_resp * lp_resp * tilt).astype(np.float32)
    out = np.fft.irfft(spec * resp, n=n_fft)[:n]
    rms_in = float(np.sqrt(np.mean(wav * wav) + 1e-10))
    rms_out = float(np.sqrt(np.mean(out * out) + 1e-10))
    return (out * (rms_in / rms_out)).astype(np.float32)


def _colored_noise_eval(n: int, color: str, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float32)
    if color == "white":
        return white
    n_fft = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(white, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft)
    freqs[0] = 1.0
    if color == "pink":
        spec = spec / np.sqrt(freqs)
    else:
        spec = spec / np.maximum(freqs, 1e-3)
    return np.fft.irfft(spec, n=n_fft)[:n].astype(np.float32)


def _apply_ambient_noise_eval(wav: np.ndarray, rng: np.random.Generator, snr_range: tuple[float, float] = (16.0, 22.0)) -> np.ndarray:
    n = len(wav)
    color = ("pink", "brown", "white")[int(rng.integers(0, 3))]
    noise = _colored_noise_eval(n, color, rng)
    if rng.random() < 0.30:
        env_len = max(4, n // 4000)
        env = np.interp(
            np.linspace(0.0, 1.0, n, dtype=np.float32),
            np.linspace(0.0, 1.0, env_len, dtype=np.float32),
            rng.uniform(0.2, 1.8, size=env_len).astype(np.float32),
        )
        noise = noise * env
    rms_sig = float(np.sqrt(np.mean(wav * wav) + 1e-10))
    rms_noi = float(np.sqrt(np.mean(noise * noise) + 1e-10))
    snr_db = float(rng.uniform(snr_range[0], snr_range[1]))
    scale = (rms_sig / rms_noi) / (10.0 ** (snr_db / 20.0))
    return (wav + noise * scale).astype(np.float32)


def augment_speaker_eval(wav: np.ndarray, sr: int = 16000, rng: np.random.Generator | None = None) -> np.ndarray:
    """Deterministic laptop-speaker -> room-reverb -> mic + colored noise evaluation degradation."""
    if rng is None:
        rng = np.random.default_rng()
    out = _apply_speaker_eq_eval(wav, sr, rng)
    out = _apply_room_reverb_eval(out, sr, rng)
    out = _apply_ambient_noise_eval(out, rng, snr_range=(16.0, 22.0))
    out = out * float(10.0 ** (rng.uniform(-6.0, -1.0) / 20.0))
    return np.clip(out, -1.0, 1.0).astype(np.float32)
