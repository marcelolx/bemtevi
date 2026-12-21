"""Disjoint, strictly length-preserving noisy view generator for Phase 1.6B (`SIGReg + SADL`).

Guarantees:
1. STRICTLY length-preserving (`len(out) == len(wav)`) and direct-path aligned (zero group delay /
   zero sample shift) so `frames_clean == frames_noisy` holds identically across every clip.
2. DISJOINT DSP family from `whistle_ptbr/augment.py::speaker_eval` (which uses FFT Butterworth
   bandpass + exponential synthetic RIR + 1/f pink/brown/white noise):
   - Zero-phase parametric biquad peaking/notch EQ (`scipy.signal.sosfiltfilt` -> exact 0 phase delay)
   - Direct-path-locked sparse multi-tap acoustic comb reflections (`y[n] = x[n] + sum a_m x[n - d_m]`,
     with direct path locked at delay=0, cropped strictly to `len(wav)`)
   - Band-limited AM-modulated speech-band chatter noise + 60Hz mains hum harmonics + sporadic soft clicks
   - Optional mu-law 8-bit telephony companding distortion + random gain jitter
"""

from __future__ import annotations

import math
import numpy as np
from scipy import signal


def _biquad_peaking_sos(sr: int, f0: float, q: float, gain_db: float) -> np.ndarray:
    """Standard RBJ Audio EQ Cookbook peaking biquad in SOS format."""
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
    """2-3 zero-phase biquad peaking/notch filters (exact zero group delay -> zero frame shift)."""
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
    """Direct-path-locked sparse comb reflections (delay=0 weight=1.0; strictly causal taps cropped to len(wav))."""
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
    """Speech-band AM-modulated babble-like noise + 60Hz Brazil mains hum harmonics (disjoint from 1/f noise)."""
    n = len(wav)
    t = np.arange(n, dtype=np.float32) / float(sr)

    # 1. Band-limited noise (300 - 3400 Hz) modulated by syllabic 3-7 Hz envelope (simulates background speech/babble)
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

    # 2. Optional Brazil 60Hz mains hum + 120Hz/180Hz harmonics (45% prob)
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
    """8-bit mu-law companding quantization (zero delay, simulates telephony/low-bitrate mic)."""
    x = np.clip(wav, -1.0, 1.0)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / math.log1p(mu)
    yq = np.round(y * 127.0) / 127.0
    x_rec = np.sign(yq) * ((1.0 + mu) ** np.abs(yq) - 1.0) / mu
    return x_rec.astype(np.float32)


def make_disjoint_noisy_view(wav: np.ndarray, sr: int = 16000, rng: np.random.Generator | None = None) -> np.ndarray:
    """Generate a strictly length-preserving, direct-path-aligned noisy view disjoint from `speaker_eval`."""
    if rng is None:
        rng = np.random.default_rng()
    orig_len = len(wav)
    out = wav.astype(np.float32, copy=True)

    # Always apply at least additive noise or EQ so noisy view genuinely differs from clean view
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

