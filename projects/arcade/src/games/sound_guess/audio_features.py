"""Audio preprocessing, quality checks and feature extraction (numpy + scipy only).

Pipeline:  raw samples -> preprocess (mono, DC removal, trim silence, fixed length,
normalise) -> frames -> log-mel spectrogram -> MFCCs + a few spectral/temporal
statistics -> one fixed-length feature vector for a scikit-learn classifier.

MFCCs are computed here directly (mel filterbank + DCT) so the project does not
need librosa/numba, which are heavy and often a pain to install.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.fft import dct

from src import config as C

N_FFT = 512
HOP = 256
N_MELS = 40
N_MFCC = 20
FEATURE_DIM = N_MFCC * 3 + 7  # mfcc mean/std/delta-std + centroid(2) zcr(2) rms(2) active(1)
MIN_PEAK = 0.01          # below this the clip is "too quiet"
CLIP_LEVEL = 0.99
MAX_CLIPPED_FRACTION = 0.01
MIN_ACTIVE_SECONDS = 0.12
_EPS = 1e-10


@dataclass(frozen=True)
class AudioQuality:
    ok: bool
    problem: str | None
    peak: float
    rms: float
    clipped_fraction: float
    active_seconds: float


def _to_mono(samples: np.ndarray) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return np.nan_to_num(x.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)


def _frame_rms(x: np.ndarray, frame: int) -> np.ndarray:
    n = len(x) // frame
    if n == 0:
        return np.array([float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0])
    return np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1))


def _activity_threshold(rms: np.ndarray) -> float:
    return max(0.1 * float(rms.max()), 1e-4) if len(rms) else 1e-4


def active_seconds(samples: np.ndarray, sample_rate: int = C.AUDIO_SAMPLE_RATE) -> float:
    x = _to_mono(samples)
    frame = max(1, sample_rate // 100)  # 10 ms
    rms = _frame_rms(x, frame)
    if rms.max() < 1e-4:
        return 0.0
    return float(np.sum(rms > _activity_threshold(rms)) * frame / sample_rate)


def check_quality(samples: np.ndarray, sample_rate: int = C.AUDIO_SAMPLE_RATE) -> AudioQuality:
    """Detect silence, very quiet recordings, clipping and too-short sounds."""
    x = _to_mono(samples)
    if len(x) == 0:
        return AudioQuality(False, "Empty recording.", 0.0, 0.0, 0.0, 0.0)
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x ** 2)))
    clipped = float(np.mean(np.abs(x) >= CLIP_LEVEL))
    secs = active_seconds(x, sample_rate)
    problem = None
    if peak < MIN_PEAK:
        problem = "I could not hear anything. Move closer to the microphone and try again."
    elif clipped > MAX_CLIPPED_FRACTION:
        problem = "The recording is distorted (too loud). Move back a little and try again."
    elif secs < MIN_ACTIVE_SECONDS:
        problem = "That sound was too short. Try a longer imitation."
    return AudioQuality(problem is None, problem, peak, rms, clipped, secs)


def preprocess(samples: np.ndarray, sample_rate: int = C.AUDIO_SAMPLE_RATE,
               duration: float = C.AUDIO_DURATION) -> np.ndarray:
    """Return exactly ``duration`` seconds of mono audio: DC removed, silence trimmed,
    zero padded, peak-normalised. Silent input gives silent (all-zero) output."""
    target = int(sample_rate * duration)
    x = _to_mono(samples)
    out = np.zeros(target, dtype=np.float32)
    if len(x) == 0:
        return out
    x = x - float(np.mean(x))
    frame = max(1, sample_rate // 100)
    rms = _frame_rms(x, frame)
    if rms.max() < 1e-4:
        return out
    active = np.where(rms > _activity_threshold(rms))[0]
    start, end = int(active[0]) * frame, min(len(x), (int(active[-1]) + 1) * frame)
    seg = x[start:end]
    if len(seg) > target:  # keep the loudest window
        csum = np.concatenate([[0.0], np.cumsum(seg.astype(np.float64) ** 2)])
        window_energy = csum[target:] - csum[: len(csum) - target]
        s = int(np.argmax(window_energy))
        seg = seg[s: s + target]
    peak = float(np.max(np.abs(seg)))
    if peak > 0:
        seg = seg * (0.9 / peak)
    out[: len(seg)] = seg
    return out


@lru_cache(maxsize=8)
def mel_filterbank(sample_rate: int, n_fft: int = N_FFT, n_mels: int = N_MELS,
                   fmin: float = 50.0) -> np.ndarray:
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)

    fmax = sample_rate / 2
    hz = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    freqs = np.linspace(0, fmax, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)))
    for m in range(n_mels):
        lo, ce, hi = hz[m], hz[m + 1], hz[m + 2]
        fb[m] = np.maximum(0.0, np.minimum((freqs - lo) / (ce - lo), (hi - freqs) / (hi - ce)))
    return fb


def _frames(x: np.ndarray) -> np.ndarray:
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    return x[idx]


def extract_features(samples: np.ndarray, sample_rate: int = C.AUDIO_SAMPLE_RATE) -> np.ndarray:
    """Fixed-length (FEATURE_DIM) feature vector for one clip of any length."""
    x = preprocess(samples, sample_rate).astype(np.float64)
    frames = _frames(x)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = rms > max(0.1 * float(rms.max()), 1e-4)
    if not active.any():
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    emphasised = np.append(x[0], x[1:] - 0.97 * x[:-1])
    ef = _frames(emphasised) * np.hanning(N_FFT)[None, :]
    power = np.abs(np.fft.rfft(ef, axis=1)) ** 2
    log_mel = 10.0 * np.log10(power @ mel_filterbank(sample_rate).T + _EPS)
    mfcc = dct(log_mel, type=2, norm="ortho", axis=1)[:, :N_MFCC][active]

    freqs = np.linspace(0, sample_rate / 2, N_FFT // 2 + 1)
    centroid = ((power * freqs).sum(axis=1) / (power.sum(axis=1) + _EPS))[active]
    zcr = (np.abs(np.diff(np.sign(frames), axis=1)).mean(axis=1) / 2.0)[active]
    delta_std = (np.diff(mfcc, axis=0).std(axis=0) if len(mfcc) > 1 else np.zeros(N_MFCC))
    feats = np.concatenate([
        mfcc.mean(axis=0), mfcc.std(axis=0), delta_std,
        [centroid.mean() / sample_rate, centroid.std() / sample_rate,
         zcr.mean(), zcr.std(), rms[active].mean(), rms[active].std(),
         active.mean()],
    ])
    return np.nan_to_num(feats).astype(np.float32)
