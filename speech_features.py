"""Shared feature extraction + label mapping used by train.py and app.py."""
import numpy as np
import librosa

SR = 16000
LABELS = ["none", "mild", "moderate", "severe"]

# TORGO speaker severity, from the TORGO database documentation (Rudzicz et al. 2012).
# Control speakers (FC*/MC*) are "none".
SPEAKER_SEVERITY = {
    "F01": "severe", "M01": "severe", "M02": "severe", "M04": "severe",
    "M05": "moderate",
    "F03": "mild", "F04": "mild", "M03": "mild",
}


def load(path_or_file):
    y, _ = librosa.load(path_or_file, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    return y


def features(y):
    """Fixed-length vector: MFCC + deltas stats, spectral/prosody stats, speaking-rate proxy."""
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    spec = np.vstack([
        librosa.feature.spectral_centroid(y=y, sr=SR),
        librosa.feature.spectral_bandwidth(y=y, sr=SR),
        librosa.feature.spectral_flatness(y=y),
        librosa.feature.zero_crossing_rate(y),
        librosa.feature.rms(y=y),
    ])
    # piptrack instead of yin: yin's localmin segfaults under numba 0.68 / numpy 2.5
    pitches, mags = librosa.piptrack(y=y, sr=SR, fmin=60, fmax=400)
    f0 = pitches[mags.argmax(0), np.arange(pitches.shape[1])]
    f0 = f0[f0 > 0] if (f0 > 0).any() else np.zeros(1)
    onsets = librosa.onset.onset_detect(y=y, sr=SR)
    dur = len(y) / SR
    stats = lambda m: np.concatenate([m.mean(1), m.std(1)])
    return np.concatenate([
        stats(mfcc), stats(d1), stats(d2), stats(spec),
        [np.mean(f0), np.std(f0), dur, len(onsets) / max(dur, 1e-3)],
    ]).astype(np.float32)
