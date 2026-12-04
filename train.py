"""Train the dysarthria detector (TORGO) and severity grader (TORGO + optional UA-Speech), with speaker-held-out evaluation.

Usage: python train.py [torgo_dir] [ua_speech_dir]
  torgo_dir      TORGO wavs (downloads via kagglehub if omitted)
  ua_speech_dir  optional UA-Speech parquet copy, e.g. ua-speech (severity grader only: it has no healthy speakers)
"""
import io
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

from speech_features import LABELS, SPEAKER_SEVERITY, features, load

MAX_PER_SPEAKER = 600  # caps imbalance and feature-extraction time
# UA-Speech "severity" (high = most severe) -> our levels. "low" = 51-75% intelligibility, closer to moderate than mild.
UA_SEVERITY = {"high": "severe", "medium": "moderate", "low": "moderate", "very low": "mild"}
SPEAKER_RE = re.compile(r"([FM]C?\d{2})")


def label_of(path):
    m = SPEAKER_RE.findall(str(path))
    if not m:
        return None, None
    spk = m[-1]
    return spk, ("none" if "C" in spk else SPEAKER_SEVERITY.get(spk))


def safe_features(src):
    try:
        y = load(io.BytesIO(src) if isinstance(src, bytes) else src)
        return features(y) if len(y) > 1600 else None  # skip <0.1 s / silent clips
    except Exception:
        return None


def torgo_clips(root):
    """[(path, speaker, label)], up to MAX_PER_SPEAKER per speaker."""
    by_spk = defaultdict(list)
    for p in root.rglob("*.wav"):
        spk, lab = label_of(p.relative_to(root))
        if lab:
            by_spk[spk].append(p)
    assert by_spk, f"no labelled wavs found under {root}"
    print("TORGO speakers:", {s: len(v) for s, v in sorted(by_spk.items())})
    return [(p, s, label_of(s)[1]) for s, ps in by_spk.items() for p in random.sample(ps, min(len(ps), MAX_PER_SPEAKER))]


def ua_clips(data_dir):
    """[(wav bytes, 'ua_'+speaker, label)]; train+test merged because we do our own speaker-held-out split."""
    from datasets import Audio, concatenate_datasets, load_dataset
    ds = load_dataset("parquet", data_dir=str(data_dir))
    ds = concatenate_datasets(list(ds.values())).cast_column("audio", Audio(decode=False))
    by_spk = defaultdict(list)
    for i, (s, sev) in enumerate(zip(ds["speaker"], ds["severity"])):
        by_spk[("ua_" + s, UA_SEVERITY[sev])].append(i)  # prefix: UA's F03/F04/M01/M04/M05 are not TORGO's
    print("UA-Speech speakers:", {s: (lab, len(v)) for (s, lab), v in sorted(by_spk.items())})
    out = []
    for (s, lab), idx in by_spk.items():
        pick = sorted(random.sample(idx, min(len(idx), MAX_PER_SPEAKER)))
        out += [(a["bytes"], s, lab) for a in ds.select(pick)["audio"]]
    return out


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if root is None:
        import kagglehub
        root = Path(kagglehub.dataset_download("pranaykoppula/torgo-audio"))
    random.seed(0)
    clips = torgo_clips(root) + (ua_clips(sys.argv[2]) if len(sys.argv) > 2 else [])

    feats = Parallel(n_jobs=-1, verbose=5)(delayed(safe_features)(src) for src, _, _ in clips)
    keep = [i for i, f in enumerate(feats) if f is not None]
    X = np.stack([feats[i] for i in keep])
    spk = np.array([clips[i][1] for i in keep])
    y = np.array([clips[i][2] for i in keep])
    ua = np.char.startswith(spk, "ua_")
    print("clips per class (TORGO):", dict(Counter(y[~ua])), " (UA-Speech):", dict(Counter(y[ua])))

    make = lambda: RandomForestClassifier(n_estimators=400, class_weight="balanced", n_jobs=-1, random_state=0)
    logo = LeaveOneGroupOut()
    t, dys = ~ua, y != "none"
    td = t & dys
    # Detector: TORGO only. UA has no healthy speakers, so adding it would teach "UA recording setup = dysarthric".
    p_det = cross_val_predict(make(), X[t], y[t] != "none", groups=spk[t], cv=logo, method="predict_proba")[:, 1]
    pb = p_det >= 0.5
    # Severity grader: every dysarthric speaker, each tested by a model that never heard them.
    ps = np.empty(len(y), dtype=y.dtype)
    ps[dys] = cross_val_predict(make(), X[dys], y[dys], groups=spk[dys], cv=logo)
    # Healthy clips the detector wrongly flags still get graded (the grader never saw healthy speakers), so they count as errors.
    ps[~dys] = make().fit(X[dys], y[dys]).predict(X[~dys])
    combined = np.where(pb, ps[t], "none")

    st = np.unique(spk[t])
    vote = np.mean([pb[spk[t] == s].mean() > 0.5 for s in st] == np.array([label_of(s)[1] != "none" for s in st]))
    print("\n=== Detection (TORGO, leave-one-speaker-out) ===")
    print("Per clip:                %.3f" % accuracy_score(y[t] != "none", pb))
    print("Per speaker (vote):      %.3f (%d speakers)" % (vote, len(st)))
    # Source of app.py's SIGNS_ABOVE: false alarms vs catches when averaging k recordings per person.
    print("Score cut-off -> healthy wrongly flagged / dysarthric caught (average of k clips per speaker):")
    rng, healthy = np.random.default_rng(0), {s: label_of(s)[1] == "none" for s in st}
    for k in (1, 3):
        avg = {s: np.array([rng.choice(p_det[spk[t] == s], k, replace=False).mean() for _ in range(300)]) for s in st}
        for cut in (0.5, 0.6, 0.65, 0.7, 0.8):
            fp = np.mean([np.mean(a >= cut) for s, a in avg.items() if healthy[s]])
            tp = np.mean([np.mean(a >= cut) for s, a in avg.items() if not healthy[s]])
            print(f"  k={k} cut={cut:.2f}: {fp:.2f} / {tp:.2f}")
    print("\n=== Severity grader (leave-one-speaker-out over %d dysarthric speakers) ===" % len(np.unique(spk[dys])))
    print("All dysarthric clips:    %.3f" % accuracy_score(y[dys], ps[dys]))
    print("TORGO dysarthric clips:  %.3f" % accuracy_score(y[td], ps[td]))
    if ua.any():
        print("UA-Speech clips:         %.3f" % accuracy_score(y[ua], ps[ua]))
        print(classification_report(y[dys], ps[dys], labels=LABELS[1:], zero_division=0))
        print("=== Cross-corpus severity (trained on one corpus, tested on the other) ===")
        print("UA-Speech -> TORGO:      %.3f" % make().fit(X[ua], y[ua]).score(X[td], y[td]))
        print("TORGO -> UA-Speech:      %.3f" % make().fit(X[td], y[td]).score(X[ua], y[ua]))
    print("\n=== End-to-end 4-class on TORGO (detector + grader) ===")
    print("Accuracy:                %.3f" % accuracy_score(y[t], combined))
    print(classification_report(y[t], combined, labels=LABELS, zero_division=0))
    print("confusion (rows=true, cols=pred)", LABELS)
    print(confusion_matrix(y[t], combined, labels=LABELS))

    model = {"detect": make().fit(X[t], y[t] != "none"), "severity": make().fit(X[dys], y[dys])}
    joblib.dump(model, Path(__file__).parent / "model.joblib", compress=3)  # 127 MB -> 30 MB, same trees
    print("saved model.joblib")


if __name__ == "__main__":
    main()
