"""Word accuracy of pretrained Whisper models on dysarthric speech (UA-Speech), by severity.

Usage: .venv/bin/python eval_asr.py [models...] [--per-speaker N]   (default: tiny base small large-v3-turbo, N=25)
"""
import io
import random
import re
import sys
import time
from collections import defaultdict

import soundfile as sf
from datasets import Audio, concatenate_datasets, load_dataset
from faster_whisper import WhisperModel

DIGITS = "zero one two three four five six seven eight nine".split()


def norm(text):
    """Compare letters only: 'Eight.' == '8' == 'eight', 'able-bodied' == 'ablebodied'."""
    text = re.sub(r"\d", lambda m: DIGITS[int(m.group())], text.lower())
    return re.sub(r"[^a-z]", "", text)


def transcribe(model, y):
    segs, _ = model.transcribe(y, language="en", beam_size=5, condition_on_previous_text=False, vad_filter=False)
    return " ".join(s.text for s in segs).strip()


def main():
    args = sys.argv[1:]
    n = int(args[args.index("--per-speaker") + 1]) if "--per-speaker" in args else 25
    models = [a for a in args if not a.startswith("--") and not a.isdigit()] or ["tiny", "base", "small", "large-v3-turbo"]

    ds = load_dataset("parquet", data_dir="ua-speech")
    ds = concatenate_datasets(list(ds.values())).cast_column("audio", Audio(decode=False))
    by_spk = defaultdict(list)
    for i, s in enumerate(ds["speaker"]):
        by_spk[s].append(i)
    random.seed(0)
    pick = sorted(i for idx in by_spk.values() for i in random.sample(idx, n))
    rows = ds.select(pick)
    clips = [(sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")[0], r["text"], r["severity"]) for r in rows]
    print(f"{len(clips)} clips from {len(by_spk)} speakers\n")

    order = ["very low", "low", "medium", "high"]  # UA severity: very low = mildest, high = most severe
    print(f"{'model':16} {'overall':>8} " + " ".join(f"{s:>9}" for s in order) + "   sec/clip")
    for name in models:
        model = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=16)
        t0, hits = time.time(), defaultdict(list)
        for y, text, sev in clips:
            hits[sev].append(norm(transcribe(model, y)) == norm(text))
        dt = (time.time() - t0) / len(clips)
        acc = lambda v: sum(v) / len(v)
        allh = [h for v in hits.values() for h in v]
        print(f"{name:16} {acc(allh):8.1%} " + " ".join(f"{acc(hits[s]):9.1%}" for s in order) + f"   {dt:.2f}")


if __name__ == "__main__":
    main()
