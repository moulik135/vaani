"""Verify the UA-Speech download: split sizes, columns, one sample, clips per speaker/severity.

Usage: .venv/bin/python check_uaspeech.py [data_dir]   (default ./data/ua-speech)
"""
import io
import sys
from collections import Counter

import soundfile as sf
from datasets import Audio, load_dataset

data_dir = sys.argv[1] if len(sys.argv) > 1 else "./ua-speech"
ds = load_dataset("parquet", data_dir=data_dir)
# decode=False: datasets' own decoder needs torchcodec/torch; soundfile reads the raw bytes instead
ds = ds.cast_column("audio", Audio(decode=False))

print("Splits:", {name: len(split) for name, split in ds.items()})
first = next(iter(ds.values()))
print("Columns:", first.column_names)

row = first[0]
y, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))
print("\nSample:")
print(f"  text:     {row['text']!r}")
print(f"  speaker:  {row['speaker']}")
print(f"  severity: {row['severity']}")
print(f"  audio:    {sr} Hz, {len(y) / sr:.2f} s, {'mono' if y.ndim == 1 else f'{y.shape[1]} channels'}")

for name, split in ds.items():
    meta = split.select_columns(["speaker", "severity"])  # skip audio for speed
    print(f"\n=== {name}: clips per severity ===")
    for k, v in sorted(Counter(meta["severity"]).items(), key=lambda kv: str(kv[0])):
        print(f"  {k!s:12} {v}")
    print(f"=== {name}: clips per speaker (speaker → severity) ===")
    sev_of = dict(zip(meta["speaker"], meta["severity"]))
    for k, v in sorted(Counter(meta["speaker"]).items()):
        print(f"  {k:8} {v:6}   {sev_of[k]}")
