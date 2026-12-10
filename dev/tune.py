"""Parameter tuning helper: compressed size of a fixed corpus subset.

    python dev/tune.py                     # current settings
    python dev/tune.py MIX_LR=4 LIMIT_HI=60 # override model settings
Not part of the submission.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import model  # noqa: E402
from container import compress_stream  # noqa: E402

FILES = ["text_en.txt", "code_python.py", "exe_x86.bin", "image_gray.pgm", "data_csv.csv",
         "data_json.json", "audio.wav", "int32_series.bin", "sqlite.db", "dna_markov.txt",
         "float64_sine.bin", "image_rgb.ppm"]
CUT = 40_000

for arg in sys.argv[1:]:
    k, v = arg.split("=")
    setattr(model, k, int(v))

total = 0
t0 = time.perf_counter()
parts = []
for name in FILES:
    with open(os.path.join(ROOT, "dev", "corpus", name), "rb") as f:
        data = f.read()[:CUT]
    n = len(compress_stream(data))
    parts.append(n)
    total += n
print(" ".join(sys.argv[1:]) or "baseline", total, f"{time.perf_counter() - t0:.1f}s", parts)
