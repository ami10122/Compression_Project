"""Correctness tests: decode(encode(x)) == x.

1. Many small random and structured inputs (fuzzing), in this process.
2. Every corpus file, where decode runs in a fresh Python process that gets
   only the encoded bytes, as the grader does.

    python dev/test_roundtrip.py          # full run
    python dev/test_roundtrip.py --quick  # fuzzing only
Not part of the submission.
"""
import os
import random
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from decode import decode  # noqa: E402
from encode import encode  # noqa: E402

FRESH_DECODE = """
import sys
sys.path.insert(0, sys.argv[1])
from decode import decode
data = open(sys.argv[2], 'rb').read()
open(sys.argv[3], 'wb').write(decode(data))
"""


def fuzz_inputs(rng):
    yield b""
    for b in range(256):
        yield bytes([b])
    for _ in range(300):
        n = rng.choice([2, 3, 7, 16, 100, 1000, 5000])
        kind = rng.randrange(5)
        if kind == 0:
            yield bytes(rng.randrange(256) for _ in range(n))
        elif kind == 1:
            yield bytes([rng.randrange(256)]) * n
        elif kind == 2:
            alpha = bytes(rng.randrange(256) for _ in range(rng.randint(2, 6)))
            yield bytes(rng.choice(alpha) for _ in range(n))
        elif kind == 3:
            yield bytes(rng.choice([0, 255]) for _ in range(n))
        else:
            unit = bytes(rng.randrange(256) for _ in range(rng.randint(1, 50)))
            yield (unit * (n // len(unit) + 1))[:n]


def run_fuzz():
    rng = random.Random(2026)
    count = 0
    for data in fuzz_inputs(rng):
        enc = encode(data)
        assert decode(enc) == data, f"round trip failed, len={len(data)}"
        assert len(enc) <= len(data) + 1, f"expanded by more than 1 byte, len={len(data)}"
        count += 1
    print(f"fuzz: {count} inputs OK")


def run_fresh_process(folder):
    names = sorted(os.listdir(folder))
    with tempfile.TemporaryDirectory() as tmp:
        script = os.path.join(tmp, "dec.py")
        with open(script, "w") as f:
            f.write(FRESH_DECODE)
        for name in names:
            with open(os.path.join(folder, name), "rb") as f:
                data = f.read()
            enc_path = os.path.join(tmp, "x.enc")
            out_path = os.path.join(tmp, "x.out")
            with open(enc_path, "wb") as f:
                f.write(encode(data))
            subprocess.run([sys.executable, script, ROOT, enc_path, out_path], check=True, cwd=tmp)
            with open(out_path, "rb") as f:
                assert f.read() == data, f"fresh-process round trip failed: {name}"
            print(f"fresh process OK: {name}")


if __name__ == "__main__":
    run_fuzz()
    if "--quick" not in sys.argv:
        run_fresh_process(os.path.join(ROOT, "dev", "corpus"))
    print("ALL TESTS PASSED")
