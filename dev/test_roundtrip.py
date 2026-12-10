"""Correctness tests: decode(encode(x)) == x.

1. Many small random and structured inputs (fuzzing), in this process.
2. Every corpus file, where decode runs in a fresh Python process that gets
   only the encoded bytes, as the grader does.

    python dev/test_roundtrip.py          # full run
    python dev/test_roundtrip.py --quick  # fuzzing only
    python dev/test_roundtrip.py --long   # extended fuzzing (~1500 more inputs, minutes)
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


def long_fuzz_inputs(rng):
    """Harder structure: mutated text, noisy repeats, switches between data types."""
    base = b"".join(bytes(rng.choices(b"abcdefghij klmnop", k=rng.randint(3, 12))) + b"\n"
                    for _ in range(400))
    for _ in range(1500):
        n = rng.choice([1, 5, 6, 31, 200, 1000, 3000, 8000, 20000])
        kind = rng.randrange(6)
        if kind == 0:      # text with random byte errors
            d = bytearray(base[:n])
            for _ in range(rng.randint(0, 20)):
                if d:
                    d[rng.randrange(len(d))] = rng.randrange(256)
            yield bytes(d)
        elif kind == 1:    # a block repeated with occasional changes (match breaks)
            block = bytes(rng.randrange(256) for _ in range(rng.randint(5, 300)))
            d = bytearray()
            while len(d) < n:
                b = bytearray(block)
                if rng.random() < 0.5 and b:
                    b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
                d += b
            yield bytes(d[:n])
        elif kind == 2:    # switches between text, zeros and random
            d = bytearray()
            while len(d) < n:
                part = rng.randrange(3)
                m = rng.randint(1, 500)
                d += base[:m] if part == 0 else bytes(m) if part == 1 else \
                    bytes(rng.randrange(256) for _ in range(m))
            yield bytes(d[:n])
        elif kind == 3:    # slowly varying numbers (like sensor data)
            v, d = 128, bytearray()
            for _ in range(n):
                v = (v + rng.randint(-3, 3)) & 0xFF
                d.append(v)
            yield bytes(d)
        elif kind == 4:    # very skewed byte distribution
            yield bytes(0 if rng.random() < 0.98 else rng.randrange(256) for _ in range(n))
        else:              # pure random
            yield bytes(rng.randrange(256) for _ in range(n))


def run_fuzz():
    rng = random.Random(2026)
    count = 0
    for data in fuzz_inputs(rng):
        enc = encode(data)
        assert decode(enc) == data, f"round trip failed, len={len(data)}"
        assert len(enc) <= len(data) + 1, f"expanded by more than 1 byte, len={len(data)}"
        count += 1
    print(f"fuzz: {count} inputs OK")


def run_long_fuzz():
    rng = random.Random(4242)
    count = 0
    for data in long_fuzz_inputs(rng):
        enc = encode(data)
        assert decode(enc) == data, f"round trip failed, len={len(data)}"
        assert len(enc) <= len(data) + 1, f"expanded by more than 1 byte, len={len(data)}"
        count += 1
    print(f"long fuzz: {count} inputs OK")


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
    if "--long" in sys.argv:
        run_long_fuzz()
    elif "--quick" not in sys.argv:
        run_fresh_process(os.path.join(ROOT, "dev", "corpus"))
    print("ALL TESTS PASSED")
