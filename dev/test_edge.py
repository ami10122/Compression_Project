"""Edge-case tests: boundary lengths and maximum-size (2^20 byte) inputs.

    python dev/test_edge.py           # boundary lengths only (fast)
    python dev/test_edge.py --big     # also the 2^20-byte files (slow: minutes)
    python dev/test_edge.py --big-only

Each case checks decode(encode(x)) == x and that the output is at most one
byte longer than the input. Big files also report time and peak memory.
Not part of the submission.
"""
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from decode import decode  # noqa: E402
from encode import encode  # noqa: E402

MAX = 1 << 20


def peak_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024   # Linux: KB
    except ImportError:                                                       # Windows
        return float("nan")


def check(name, data, verbose=False):
    t0 = time.perf_counter()
    enc = encode(data)
    t1 = time.perf_counter()
    dec = decode(enc)
    t2 = time.perf_counter()
    assert dec == data, f"{name}: round trip failed"
    assert len(enc) <= len(data) + 1, f"{name}: expanded by more than 1 byte"
    if verbose:
        print(f"{name:30s} {len(data):>9,d} -> {len(enc):>9,d}   enc {t1 - t0:6.1f}s  "
              f"dec {t2 - t1:6.1f}s   peak mem {peak_mb():6.0f} MB")


def boundary_cases():
    rng = random.Random(7)
    text = (b"the quick brown fox jumps over the lazy dog. " * 2000)
    # lengths around the match model's minimum context (5), byte/word sizes
    lengths = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 63, 64, 65, 255, 256, 257,
               4095, 4096, 4097, 65535, 65536, 65537]
    for n in lengths:
        check(f"zeros/{n}", bytes(n))
        check(f"ff/{n}", b"\xff" * n)
        check(f"text/{n}", text[:n])
        check(f"random/{n}", bytes(rng.randrange(256) for _ in range(n)))
    # a match that starts right at the beginning, and one that runs to the end
    check("match at start", b"abcdefgh" * 3)
    check("match to end", b"0123456789" + b"x" * 50 + b"0123456789")
    # long run of one byte, then a change (match model must break cleanly)
    check("run then change", b"a" * 10000 + b"b" + b"a" * 10000)
    print(f"boundary cases OK ({len(lengths) * 4 + 3} inputs)")


def big_cases():
    rng = random.Random(8)
    words = [bytes(rng.choices(b"abcdefghijklmnopqrstuvwxyz", k=rng.randint(1, 9)))
             for _ in range(2000)]
    text = b" ".join(rng.choice(words) for _ in range(MAX // 4))[:MAX]
    block = bytes(rng.randrange(256) for _ in range(5000))
    cases = [
        ("max: zeros", bytes(MAX)),
        ("max: random", bytes(rng.getrandbits(8) for _ in range(MAX))),
        ("max: one block repeated", (block * (MAX // len(block) + 1))[:MAX]),
        ("max: word text", text),
    ]
    for name, data in cases:
        assert len(data) == MAX
        check(name, data, verbose=True)
    print("big cases OK")


if __name__ == "__main__":
    if "--big-only" not in sys.argv:
        boundary_cases()
    if "--big" in sys.argv or "--big-only" in sys.argv:
        big_cases()
