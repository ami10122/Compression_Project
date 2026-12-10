"""Check that the model's floating-point tables are safe across machines.

The STRETCH and SQUASH tables are computed with math.log / math.exp and then
rounded to integers. If two machines (or Python versions) computed even one
entry differently, an encoder and a decoder on those machines would disagree.

Two checks:
1. Safety margin: for every entry, how far the exact value is from the point
   where rounding would flip (x.5 for round(), an integer for int()). If the
   smallest distance is far larger than floating-point error (~1e-12 here),
   every correct math library gives the same integers.
2. Fingerprint: a hash of both tables, to compare between machines directly.

    python dev/check_tables.py
Not part of the submission.
"""
import hashlib
import math
import os
import sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import model  # noqa: E402

ONE = model.PROB_ONE


def margins():
    worst_st = (1.0, None)
    for i in range(ONE):
        v = 256 * math.log((i + 0.5) / (ONE - i - 0.5))
        if -2047 < v < 2047:                       # clamped entries cannot flip
            d = abs((v - math.floor(v)) - 0.5)     # distance from the .5 rounding point
            if d < worst_st[0]:
                worst_st = (d, i)
    worst_sq = (1.0, None)
    for d_ in range(-2047, 2048):
        if d_ == 0:
            continue                               # exactly 32768: exp(0) = 1 is exact
        v = ONE / (1 + math.exp(-d_ / 256))
        if model.P_MIN < v < model.P_MAX:
            d = min(v - math.floor(v), math.ceil(v) - v)   # distance from an integer
            if d < worst_sq[0]:
                worst_sq = (d, d_)
    return worst_st, worst_sq


def fingerprint():
    h = hashlib.sha256()
    h.update(repr(model.STRETCH).encode())
    h.update(repr(model.SQUASH).encode())
    h.update(repr(model.RATE).encode())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    (ds, i), (dq, j) = margins()
    print(f"python {sys.version.split()[0]} on {sys.platform}")
    print(f"STRETCH: smallest distance to a rounding point {ds:.3e} (entry {i})")
    print(f"SQUASH:  smallest distance to a rounding point {dq:.3e} (entry {j})")
    print(f"tables fingerprint: {fingerprint()}")
