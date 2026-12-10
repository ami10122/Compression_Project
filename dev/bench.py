"""Compress every file in a folder, check the round trip, report size and time.

    python dev/bench.py                 # the dev corpus (dev/corpus/)
    python dev/bench.py path/to/folder  # any folder, e.g. the 4 sample files
    python dev/bench.py samples --lengths   # also writes lengths.txt (Samp1..4)

For each file: original size, compressed size, bits per byte, the order-0
empirical entropy of the file (reference only), and encode / decode times.
Not part of the submission.
"""
import math
import os
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from decode import decode  # noqa: E402
from encode import encode  # noqa: E402


def order0_entropy(data):
    if not data:
        return 0.0
    n = len(data)
    return -sum(c / n * math.log2(c / n) for c in Counter(data).values())


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    folder = args[0] if args else os.path.join(ROOT, "dev", "corpus")
    names = sorted(f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)))
    print(f"{'file':26s} {'orig':>9s} {'comp':>9s} {'bits/B':>7s} {'H0':>5s} {'enc s':>6s} {'dec s':>6s}  ok")
    tot_o = tot_c = 0
    sizes = {}
    failed = False
    for name in names:
        with open(os.path.join(folder, name), "rb") as f:
            data = f.read()
        t0 = time.perf_counter()
        enc = encode(data)
        t1 = time.perf_counter()
        dec = decode(enc)
        t2 = time.perf_counter()
        ok = dec == data
        failed |= not ok
        bpb = 8 * len(enc) / len(data) if data else 0
        print(f"{name[:26]:26s} {len(data):9,d} {len(enc):9,d} {bpb:7.3f} {order0_entropy(data):5.2f} "
              f"{t1 - t0:6.2f} {t2 - t1:6.2f}  {'OK' if ok else 'FAIL'}")
        tot_o += len(data)
        tot_c += len(enc)
        sizes[name] = len(enc)
    print(f"{'TOTAL':26s} {tot_o:9,d} {tot_c:9,d} {8 * tot_c / max(tot_o, 1):7.3f}")
    if "--lengths" in sys.argv:
        order = ["Samp1.bin", "Samp2.bin", "Samp3.bin", "Samp4.bin"]
        if all(n in sizes for n in order):
            with open(os.path.join(ROOT, "lengths.txt"), "w", newline="\n") as f:
                f.write(",".join(str(sizes[n]) for n in order) + "\n")
            print("wrote lengths.txt")
        else:
            print("lengths.txt not written: Samp1.bin..Samp4.bin not all found")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
