"""Check that a code change leaves the compressed output byte-identical.

    python dev/golden.py record   # store sha256 of encode() output per corpus file
    python dev/golden.py check    # compare current output with the stored hashes

Use it for pure speed changes: if every hash matches, the compressed files are
identical bit for bit, so compression did not change at all. Files missing
from the local corpus are skipped (the real-world files exist only on the
machine that built the corpus). Not part of the submission.
"""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from encode import encode  # noqa: E402

CORPUS = os.path.join(ROOT, "dev", "corpus")
GOLDEN = os.path.join(ROOT, "dev", "golden.json")
SKIP = {"big_1mb.txt"}         # too slow for a routine check


def current(names):
    out = {}
    for name in names:
        with open(os.path.join(CORPUS, name), "rb") as f:
            data = f.read()
        enc = encode(data)
        out[name] = {"len": len(enc), "sha256": hashlib.sha256(enc).hexdigest()}
    return out


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "record":
        names = sorted(n for n in os.listdir(CORPUS) if n not in SKIP)
        with open(GOLDEN, "w") as f:
            json.dump(current(names), f, indent=1, sort_keys=True)
        print(f"recorded {len(names)} files")
        return
    with open(GOLDEN) as f:
        ref = json.load(f)
    names = sorted(n for n in ref if os.path.exists(os.path.join(CORPUS, n)))
    got = current(names)
    bad = [n for n in names if got[n] != ref[n]]
    for n in bad:
        print(f"DIFFERENT: {n}  {ref[n]['len']} -> {got[n]['len']}")
    print(f"{len(names) - len(bad)}/{len(names)} identical")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
