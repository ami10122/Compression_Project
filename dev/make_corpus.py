"""Build a diverse test corpus in dev/corpus/.

Synthetic files are generated deterministically (fixed seeds) and work anywhere.
Real-world files are taken from this machine when present and skipped otherwise.
Not part of the submission.
"""
import glob
import math
import os
import random
import struct
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus")
MAX = 1 << 20


def save(name, data):
    data = bytes(data)[:MAX]
    with open(os.path.join(OUT, name), "wb") as f:
        f.write(data)
    print(f"{name:28s} {len(data):>9,d}")


def read(path, start=0, size=None):
    try:
        with open(path, "rb") as f:
            f.seek(start)
            return f.read() if size is None else f.read(size)
    except OSError:
        return None


def concat(paths, size):
    buf = bytearray()
    for p in paths:
        d = read(p)
        if d:
            buf += d
        if len(buf) >= size:
            break
    return bytes(buf[:size]) if len(buf) >= size // 2 else None


def real_files():
    """Real-world samples from this machine (skipped when missing)."""
    py = sorted(glob.glob("/usr/lib/python3.11/*.py"))
    vim = sorted(glob.glob("/usr/share/vim/vim91/doc/*.txt"))
    items = {
        "text_en.txt": concat(vim, 120_000),
        "code_python.py": concat(py, 120_000),
        "text_66k.txt": concat(vim[5:], 66_000),
        "data_json.json": read("/usr/share/iso-codes/json/iso_3166-2.json", 0, 150_000),
        "data_csv.csv": read("/usr/share/texlive/texmf-dist/tex/latex/nucleardata/massdata.csv", 0, 150_000),
        "unicode_table.txt": read("/usr/share/texlive/texmf-dist/tex/generic/unicode-data/Scripts.txt", 0, 120_000),
        "exe_x86.bin": read("/usr/bin/git", 0, 200_000),
        "sqlite.db": read("/nix/var/nix/db/db.sqlite", 0, 200_000),
        "audio.wav": read("/usr/lib/libreoffice/share/gallery/sounds/train.wav", 0, 200_000),
        "image.jpg": read("/usr/local/lib/python3.13/dist-packages/skimage/data/rocket.jpg"),
    }
    try:  # raw (uncompressed) images
        from PIL import Image
        d = "/usr/local/lib/python3.13/dist-packages/skimage/data/"
        g = Image.open(d + "camera.png").convert("L")
        items["image_gray.pgm"] = b"P5 %d %d 255\n" % g.size + g.tobytes()
        c = Image.open(d + "astronaut.png").convert("RGB").crop((128, 0, 384, 256))
        items["image_rgb.ppm"] = b"P6 %d %d 255\n" % c.size + c.tobytes()
    except Exception:
        pass
    # large file for the 2^20 limit: mix of text and code
    big = concat(vim + py, MAX)
    items["big_1mb.txt"] = big
    for name, data in items.items():
        if data:
            save(name, data)


def synthetic():
    r = random.Random(12345)
    save("edge_empty.bin", b"")
    save("edge_one_byte.bin", b"\x7f")
    save("edge_two_bytes.bin", b"\x00\xff")
    save("edge_all_bytes.bin", bytes(range(256)))
    save("zeros_100k.bin", bytes(100_000))
    save("periodic_ab.bin", b"ab" * 30_000)
    save("periodic_long.bin", bytes(r.randrange(256) for _ in range(997)) * 60)
    save("random_64k.bin", bytes(r.randrange(256) for _ in range(65_536)))
    # biased i.i.d. source: known entropy, good sanity check for order-0
    probs = [0.5, 0.25, 0.125, 0.0625, 0.0625]
    save("iid_biased.bin", bytes(r.choices(b"ABCDE", probs, k=80_000)))
    # first-order Markov chain over DNA letters
    nxt = {c: r.choices(b"ACGT", [r.random() for _ in range(4)], k=1)[0] for c in b"ACGT"}
    s, out = ord("A"), bytearray()
    for _ in range(100_000):
        s = nxt[s] if r.random() < 0.7 else r.choice(b"ACGT")
        out.append(s)
    save("dna_markov.txt", out)
    # sensor-like int32 series and float64 sine wave
    v, ints = 1000, bytearray()
    for _ in range(25_000):
        v += r.randint(-20, 20)
        ints += struct.pack("<i", v)
    save("int32_series.bin", ints)
    save("float64_sine.bin", b"".join(
        struct.pack("<d", math.sin(i / 50) + r.gauss(0, 0.01)) for i in range(12_000)))
    # text with a long repeated block (match model test)
    words = [bytes(r.choices(b"etaoinshrdlu", k=r.randint(2, 8))) for _ in range(300)]
    para = b" ".join(r.choice(words) for _ in range(3000))
    save("repeated_block.txt", para + b"\n" + para[: len(para) // 2] + b"\n" + para)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    synthetic()
    if "--synthetic-only" not in sys.argv:
        real_files()
