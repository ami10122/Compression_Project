"""Build project.zip for submission, then test it the way the grader will.

    python dev/make_zip.py samples      # compute lengths.txt from the samples, build, test
    python dev/make_zip.py              # build from the existing lengths.txt, test

The zip holds, at its top level: encode.py, decode.py, lengths.txt and the
helper modules they import (container.py, arith.py, model.py). Nothing from
dev/ or docs/.

The test unpacks the zip into an empty temporary folder and, from a different
working directory, runs encode in one fresh Python process and decode in
another, passing only the encoded bytes between them. It also checks the
format of lengths.txt and, if the samples folder is given, that lengths.txt
matches len(encode(data)) for each sample.
Not part of the submission.
"""
import os
import re
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["encode.py", "decode.py", "container.py", "arith.py", "model.py", "lengths.txt"]
SAMPLES = ["Samp1.bin", "Samp2.bin", "Samp3.bin", "Samp4.bin"]

ENC_SCRIPT = """
import sys
sys.path.insert(0, sys.argv[1])
from encode import encode
data = open(sys.argv[2], 'rb').read()
open(sys.argv[3], 'wb').write(encode(data))
"""
DEC_SCRIPT = """
import sys
sys.path.insert(0, sys.argv[1])
from decode import decode
data = open(sys.argv[2], 'rb').read()
open(sys.argv[3], 'wb').write(decode(data))
"""


def write_lengths(sample_dir):
    sys.path.insert(0, ROOT)
    from encode import encode
    sizes = []
    for name in SAMPLES:
        with open(os.path.join(sample_dir, name), "rb") as f:
            sizes.append(len(encode(f.read())))
    with open(os.path.join(ROOT, "lengths.txt"), "w", newline="\n") as f:
        f.write(",".join(map(str, sizes)) + "\n")
    print("lengths.txt:", ",".join(map(str, sizes)))
    return sizes


def build():
    path = os.path.join(ROOT, "project.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            z.write(os.path.join(ROOT, name), arcname=name)
    print("built", path)
    return path


def check_lengths_format(text):
    line = text.strip("\n")
    assert "\n" not in line, "lengths.txt must be one line"
    assert re.fullmatch(r"\d+,\d+,\d+,\d+", line), \
        "lengths.txt must be four integers separated by commas, no spaces"
    return [int(x) for x in line.split(",")]


def round_trip(pkg, data, work):
    src = os.path.join(work, "in.bin")
    enc = os.path.join(work, "in.enc")
    out = os.path.join(work, "in.out")
    with open(src, "wb") as f:
        f.write(data)
    with open(os.path.join(work, "e.py"), "w") as f:
        f.write(ENC_SCRIPT)
    with open(os.path.join(work, "d.py"), "w") as f:
        f.write(DEC_SCRIPT)
    subprocess.run([sys.executable, "e.py", pkg, src, enc], check=True, cwd=work)
    subprocess.run([sys.executable, "d.py", pkg, enc, out], check=True, cwd=work)
    with open(out, "rb") as f:
        assert f.read() == data, "round trip through the package failed"
    return os.path.getsize(enc)


def test(zip_path, sample_dir=None):
    with tempfile.TemporaryDirectory() as tmp:
        pkg = os.path.join(tmp, "pkg")
        work = os.path.join(tmp, "work")     # a different working directory
        os.makedirs(work)
        with zipfile.ZipFile(zip_path) as z:
            names = z.namelist()
            assert sorted(names) == sorted(FILES), f"unexpected zip contents: {names}"
            assert all("/" not in n for n in names), "files must be at the zip's top level"
            z.extractall(pkg)
        with open(os.path.join(pkg, "lengths.txt")) as f:
            lengths = check_lengths_format(f.read())
        print("zip layout OK, lengths.txt format OK")
        for data in [b"", b"x", b"hello hello hello hello", bytes(range(256)) * 20]:
            round_trip(pkg, data, work)
        print("fresh-process round trips from the unpacked zip OK")
        if sample_dir:
            for name, expected in zip(SAMPLES, lengths):
                with open(os.path.join(sample_dir, name), "rb") as f:
                    size = round_trip(pkg, f.read(), work)
                assert size == expected, f"{name}: lengths.txt says {expected}, got {size}"
                print(f"{name}: round trip OK, {size} bytes = lengths.txt")


if __name__ == "__main__":
    sample_dir = sys.argv[1] if len(sys.argv) > 1 else None
    if sample_dir:
        write_lengths(sample_dir)
    elif not os.path.exists(os.path.join(ROOT, "lengths.txt")):
        sys.exit("no lengths.txt: run  python dev/make_zip.py samples")
    test(build(), sample_dir)
    print("PACKAGE READY: project.zip")
