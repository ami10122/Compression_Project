# Compression Project

Lossless compressor for the Elements of Information Theory course (HUJI, 2026-27).

- `docs/EXPLANATION_he.md` / `docs/EXPLANATION_en.md` - how the compressor works (Hebrew / English)
- `docs/ARCHITECTURE.md` - design log and results (Hebrew)
- `docs/compression_project_guidelines.pdf` - assignment
- `docs/lecture_notes.pdf` - course lecture notes

## Requirements

Python 3.8 or newer (tested on 3.8 and 3.13 on Windows, 3.11-3.13 on Linux).
Standard library only: the submission files import just `os`, `sys` and `math`.
The `dev/` tools also use only the standard library (Pillow is optional, used by
`make_corpus.py` for two image files when present).

## Usage

```
python dev/make_corpus.py          # build the dev corpus (once)
python dev/test_roundtrip.py       # correctness tests
python dev/bench.py                # sizes and times on the corpus
python dev/bench.py samples --lengths   # run on a folder (e.g. the sample files), write lengths.txt
python dev/test_edge.py --big      # boundary lengths and 2^20-byte files
python dev/check_tables.py         # float tables: safety margin and fingerprint
python dev/make_zip.py samples     # write lengths.txt, build project.zip, test it like the grader
```

Submission files: `encode.py`, `decode.py`, `container.py`, `arith.py`, `model.py`, `lengths.txt`.
