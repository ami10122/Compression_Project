"""Entry point called by the grader: encode(data) -> compressed bytes.

All the work is in container.py (file format) and model.py (model + coder).
The path line lets the helper modules be imported no matter which folder
the grader runs from.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from container import pack  # noqa: E402


def encode(data: bytes) -> bytes:
    return pack(data)
