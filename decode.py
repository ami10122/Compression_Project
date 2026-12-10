"""Entry point called by the grader: decode(encoded) -> the original bytes.

Works in a fresh Python process from the encoded bytes alone: everything the
decoder needs is either in the encoded bytes (mode, length, stream) or in
the code itself (the model, which starts from the same state as the encoder's).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from container import unpack  # noqa: E402


def decode(encoded: bytes) -> bytes:
    return unpack(encoded)
