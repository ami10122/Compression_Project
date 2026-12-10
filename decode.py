import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from container import unpack  # noqa: E402


def decode(encoded: bytes) -> bytes:
    return unpack(encoded)
