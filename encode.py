import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from container import pack  # noqa: E402


def encode(data: bytes) -> bytes:
    return pack(data)
