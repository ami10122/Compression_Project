"""Compressed file format: header, fallback, and the calls into the model.

    mode 1 (MODE_CM):  [0x01] [original length: 3 bytes, big endian] [arithmetic stream]
    mode 0 (MODE_RAW): [0x00] [original bytes, unchanged]

The encoder tries mode 1 and falls back to mode 0 when that is not shorter.
No lossless compressor can shorten every file (pigeonhole principle), and
this fallback limits the damage: no input grows by more than one byte.

The original length is stored so the decoder knows when to stop (the
arithmetic stream has no end marker). Input length is at most 2^20, which
needs 21 bits, so 3 bytes are enough.
"""
from model import code

MODE_RAW = 0
MODE_CM = 1
LEN_BYTES = 3


def compress_stream(data):
    """Model + arithmetic encoder over the whole input."""
    return code(len(data), data=data)


def decompress_stream(stream, n):
    """The same model + arithmetic decoder: rebuilds n bytes from the stream."""
    return code(n, stream=stream)


def pack(data):
    """The full compressed file for `data` (smallest of the two modes)."""
    data = bytes(data)
    if len(data) >= 1 << (8 * LEN_BYTES):
        raise ValueError("input too long")
    cm = bytes([MODE_CM]) + len(data).to_bytes(LEN_BYTES, "big") + compress_stream(data)
    if len(cm) < len(data) + 1:
        return cm
    return bytes([MODE_RAW]) + data


def unpack(encoded):
    """Inverse of pack(): read the mode byte, then rebuild the original."""
    encoded = bytes(encoded)
    mode = encoded[0]
    if mode == MODE_RAW:
        return encoded[1:]
    if mode == MODE_CM:
        n = int.from_bytes(encoded[1:1 + LEN_BYTES], "big")
        return decompress_stream(encoded[1 + LEN_BYTES:], n)
    raise ValueError("unknown mode %d" % mode)
