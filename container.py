"""Compressed file format and the encode/decode loops.

    mode 1 (MODE_CM):  [0x01] [original length: 3 bytes, big endian] [arithmetic stream]
    mode 0 (MODE_RAW): [0x00] [original bytes, unchanged]

The encoder tries mode 1 and falls back to mode 0 when that is not shorter,
so no input grows by more than one byte. Input length is at most 2^20,
which fits in 3 bytes (21 bits needed).
"""
from arith import ArithDecoder, ArithEncoder
from model import Predictor

MODE_RAW = 0
MODE_CM = 1
LEN_BYTES = 3


def compress_stream(data):
    enc = ArithEncoder()
    pr = Predictor()
    for byte in data:
        for i in range(7, -1, -1):          # most significant bit first
            bit = (byte >> i) & 1
            enc.encode(bit, pr.p())
            pr.update(bit)
    return enc.flush()


def decompress_stream(stream, n):
    dec = ArithDecoder(stream)
    pr = Predictor()
    out = bytearray()
    for _ in range(n):
        byte = 0
        for _ in range(8):
            bit = dec.decode(pr.p())        # same prediction the encoder used
            pr.update(bit)
            byte = (byte << 1) | bit
        out.append(byte)
    return bytes(out)


def pack(data):
    data = bytes(data)
    if len(data) >= 1 << (8 * LEN_BYTES):
        raise ValueError("input too long")
    cm = bytes([MODE_CM]) + len(data).to_bytes(LEN_BYTES, "big") + compress_stream(data)
    if len(cm) < len(data) + 1:
        return cm
    return bytes([MODE_RAW]) + data


def unpack(encoded):
    encoded = bytes(encoded)
    mode = encoded[0]
    if mode == MODE_RAW:
        return encoded[1:]
    if mode == MODE_CM:
        n = int.from_bytes(encoded[1:1 + LEN_BYTES], "big")
        return decompress_stream(encoded[1 + LEN_BYTES:], n)
    raise ValueError("unknown mode %d" % mode)
