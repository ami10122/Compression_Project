"""Binary arithmetic coder (lecture notes, section 3.3.1).

The interval [0, 1) is represented by 32-bit integers [x1, x2] (inclusive).
For each bit, with p = P(bit == 1) as a 16-bit integer (p / 65536):

    xmid = x1 + ((x2 - x1) >> 16) * p        # x1 <= xmid < x2
    bit 1 -> keep [x1, xmid]
    bit 0 -> keep [xmid + 1, x2]

The kept part has size ~ p (or 1 - p) times the old one, so coding the bit
costs ~ log2(1/p) bits. When x1 and x2 agree on their top byte, that byte is
final: the encoder writes it, the decoder reads one more input byte, and both
ends shift left by 8 bits (renormalization), so precision never runs out.

The decoder keeps x, the 32-bit window of the compressed stream at the same
position, and decides the bit by checking which part x falls in: x <= xmid
means bit 1.

For speed, this per-bit step is written inline in the bit loop in model.py
(a function call per bit is expensive in Python). This module holds the
parts that run once per file: starting the decoder and finishing the encoder.
Only integer arithmetic is used, so encoder and decoder compute identical values.
"""

MASK32 = 0xFFFFFFFF
TOP = 0xFF000000
PAD = 0xFF                     # value of bytes read past the end of the stream


def finish(out, x1):
    """End the encoder's output.

    One more byte is enough: the decoder pads with 0xFF bytes, and the value
    (top byte of x1, FF, FF, FF) lies inside [x1, x2]. Trailing 0xFF bytes are
    redundant for the same reason, so they are dropped.
    """
    out.append(x1 >> 24)
    end = len(out)
    while end and out[end - 1] == PAD:
        end -= 1
    return bytes(out[:end])


def start(stream):
    """Start the decoder: x = the first 4 bytes of the stream (padded)."""
    head = bytes(stream[:4]) + bytes([PAD]) * 4
    return int.from_bytes(head[:4], "big"), 4
