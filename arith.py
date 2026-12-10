"""Binary arithmetic coder (lecture notes, section 3.3.1).

The interval [0, 1) is represented by 32-bit integers [x1, x2]. For each bit,
the interval is split in proportion to p = P(bit == 1) and the matching part
is kept. When x1 and x2 agree on their top byte, that byte is final: it is
written out and both ends are shifted left by 8 bits (renormalization), so
the coder never runs out of precision.

Probabilities are 16-bit integers: p in [1, 65535] means P(bit == 1) = p / 65536.
Only integer arithmetic is used, so encoder and decoder compute identical values.
"""

PROB_BITS = 16
MASK32 = 0xFFFFFFFF
TOP = 0xFF000000


class ArithEncoder:
    def __init__(self):
        self.x1 = 0          # low end of the interval (inclusive)
        self.x2 = MASK32     # high end of the interval (inclusive)
        self.out = bytearray()

    def code(self, bit, p):
        """Encode one bit with P(bit == 1) = p / 65536. Returns the bit."""
        x1, x2 = self.x1, self.x2
        xmid = x1 + ((x2 - x1) >> PROB_BITS) * p   # x1 <= xmid < x2
        if bit:
            x2 = xmid          # bit 1 -> [x1, xmid]
        else:
            x1 = xmid + 1      # bit 0 -> [xmid + 1, x2]
        while not ((x1 ^ x2) & TOP):   # top byte settled: emit it
            self.out.append(x2 >> 24)
            x1 = (x1 << 8) & MASK32
            x2 = ((x2 << 8) & MASK32) | 0xFF
        self.x1, self.x2 = x1, x2
        return bit

    def flush(self):
        # One byte is enough: the decoder pads with 0xFF bytes, and
        # (top byte of x1, FF, FF, FF) lies inside [x1, x2].
        self.out.append(self.x1 >> 24)
        # Trailing 0xFF bytes are redundant for the same reason: drop them.
        end = len(self.out)
        while end and self.out[end - 1] == 0xFF:
            end -= 1
        return bytes(self.out[:end])


class ArithDecoder:
    def __init__(self, stream):
        self.data = stream
        self.pos = 0
        self.x1 = 0
        self.x2 = MASK32
        self.x = 0
        for _ in range(4):
            self.x = (self.x << 8) | self._next_byte()

    def _next_byte(self):
        if self.pos < len(self.data):
            b = self.data[self.pos]
            self.pos += 1
            return b
        return 0xFF            # padding, matches what flush() dropped

    def code(self, _bit, p):
        """Decode one bit with P(bit == 1) = p / 65536. Same signature as
        the encoder's code(), so the model loop can call either one."""
        x1, x2 = self.x1, self.x2
        xmid = x1 + ((x2 - x1) >> PROB_BITS) * p
        if self.x <= xmid:
            bit = 1
            x2 = xmid
        else:
            bit = 0
            x1 = xmid + 1
        while not ((x1 ^ x2) & TOP):
            x1 = (x1 << 8) & MASK32
            x2 = ((x2 << 8) & MASK32) | 0xFF
            self.x = ((self.x << 8) & MASK32) | self._next_byte()
        self.x1, self.x2 = x1, x2
        return bit
