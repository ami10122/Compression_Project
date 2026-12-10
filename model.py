"""The model: predicts each bit of the file from everything seen before it.

Stage 2: context mixing.

  * Six context models. Model k predicts the next bit from the last k bytes
    (k = 0, 1, 2, 3, 4, 6) plus the bits already seen of the current byte.
    Each context has an adaptive counter: a probability that moves toward the
    bits it sees, fast at first (step ~ 1/(n + 1.5) after n bits) and slower
    later, but never slower than 1/(limit + 1.5).
  * A mixer combines the six predictions into one: a weighted sum in the
    "stretch" domain st(p) = ln(p / (1 - p)), squashed back to a probability.
    The weights are learned online by gradient descent on the coding cost
    log2(1 / p(actual bit)), so models that predict well get more weight.
    There is a separate weight vector for each partial-byte state c0.

The whole bit loop lives in one function, code(), used by BOTH the encoder
and the decoder. Only the coder differs: the encoder's coder writes the known
bit, the decoder's coder reads it. Because the model code is shared, the two
sides cannot make different predictions. (Keeping the loop in one function,
with the model state in local variables, is also what makes it fast enough
in pure Python.)

Everything that affects predictions is integer arithmetic. The stretch and
squash tables are built once with floating point, the same way on both sides.
"""
import math

PROB_ONE = 1 << 16                 # probabilities are 16-bit: p / 65536
P_MIN, P_MAX = 32, PROB_ONE - 32

# ------------------------------------------------------------------ tables
# stretch: 16-bit probability -> ln(p/(1-p)) * 256, clamped to [-2047, 2047]
STRETCH = [max(-2047, min(2047, round(256 * math.log((i + 0.5) / (PROB_ONE - i - 0.5)))))
           for i in range(PROB_ONE)]
# squash: the inverse. index d + 2047 for d in [-2047, 2047] -> 16-bit probability
SQUASH = [max(P_MIN, min(P_MAX, int(PROB_ONE / (1 + math.exp(-d / 256)))))
          for d in range(-2047, 2048)]

# counter step after n observations: ~ 1/(n + 1.5), as a 16-bit fraction
RATE = [int(65536 / (n + 1.5)) for n in range(1024)]

# ------------------------------------------------------------------ settings
HASH_BITS = 20                     # slots per hashed model (orders 2, 3, 4, 6)
LIMIT_LO = 255                     # counter limit, orders 0-1
LIMIT_HI = 127                     # counter limit, hashed orders (adapt faster)
MIX_LR = 16                         # mixer learning rate (tuned on dev corpus)
MIX_SHIFT = 14
W_INIT = 10000                     # initial weight ~0.15 (16 fractional bits)

HASH_MASK = (1 << HASH_BITS) - 1
C0_MUL = (0x9E3779B1 & HASH_MASK) | 1   # odd: distinct c0 -> distinct slots in a context
N_IN = 7                                # 6 models + bias


def _hash(ctx_int, order):
    """Hash the last `order` bytes (packed in an int) to a slot base."""
    x = ((ctx_int + 1) * (0x9E3779B1 + 2 * order)) & 0xFFFFFFFFFFFF
    x ^= x >> 23
    x = (x * 0x2545F491) & 0xFFFFFFFF
    return x >> (32 - HASH_BITS)


def code(coder, n, data=None):
    """Run the model over n bytes.

    Encoder: data is the input; coder.code(bit, p) writes each bit.
    Decoder: data is None; coder.code(None, p) returns each bit,
             and the reconstructed bytes are returned.
    """
    code_bit = coder.code
    ST, SQ, RT = STRETCH, SQUASH, RATE
    M = HASH_MASK
    lr, msh, lim_lo, lim_hi = MIX_LR, MIX_SHIFT, LIMIT_LO, LIMIT_HI   # settings as locals

    # counters: probability tables and observation counts, one pair per model
    P0, N0 = [32768] * 256, [0] * 256              # order 0: index c0
    P1, N1 = [32768] * 65536, [0] * 65536          # order 1: (prev byte, c0)
    S = 1 << HASH_BITS
    P2, N2 = [32768] * S, [0] * S                  # orders 2, 3, 4, 6: hashed
    P3, N3 = [32768] * S, [0] * S
    P4, N4 = [32768] * S, [0] * S
    P6, N6 = [32768] * S, [0] * S
    W = [[W_INIT] * N_IN for _ in range(256)]       # mixer weights, one vector per c0

    out = bytearray()
    hist = 0                                       # last 8 bytes, packed
    b1 = h2 = h3 = h4 = h6 = 0                     # per-byte context bases

    for pos in range(n):
        byte = data[pos] if data is not None else 0
        c0 = 1
        for shift in range(7, -1, -1):
            # ---- predict: look up each model, mix in the stretch domain
            hc = c0 * C0_MUL
            i1 = b1 | c0
            i2 = (h2 + hc) & M
            i3 = (h3 + hc) & M
            i4 = (h4 + hc) & M
            i6 = (h6 + hc) & M
            s0 = ST[P0[c0]]
            s1 = ST[P1[i1]]
            s2 = ST[P2[i2]]
            s3 = ST[P3[i3]]
            s4 = ST[P4[i4]]
            s6 = ST[P6[i6]]
            w = W[c0]
            dot = (w[0] * s0 + w[1] * s1 + w[2] * s2 + w[3] * s3
                   + w[4] * s4 + w[5] * s6 + (w[6] << 8)) >> 16
            if dot > 2047:
                dot = 2047
            elif dot < -2047:
                dot = -2047
            p = SQ[dot + 2047]

            # ---- code the bit (write it, or read it)
            bit = code_bit((byte >> shift) & 1, p)

            # ---- train the mixer: gradient step on the coding cost
            err = (((bit << 16) - p) * lr) >> 4
            w[0] += (s0 * err) >> msh
            w[1] += (s1 * err) >> msh
            w[2] += (s2 * err) >> msh
            w[3] += (s3 * err) >> msh
            w[4] += (s4 * err) >> msh
            w[5] += (s6 * err) >> msh
            w[6] += (err << 8) >> msh

            # ---- update each counter toward the bit
            t = 65535 if bit else 0
            c = N0[c0]; P0[c0] += ((t - P0[c0]) * RT[c]) >> 16
            if c < lim_lo: N0[c0] = c + 1
            c = N1[i1]; P1[i1] += ((t - P1[i1]) * RT[c]) >> 16
            if c < lim_lo: N1[i1] = c + 1
            c = N2[i2]; P2[i2] += ((t - P2[i2]) * RT[c]) >> 16
            if c < lim_hi: N2[i2] = c + 1
            c = N3[i3]; P3[i3] += ((t - P3[i3]) * RT[c]) >> 16
            if c < lim_hi: N3[i3] = c + 1
            c = N4[i4]; P4[i4] += ((t - P4[i4]) * RT[c]) >> 16
            if c < lim_hi: N4[i4] = c + 1
            c = N6[i6]; P6[i6] += ((t - P6[i6]) * RT[c]) >> 16
            if c < lim_hi: N6[i6] = c + 1

            c0 = (c0 << 1) | bit

        # ---- byte done: new contexts for the next byte
        byte = c0 & 0xFF
        if data is None:
            out.append(byte)
        hist = ((hist << 8) | byte) & 0xFFFFFFFFFFFFFFFF
        b1 = byte << 8
        h2 = _hash(hist & 0xFFFF, 2)
        h3 = _hash(hist & 0xFFFFFF, 3)
        h4 = _hash(hist & 0xFFFFFFFF, 4)
        h6 = _hash(hist & 0xFFFFFFFFFFFF, 6)
    return bytes(out)
