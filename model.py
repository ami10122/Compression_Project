"""The model: predicts each bit of the file from everything seen before it.

Overview (lecture notes 3.4.2, "From Prediction to Compression"):
the file is processed one bit at a time, most significant bit of each byte
first. For every bit the model gives p = P(bit == 1), the arithmetic coder
codes the bit with that probability (cost ~ log2(1/p) bits), and then every
part of the model learns from the actual bit. Better predictions mean a
shorter output.

Parts of the model:

  * Context models of order 1, 2 and 4. Model k predicts the next bit from
    the last k bytes plus the bits already seen of the current byte.
    Each context has an adaptive counter: a probability that moves toward the
    bits it sees, fast at first (step ~ 1/(n + 1.5) after n bits) and slower
    later, but never slower than 1/(limit + 1.5), so it can follow changes.
  * Match model (the LZ77 idea, lecture notes 3.4.1, used as a predictor).
    At each byte boundary it looks up the last time the previous MATCH_MIN
    bytes appeared, and checks how long the match really is. While the match
    holds, it predicts that the byte which followed last time comes again.
    Its confidence is learned per match length: a counter indexed by
    (match length, predicted bit).
  * A mixer combines all predictions into one: a weighted sum in the
    "stretch" domain st(p) = ln(p / (1 - p)), squashed back to a probability.
    The weights are learned online by gradient descent on the coding cost
    log2(1 / p(actual bit)), so models that predict well get more weight.
    The weight vector is chosen by the partial byte c0 and by whether a
    match is active, so the mixer learns how much to trust each model in
    each situation. (Lecture notes 3.4: a mixture of N distributions costs
    at most log N bits over the best one; the mixer is a learned version.)

The whole bit loop lives in one function, code(), used by BOTH the encoder
and the decoder. The only difference is one step: the encoder takes each bit
from the input and writes it with the arithmetic coder, the decoder reads it
from the compressed stream. Because the model code is shared, the two sides
cannot make different predictions. (Keeping the loop in one function, with
the model state in local variables and the arithmetic coder step written
inline, is also what makes it fast enough in pure Python. The coder itself is
explained in arith.py.)

Number formats (all integers, so encoder and decoder compute identical values):
  * probabilities: 16-bit, p / 65536
  * stretched values: ln(p / (1 - p)) * 256, in [-2047, 2047]
  * mixer weights: 16 fractional bits (65536 = 1.0)
The stretch and squash tables are built once with floating point, the same
way on both sides.
"""
import math

import arith

PROB_ONE = 1 << 16                 # probabilities are 16-bit: p / 65536
P_MIN, P_MAX = 32, PROB_ONE - 32   # never fully certain: a wrong bit stays affordable

# ------------------------------------------------------------------ tables
# stretch: 16-bit probability -> ln(p/(1-p)) * 256, clamped to [-2047, 2047]
STRETCH = [max(-2047, min(2047, round(256 * math.log((i + 0.5) / (PROB_ONE - i - 0.5)))))
           for i in range(PROB_ONE)]
# squash: the inverse. index d + 2047 for d in [-2047, 2047] -> 16-bit probability
SQUASH = [max(P_MIN, min(P_MAX, int(PROB_ONE / (1 + math.exp(-d / 256)))))
          for d in range(-2047, 2048)]

# counter step after n observations: ~ 1/(n + 1.5), as a 16-bit fraction.
# With this step the counter's probability is close to the empirical frequency
# of 1s in that context (like the Krichevsky-Trofimov estimator).
RATE = [int(65536 / (n + 1.5)) for n in range(1024)]

# ------------------------------------------------------------------ settings
HASH_BITS = 20                     # slots per hashed table (orders 2, 4 and match index)
LIMIT_LO = 255                     # counter limit, order 1 and match model
LIMIT_HI = 127                     # counter limit, hashed orders (adapt faster)
MIX_LR = 16                        # mixer learning rate (tuned on dev corpus)
MIX_SHIFT = 14                     # scale of the weight update
W_INIT = 10000                     # initial weight ~0.15 (16 fractional bits)
MATCH_MIN = 5                      # bytes of context used to find a match
MATCH_MAX = 64                     # match lengths are capped here
MATCH_LEN_CTX = 31                 # length buckets for the match counter

HASH_MASK = (1 << HASH_BITS) - 1
C0_MUL = (0x9E3779B1 & HASH_MASK) | 1   # odd: distinct c0 -> distinct slots in a context
N_IN = 5                                # mixer inputs: 3 context models + match + bias


def _hash(ctx_int, order):
    """Hash the last `order` bytes (packed in an int) to a slot base.

    Multiply-and-shift hashing: the multiplications spread the bits of the
    context over the whole word, and the top HASH_BITS bits are the result.
    `order` is mixed in so different models use different hash functions.
    """
    x = ((ctx_int + 1) * (0x9E3779B1 + 2 * order)) & 0xFFFFFFFFFFFF
    x ^= x >> 23
    x = (x * 0x2545F491) & 0xFFFFFFFF
    return x >> (32 - HASH_BITS)


def code(n, data=None, stream=None):
    """Run the model over n bytes.

    Encoder: code(n, data=input)    -> the compressed stream
    Decoder: code(n, stream=stream) -> the n reconstructed bytes
    """
    decoding = data is None

    # ---- arithmetic coder state (see arith.py)
    x1, x2 = 0, arith.MASK32       # current interval [x1, x2]
    out = bytearray()              # encoder output
    if decoding:
        x, sp = arith.start(stream)    # x: 32-bit window of the stream; sp: next byte
        slen = len(stream)

    # ---- tables and settings as local variables (much faster in Python)
    ST, SQ, RT = STRETCH, SQUASH, RATE
    M = HASH_MASK
    lr, msh, lim_lo, lim_hi = MIX_LR, MIX_SHIFT, LIMIT_LO, LIMIT_HI
    mmin, mmax = MATCH_MIN, MATCH_MAX
    mmask = (1 << (8 * MATCH_MIN)) - 1

    # ---- counters: probability table P and observation count N per model.
    # Order 1 is indexed directly: (previous byte << 8) | c0.
    # Orders 2 and 4 have too many contexts for direct tables, so the context
    # is hashed; two contexts may share a slot (a collision), which only makes
    # the prediction a bit worse, never wrong for decoding.
    P1, N1 = [32768] * 65536, [0] * 65536
    S = 1 << HASH_BITS
    P2, N2 = [32768] * S, [0] * S
    P4, N4 = [32768] * S, [0] * S
    # ---- match model: MT maps a hash of the last MATCH_MIN bytes to the
    # position right after where they last appeared; PM/NM is a counter per
    # (length bucket, predicted bit), index 0 = no match
    MT = [0] * S
    PM, NM = [32768] * (2 * (MATCH_LEN_CTX + 1)), [0] * (2 * (MATCH_LEN_CTX + 1))
    # ---- mixer weights: one vector per (match active?, c0) -> 2 * 256 vectors
    W = [[W_INIT] * N_IN for _ in range(512)]

    # ---- history
    buf = bytearray()              # all bytes so far (the output, when decoding)
    hist = 0                       # last 8 bytes, packed in one int
    b1 = h2 = h4 = 0               # per-byte context bases of orders 1, 2, 4
    mlen = 0                       # current match length (0 = no match)
    mptr = 0                       # position in buf of the byte the match predicts
    mbyte = 0                      # that byte

    for pos in range(n):
        byte = data[pos] if data is not None else 0    # encoder: the byte to code
        # c0 = a leading 1 followed by the bits seen so far of this byte:
        # 1 before the first bit, then 1b7, 1b7b6, ... (values 1..255).
        # It tells every model where in the byte we are and what came so far.
        c0 = 1
        for shift in range(7, -1, -1):

            # ================= 1. predict =================
            # slot of the current context in each table
            hc = c0 * C0_MUL
            i1 = b1 | c0
            i2 = (h2 + hc) & M
            i4 = (h4 + hc) & M
            # each model's probability, and its stretched value (mixer input)
            p1 = P1[i1]
            p2 = P2[i2]
            p4 = P4[i4]
            s1 = ST[p1]
            s2 = ST[p2]
            s4 = ST[p4]
            if mlen:                       # match active: it predicts bit ebit
                ebit = (mbyte >> shift) & 1
                im = ((mlen if mlen < MATCH_LEN_CTX else MATCH_LEN_CTX) << 1) | ebit
                w = W[256 | c0]
            else:
                im = 0
                w = W[c0]
            pm = PM[im]
            sm = ST[pm]
            # mixer: weighted sum of stretched predictions (+ bias input 256),
            # weights have 16 fractional bits -> >> 16; then back to a probability
            dot = (w[0] * s1 + w[1] * s2 + w[2] * s4 + w[3] * sm
                   + (w[4] << 8)) >> 16
            if dot > 2047:
                dot = 2047
            elif dot < -2047:
                dot = -2047
            p = SQ[dot + 2047]             # final P(bit == 1), 16-bit

            # ================= 2. code the bit =================
            # arithmetic coder step (arith.py), written inline for speed
            xmid = x1 + ((x2 - x1) >> 16) * p
            if decoding:
                bit = 1 if x <= xmid else 0        # which part of the interval is x in?
            else:
                bit = (byte >> shift) & 1          # the known bit
            if bit:
                x2 = xmid                          # bit 1: lower part, size ~ p
            else:
                x1 = xmid + 1                      # bit 0: upper part, size ~ 1 - p
            while not ((x1 ^ x2) & 0xFF000000):   # top byte settled: shift it out
                if decoding:
                    x = ((x << 8) & 0xFFFFFFFF) | (stream[sp] if sp < slen else 0xFF)
                    sp += 1
                else:
                    out.append(x2 >> 24)
                x1 = (x1 << 8) & 0xFFFFFFFF
                x2 = ((x2 << 8) & 0xFFFFFFFF) | 0xFF

            # ================= 3. learn =================
            # mixer: gradient of the coding cost w.r.t. weight i is
            # (bit - p) * input_i, so each weight moves by err * input
            err = (((bit << 16) - p) * lr) >> 4
            w[0] += (s1 * err) >> msh
            w[1] += (s2 * err) >> msh
            w[2] += (s4 * err) >> msh
            w[3] += (sm * err) >> msh
            w[4] += (err << 8) >> msh

            # counters: move each probability toward the bit by step RATE[count]
            t = 65535 if bit else 0
            c = N1[i1]; P1[i1] = p1 + (((t - p1) * RT[c]) >> 16)
            if c < lim_lo: N1[i1] = c + 1
            c = N2[i2]; P2[i2] = p2 + (((t - p2) * RT[c]) >> 16)
            if c < lim_hi: N2[i2] = c + 1
            c = N4[i4]; P4[i4] = p4 + (((t - p4) * RT[c]) >> 16)
            if c < lim_hi: N4[i4] = c + 1
            if mlen:
                c = NM[im]; PM[im] = pm + (((t - pm) * RT[c]) >> 16)
                if c < lim_lo: NM[im] = c + 1
                if bit != ebit:                    # match broken inside this byte
                    mlen = 0

            c0 = (c0 << 1) | bit

        # ================= byte done: prepare contexts for the next byte ==========
        byte = c0 & 0xFF                   # drop the leading 1
        buf.append(byte)
        hist = ((hist << 8) | byte) & 0xFFFFFFFFFFFFFFFF
        b1 = byte << 8
        h2 = _hash(hist & 0xFFFF, 2)
        h4 = _hash(hist & 0xFFFFFFFF, 4)

        # ---- match model: extend the current match, or look for a new one
        cur = pos + 1                      # = len(buf) = index of the next byte
        if mlen:                           # all 8 bits matched: the match goes on
            mptr += 1
            if mlen < mmax:
                mlen += 1
        if cur >= mmin:
            hm = _hash(hist & mmask, 100 + mmin)
            if not mlen:
                cand = MT[hm]              # where this context was seen last time
                if cand:
                    # the hash may collide, so verify: count equal bytes backwards
                    k = 0
                    while k < mmax and k < cand and buf[cand - 1 - k] == buf[cur - 1 - k]:
                        k += 1
                    if k >= mmin:
                        mlen, mptr = k, cand
            MT[hm] = cur                   # remember the newest occurrence
        if mlen:
            mbyte = buf[mptr]
    return bytes(buf) if decoding else arith.finish(out, x1)
