"""The predictor: gives P(next bit == 1) from everything seen so far.

Interface used by container.py (and nothing else):
    p()          -> probability that the next bit is 1, int in [1, 65535] (out of 65536)
    update(bit)  -> learn from the actual bit

The same class runs in the encoder and in the decoder. Both see the same bits
in the same order, so both produce identical predictions.

Stage 1: a single order-0 model. Its context is the bits already seen of the
current byte, so together the 255 counters give an adaptive byte distribution
(the order-0 empirical distribution, learned online).
"""

PROB_ONE = 1 << 16            # probabilities are out of 65536
P_MIN, P_MAX = 1, PROB_ONE - 1

# Adaptation speed for a counter that has seen n bits: step ~ 1/(n + 1.5).
# Early on the counter moves fast (close to the empirical frequency); later
# it moves slowly, but never slower than 1/(LIMIT + 1.5) so it can still track
# changes in the data.
COUNT_LIMIT = 255
RATE = [int(65536 / (n + 1.5)) for n in range(COUNT_LIMIT + 1)]


class Order0:
    """Adaptive bit counters indexed by the partial byte (1..255)."""

    def __init__(self):
        self.prob = [PROB_ONE // 2] * 256   # P(bit == 1) per context, 16-bit
        self.count = [0] * 256              # how many bits each context saw
        self.ctx = 1                        # 1 followed by the bits seen so far

    def p(self):
        return self.prob[self.ctx]

    def update(self, bit):
        c = self.ctx
        n = self.count[c]
        target = P_MAX if bit else 0
        self.prob[c] += ((target - self.prob[c]) * RATE[n]) >> 16
        if n < COUNT_LIMIT:
            self.count[c] = n + 1
        c = (c << 1) | bit
        self.ctx = c if c < 256 else 1      # byte finished: restart


class Predictor:
    def __init__(self):
        self.model = Order0()

    def p(self):
        p = self.model.p()
        return P_MIN if p < P_MIN else P_MAX if p > P_MAX else p

    def update(self, bit):
        self.model.update(bit)
