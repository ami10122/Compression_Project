# How the Compressor Works

Lossless compression project, "Elements of Information Theory", Hebrew University, 2026-27.

---

## 1. Summary

The compressor processes the file **one bit at a time**. For each bit it estimates the probability
that the bit is 1, and codes the bit with an arithmetic coder using that estimate. The estimate
comes from several models, each looking at the context from a different angle, and a learned
mixer that combines them. The more accurate the estimate, the shorter the output.

| | |
|---|---|
| **Model** | Context models of order 1, 2, 4, a match model (the LZ77 idea), and a learned mixer |
| **Coding** | Binary arithmetic coder on 32-bit integers |
| **Sample files** | 262,912 bytes → 136,065 bytes (4.14 bits per byte) |
| **Time for a 66KB file** | Encode + decode: 3.7 to 4.1 seconds (Python 3.13, ordinary laptop) |
| **Worst case** | An incompressible file grows by one byte only |

---

## 2. Requirements and Running

- **Python version**: 3.8 or newer. Tested on Python 3.8 and 3.13 on Windows, and 3.11, 3.12,
  3.13 on Linux. The compressed output is byte-identical across all of them.
- **Libraries**: standard library only. The submission files import just `os`, `sys`, `math`.
  No built-in compression modules are used, and nothing needs to be installed.
- **Interface**: `encode(data: bytes) -> bytes` in `encode.py`, and
  `decode(encoded: bytes) -> bytes` in `decode.py`. The decoder works in a fresh Python process,
  from the encoded bytes alone.

---

## 3. The Idea: Good Prediction Is Good Compression

By section 3.4.2 of the lecture notes (equation 3.51), if each symbol Xₜ is predicted with a
conditional distribution Q built from the previous symbols, and arithmetic-coded with it, the
expected length is at most:

**2 + H(Xⁿ) + Σₜ D(P_{Xₜ|Xᵗ⁻¹} ‖ Q_{Xₜ|Xᵗ⁻¹})**

That is, the entropy (the lower bound we cannot beat) plus a "penalty" for how far our prediction
is from the true distribution, at each step. So the compressor has two separate parts:

1. A **model** that predicts as well as possible (makes D small).
2. An **arithmetic coder** that turns the prediction into bits with almost no loss.

An arithmetic coder pays about **log₂(1/p)** bits per bit, where p is the probability the model
gave to the bit that actually occurred:

| Probability given to the actual bit | Cost in the output |
|---|---|
| 0.5 (the model knows nothing) | 1 bit, no saving |
| 0.9 (confident and right) | 0.15 bits |
| 0.99 | 0.015 bits |
| 0.1 (confident and wrong) | 3.3 bits |

If the model is right most of the time, the average is far below one bit per bit. That is the
compression.

**Why is no information lost?** No bit is "dropped". Every sequence gets a different code: what is
expected gets a short code, what is surprising gets a long one. The decoder runs exactly the same
model, so it knows exactly how the code space was divided.

**Why is the model adaptive?** It learns the statistics from the file itself while running, not in
advance. So no tables are stored in the compressed file, and the compressor works on any kind of
file without assuming anything about it.

---

## 4. Compressed File Format

```
mode 1 (compressed): [0x01] [original length: 3 bytes] [arithmetic stream]
mode 0 (fallback):   [0x00] [the original file, unchanged]
```

- The **mode byte** tells the decoder how to read what follows.
- The **length** is stored because the arithmetic stream has no end marker, and the decoder must
  know how many bytes to rebuild. The maximum length is 2²⁰, which needs 21 bits, so 3 bytes suffice.
- **Fallback**: the encoder tries mode 1. If the result is not shorter than the original plus one
  byte, it stores the original as is. By the pigeonhole principle, no lossless compressor shortens
  every file (there are 2ⁿ files of n bits and fewer than 2ⁿ shorter ones). The fallback limits the
  damage to one byte.

---

## 5. The Pipeline, Bit by Bit

```
       previous bytes + bits already seen of the current byte
                            │
        ┌──────────┬────────┴─┬──────────────┐
     order 1    order 2    order 4      match model         ← each: an estimate pᵢ
        └──────────┴────┬─────┴──────────────┘
                        │
                      mixer                                 ← one estimate: p
                        │
                arithmetic coder  ◄── the actual bit (in the encoder)
                        │
              bytes of the compressed file
```

For every bit, in three steps:

1. **Predict**: each model gives an estimate, and the mixer combines them into one probability p.
2. **Code**: the arithmetic coder codes the bit with p. In the decoder, the arithmetic decoder
   infers the bit instead.
3. **Learn**: all models and the mixer update from the actual bit.

The decoder does exactly the same, in the same order, so at every bit it has exactly the same
estimate as the encoder.

---

## 6. The Components

### 6.1 The Arithmetic Coder (section 3.3.1)

The idea: the whole file is described by **one number in [0, 1)**. Start with the whole interval;
for each bit, split the current interval in two according to the probability, and keep the part
of the bit that occurred:

- Bit 1 gets a part of size p, bit 0 a part of size 1-p.
- After all bits, the interval width is the product of the probabilities. Pointing to a number
  inside it takes about log₂(1/width) bits, i.e. the sum of log₂(1/p) over all bits.

**Integer implementation.** The interval is two 32-bit integers, `x1` and `x2`:

```
xmid = x1 + ((x2 - x1) >> 16) * p      # p is a 16-bit probability, i.e. p/65536
bit 1 → interval [x1, xmid]
bit 0 → interval [xmid + 1, x2]
```

**Renormalization.** The notes point out that arithmetic coding needs precision that grows with
the file length. The fix: when `x1` and `x2` agree on their top byte, that byte is final and will
not change. The encoder writes it out and both ends shift left by 8 bits. So the interval always
has a reasonable width and precision never runs out.

**The decoder** keeps `x`: 32 bits of the compressed stream at the same position. It computes the
same `xmid` and checks which part `x` is in: `x <= xmid` means bit 1. Then it updates the interval
exactly like the encoder.

**End of stream.** At the end the encoder writes a single byte and drops trailing `0xFF` bytes.
The decoder fills any missing byte with `0xFF`, and the resulting value lies inside the final
interval. This saves 2 to 3 bytes per file.

### 6.2 Context Models

**What a context is.** A model of order k predicts the next bit from the last k bytes and the bits
already seen of the current byte. For example, in English text "e" is very likely after "th", and
an order-2 model learns that.

**`c0`: position within the byte.** Each byte is coded as 8 binary decisions, most significant bit
first. The variable `c0` holds a 1 followed by the bits seen so far: 1 before the first bit, then
1b₇, then 1b₇b₆, and so on (values 1 to 255). Think of it as a node in a binary tree of depth 8.
It tells each model where in the byte it is and what has been seen.

**Tables.**

- Order 1: a direct table of 65,536 entries, indexed by (previous byte, `c0`).
- Orders 2 and 4: too many contexts for a direct table, so the context is **hashed** into a table
  of 2²⁰ entries. Sometimes two contexts land in the same slot (a collision). That only weakens
  the prediction a little and never breaks decoding, because the decoder collides in exactly the
  same places.

**The counter.** Each slot holds the probability that the next bit is 1, and the number n of bits
the slot has seen. After each bit:

```
p ← p + (bit - p) / (n + 1.5)
```

At first the step is large and the counter learns fast. The resulting probability stays close to
the empirical frequency of 1s in that context (similar to the Krichevsky-Trofimov estimator). An
old counter takes small steps and settles. The step never falls below a floor (n is capped at 127
or 255), so the counter can still follow changes in the data.

### 6.3 The Match Model (the LZ77 idea, section 3.4.1)

Context models see at most 4 bytes back. The match model handles long repetitions:

1. **Lookup**: at the end of each byte, it hashes the last 5 bytes and looks up the last time they
   appeared.
2. **Verify**: the hash may collide, so it counts backwards how many bytes really match. A match
   counts only if at least 5 bytes are equal.
3. **Predict**: while the match holds, it predicts that the byte that followed the earlier
   occurrence comes again, and from that, the next bit.
4. **Learned confidence**: a counter per (match length, predicted bit). The model learns by itself,
   for example, that a 30-byte match is almost always right and a 5-byte match less so.
5. **Break**: as soon as a bit disagrees, the match resets, and at the end of the byte a new match
   is looked up.

This is exactly the LZ77 idea (find an earlier occurrence and copy from it), but instead of sending
"copy from here", the copy becomes a prediction that goes through the mixer.

### 6.4 The Mixer (section 3.4)

The mixer takes four estimates (three context models and the match model) and returns one.

**Computation.**

```
sᵢ = ln(pᵢ / (1 - pᵢ))          ← "stretch": probability to the logistic scale
p  = 1 / (1 + e^(-Σ wᵢ·sᵢ))     ← "squash": weighted sum, back to a probability
```

On the logistic scale, probability 0.5 is 0, confidence in 1 is a large positive number, and
confidence in 0 is a large negative number. A weighted sum on this scale naturally gives weight to
models that are confident.

**Learning.** The coding cost of a bit is -ln(p(bit)). Its derivative with respect to weight wᵢ is
-(bit - p)·sᵢ, so after every bit:

```
wᵢ ← wᵢ + η · (bit - p) · sᵢ
```

This is gradient descent on the coding cost itself. A model that was right gains weight; a model
that was wrong loses it.

**Several weight sets.** There is a separate weight set for each value of `c0` (position in the
byte) and each state of the match model (active or not): 512 sets in total. So the mixer learns,
for example, to trust the match model only when there is a match, and to weigh orders differently
at the start and end of a byte. There is also a constant (bias) input.

**Link to the course.** Section 3.4 shows that coding with the mixture Q = (1/N)·ΣPᵢ gives
D(Pᵢ‖Q) ≤ log N for every i, i.e. at most log N bits over the right distribution among the N. The
mixer is a learned version of the same idea: it does not just "pick" the best model, it learns to
combine them, so it can be better than any of them alone.

---

## 7. Why the Decoder Gets Exactly the Same Predictions

This is the critical requirement: if at a single bit the decoder computes a different probability
than the encoder, everything after it decodes wrong.

1. **One piece of code for both sides.** The whole bit loop is one function, `code()` in
   `model.py`, called by both the encoder and the decoder. The only difference is where the bit
   comes from: the input file in the encoder, the compressed stream in the decoder. There are no
   two versions of the model that could drift apart.
2. **Integers only.** Probabilities are 16-bit integers, weights are integers with 16 fractional
   bits. No rounding errors that vary between runs.
3. **The tables.** The stretch and squash tables are computed once with floating point and rounded
   to integers. We checked that every entry is at least 3.9×10⁻⁶ away from its rounding point,
   while floating-point error is on the order of 10⁻¹². So every correct machine computes the same
   tables. Their fingerprint is identical on Windows and Linux and on all versions tested.
4. **Same initial state.** The model always starts from the same state (all probabilities one half,
   all weights equal), and depends on nothing external such as a clock or random numbers.

---

## 8. File Layout

| File | Role |
|---|---|
| `encode.py`, `decode.py` | Entry points the grader calls |
| `container.py` | Compressed file format: mode byte, length, fallback |
| `arith.py` | Explanation of the arithmetic coder, decoder start, encoder finish |
| `model.py` | The models, the mixer, and the shared bit loop (including the arithmetic coder step) |
| `dev/` | Development and test tools (not submitted) |
| `docs/` | Documents |

**Why is the arithmetic coder step written inside the loop in `model.py` and not in `arith.py`?**
In Python a function call is expensive, and a 66KB file has about half a million bits. Moving the
step into the loop saved about 9% of the time. The full explanation of the coder stays in `arith.py`.

---

## 9. Design Decisions and What Was Tried

The compressor was developed **without looking at the sample files**, because the final evaluation
also runs on other files. Instead, a test corpus of 26 varied files was built: text, code, JSON, an
executable, a database, audio, images, random data, edge cases, and synthetic files with known entropy.

| Stage | What was added | Result on the corpus |
|---|---|---|
| 1 | Arithmetic coder + order-0 model | 4.77 bits per byte (about the order-0 entropy, as expected) |
| 2 | Six context models (0,1,2,3,4,6) + mixer | 2.65 bits per byte |
| 3 | Match model | another -2.3%, but time over the limit |

**Choosing the configuration.** The full configuration was too slow. Two reduced configurations
were compared, each on its own branch:

| Configuration | Sample files | Time on a laptop |
|---|---|---|
| 1, 2, 3, 4 + match | 135,673 | 5.0 to 5.3 seconds |
| **1, 2, 4 + match** | 136,065 | **4.0 to 4.3 seconds** |

The second was chosen: it is the only one within the limit, and the compression cost is small
(0.3%). The match model makes up for most of what orders 0 and 6 contributed.

**Speeding up.** Changes that do not alter the output were verified byte for byte against stored
output (`dev/golden.py`). Changes that alter the predictions were tested on separate branches:

| Attempt | Result | Decision |
|---|---|---|
| Arithmetic coder step inside the loop | -9% time, identical output | Kept |
| Fixed-rate counters for higher orders | +2.7% size, no speed gain | Rejected |
| Smaller tables (2¹⁸) | +0.4% size, no speed gain | Rejected |

---

## 10. Results

**Sample files:**

| File | Original | Compressed | Bits per byte | Order-0 entropy |
|---|---|---|---|---|
| Samp1.bin | 65,728 | 18,057 | 2.20 | 5.26 |
| Samp2.bin | 65,728 | 21,836 | 2.66 | 3.29 |
| Samp3.bin | 65,728 | 61,027 | 7.43 | 7.80 |
| Samp4.bin | 65,728 | 35,145 | 4.28 | 5.27 |
| **Total** | 262,912 | **136,065** | 4.14 | |

On every file the compressor goes below the order-0 entropy, i.e. it exploits dependencies between
bytes, not just byte frequencies.

**Time** (encode + decode, 66KB file, laptop): 3.7 to 4.1 seconds on Python 3.13, and 5.4 to 5.9
seconds on Python 3.8 (at most 3 seconds per direction).

**Maximum-size files (2²⁰ bytes)**: work, with peak memory of about 150MB. Time is about half a
minute per direction on the development machine. No time limit is defined for this size.

**Tests passed**: about 2,000 random and structured inputs, 103 inputs at boundary lengths, four
maximum-size files, decoding in a fresh Python process, and the submission package unpacked into
an empty folder.

---

## 11. Limitations and Possible Improvements

- **Speed**: pure Python is the bottleneck. Each extra model costs about 12% to 18% of the time, so
  the number of models is limited.
- **What could be added without the time limit**: bringing back order 3 (about 1% to 3% on
  structured files), a word model for text, a model for row- or record-structured data, and a final
  probability-refinement stage (SSE / APM) as in the PAQ family of compressors.
- **Already-compressed files** (JPEG, ZIP) or random data: cannot be compressed, and the compressor
  stores them as they are plus one byte.

---

## 12. Link to the Lecture Notes

| Component | Section |
|---|---|
| Prediction → compression, cost = entropy + KL | 3.4.2, equation 3.51 |
| Arithmetic coding | 3.3.1 |
| Match model (the LZ77 idea) | 3.4.1 |
| Mixer: mixture of distributions | 3.4 |
| Variable-length, prefix-free codes | 3.1 |
| Entropy as a lower bound | 1.2 |
| KL divergence | 1.3 |
