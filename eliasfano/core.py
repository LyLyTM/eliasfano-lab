"""Elias-Fano encoding of monotone integer sequences, from scratch.

A strictly increasing sequence of n values from a universe [0, U) is split
at l low bits.  The high parts are stored as a unary bitvector (value i
sets bit high_i + i), the low parts packed verbatim.  With
l ~ log2(U/n) the total is about n * (2 + log2(U/n)) bits, yet access,
rank, predecessor and successor stay fast because the high bitvector
supports rank/select in (near) constant time.

Everything here is pure standard library: 64-bit words in array('Q'),
block prefix popcounts for rank, binary search over block prefixes plus
in-word bit tricks for select.  No third-party code.
"""

from __future__ import annotations

import bisect
from array import array
from math import log2

WORD_BITS = 64


def _popcount(x: int) -> int:
    return x.bit_count()


def _select_in_word(word: int, k: int) -> int:
    """Position of the k-th set bit (0-based k) inside a 64-bit word."""
    for _ in range(k):
        word &= word - 1
    return (word & -word).bit_length() - 1


class BitVector:
    """Static bitvector with rank1/rank0/select1/select0.

    Bits are packed LSB-first into 64-bit words.  A prefix popcount is
    stored every ``block_bits`` bits (a multiple of 64); rank then costs
    one prefix lookup plus at most block_bits/64 word popcounts, and
    select costs a binary search over prefixes plus a short word scan.
    The auxiliary space is exactly 64 bits per block in this
    implementation (a Python int in an array('Q')), which the benchmark
    accounts for honestly instead of hiding it.
    """

    def __init__(self, length: int, block_bits: int = 512):
        if length < 0:
            raise ValueError("length must be >= 0")
        if block_bits % WORD_BITS or block_bits <= 0:
            raise ValueError("block_bits must be a positive multiple of 64")
        self.length = length
        self.block_bits = block_bits
        self.words = array("Q", bytes(8 * ((length + WORD_BITS - 1) // WORD_BITS)))
        self._prefix: array | None = None
        self._ones = 0

    @classmethod
    def from_positions(cls, length: int, positions, block_bits: int = 512):
        bv = cls(length, block_bits)
        for p in positions:
            bv.set(p)
        bv.build()
        return bv

    def set(self, pos: int) -> None:
        if not 0 <= pos < self.length:
            raise IndexError(pos)
        if self._prefix is not None:
            raise RuntimeError("cannot set bits after build()")
        self.words[pos // WORD_BITS] |= 1 << (pos % WORD_BITS)

    def build(self) -> "BitVector":
        words_per_block = self.block_bits // WORD_BITS
        prefix = array("Q")
        total = 0
        for start in range(0, len(self.words), words_per_block):
            prefix.append(total)
            for w in self.words[start:start + words_per_block]:
                total += _popcount(w)
        prefix.append(total)
        self._prefix = prefix
        self._ones = total
        return self

    def _require_built(self) -> None:
        if self._prefix is None:
            raise RuntimeError("call build() before querying")

    @property
    def ones(self) -> int:
        self._require_built()
        return self._ones

    def access(self, pos: int) -> int:
        if not 0 <= pos < self.length:
            raise IndexError(pos)
        return (self.words[pos // WORD_BITS] >> (pos % WORD_BITS)) & 1

    def rank1(self, pos: int) -> int:
        """Number of set bits in [0, pos)."""
        self._require_built()
        if not 0 <= pos <= self.length:
            raise IndexError(pos)
        block = pos // self.block_bits
        total = self._prefix[block]
        word_start = block * (self.block_bits // WORD_BITS)
        word_end = pos // WORD_BITS
        for wi in range(word_start, word_end):
            total += _popcount(self.words[wi])
        rem = pos % WORD_BITS
        if rem:
            total += _popcount(self.words[word_end] & ((1 << rem) - 1))
        return total

    def rank0(self, pos: int) -> int:
        return pos - self.rank1(pos)

    def select1(self, k: int) -> int:
        """Position of the k-th set bit (0-based)."""
        self._require_built()
        if not 0 <= k < self._ones:
            raise IndexError(k)
        # Largest block whose prefix is <= k.
        block = bisect.bisect_right(self._prefix, k) - 1
        remaining = k - self._prefix[block]
        wi = block * (self.block_bits // WORD_BITS)
        while True:
            word = self.words[wi]
            c = _popcount(word)
            if remaining < c:
                return wi * WORD_BITS + _select_in_word(word, remaining)
            remaining -= c
            wi += 1

    def select0(self, k: int) -> int:
        """Position of the k-th clear bit (0-based) within [0, length).

        Zeros before block b are b*block_bits - prefix[b] (monotone in
        b), so the block is found by binary search on that formula with
        no extra stored array, then words are scanned inverted.
        """
        self._require_built()
        zeros = self.length - self._ones
        if not 0 <= k < zeros:
            raise IndexError(k)
        nblocks = len(self._prefix) - 1
        lo, hi = 0, nblocks
        while lo < hi:
            mid = (lo + hi + 1) // 2
            zeros_before = min(mid * self.block_bits, self.length) - self._prefix[mid]
            if zeros_before <= k:
                lo = mid
            else:
                hi = mid - 1
        block = lo
        remaining = k - (min(block * self.block_bits, self.length)
                         - self._prefix[block])
        wi = block * (self.block_bits // WORD_BITS)
        while True:
            word = ~self.words[wi] & ((1 << WORD_BITS) - 1)
            # Mask off bits beyond length in the final word.
            excess = (wi + 1) * WORD_BITS - self.length
            if excess > 0:
                word &= (1 << (WORD_BITS - excess)) - 1
            c = _popcount(word)
            if remaining < c:
                return wi * WORD_BITS + _select_in_word(word, remaining)
            remaining -= c
            wi += 1

    def storage_bits(self) -> int:
        """Honest storage: words + 64-bit block prefixes."""
        self._require_built()
        return len(self.words) * WORD_BITS + len(self._prefix) * WORD_BITS

    def payload_bits(self) -> int:
        """Theoretical payload: exactly ``length`` bits."""
        return self.length


class _PackedLow:
    """l-bit values packed LSB-first into 64-bit words."""

    def __init__(self, n: int, l: int):
        self.n = n
        self.l = l
        total_bits = n * l
        self.words = array("Q", bytes(8 * ((total_bits + WORD_BITS - 1) // WORD_BITS)))

    def set(self, i: int, value: int) -> None:
        if self.l == 0:
            if value:
                raise ValueError("nonzero value with l=0")
            return
        value &= (1 << self.l) - 1
        pos = i * self.l
        written = 0
        while written < self.l:
            wi, off = divmod(pos + written, WORD_BITS)
            take = min(WORD_BITS - off, self.l - written)
            chunk = (value >> written) & ((1 << take) - 1)
            self.words[wi] |= chunk << off
            written += take

    def get(self, i: int) -> int:
        if self.l == 0:
            return 0
        pos = i * self.l
        value = 0
        read = 0
        while read < self.l:
            wi, off = divmod(pos + read, WORD_BITS)
            take = min(WORD_BITS - off, self.l - read)
            chunk = (self.words[wi] >> off) & ((1 << take) - 1)
            value |= chunk << read
            read += take
        return value

    def storage_bits(self) -> int:
        return len(self.words) * WORD_BITS

    def payload_bits(self) -> int:
        return self.n * self.l


def optimal_l(n: int, universe: int, max_value: int) -> int:
    """l minimising exact payload bits: (max_value >> l) + n + n*l.

    The textbook choice floor(log2(U/n)) is close but, as the benchmark
    shows, exact minimisation over the actual maximum often saves a
    fraction of a bit per element and never loses.
    """
    if n <= 0:
        return 0
    best_l, best_bits = 0, None
    for l in range(0, max(1, universe.bit_length()) + 1):
        bits = (max_value >> l) + n + n * l
        if best_bits is None or bits < best_bits:
            best_l, best_bits = l, bits
    return best_l


def textbook_l(n: int, universe: int) -> int:
    if n <= 0 or universe <= n:
        return 0
    return max(0, int(log2(universe / n)))


class EliasFano:
    """Elias-Fano encoding of a strictly increasing sequence.

    ``universe`` is an exclusive upper bound; when omitted it defaults
    to max(values) + 1, which is the tightest possible bound and (see
    benchmark) matters: a loose universe inflates l and wastes bits.
    """

    def __init__(self, values, universe: int | None = None,
                 l: int | None = None, block_bits: int = 512):
        vals = list(values)
        for a, b in zip(vals, vals[1:]):
            if b <= a:
                raise ValueError("values must be strictly increasing")
        if vals and vals[0] < 0:
            raise ValueError("values must be >= 0")
        self.n = len(vals)
        self.universe = universe if universe is not None else (vals[-1] + 1 if vals else 0)
        if vals and vals[-1] >= self.universe:
            raise ValueError("value outside universe")
        max_value = vals[-1] if vals else 0
        self.l = optimal_l(self.n, self.universe, max_value) if l is None else l
        if self.l < 0:
            raise ValueError("l must be >= 0")
        high_len = (max_value >> self.l) + self.n if self.n else 0
        self.high = BitVector.from_positions(
            high_len,
            [(v >> self.l) + i for i, v in enumerate(vals)],
            block_bits=block_bits,
        )
        self.low = _PackedLow(self.n, self.l)
        low_mask = (1 << self.l) - 1 if self.l else 0
        for i, v in enumerate(vals):
            self.low.set(i, v & low_mask)

    def __len__(self) -> int:
        return self.n

    def access(self, i: int) -> int:
        if not 0 <= i < self.n:
            raise IndexError(i)
        high_part = self.high.select1(i) - i
        return (high_part << self.l) | self.low.get(i)

    __getitem__ = access

    def to_list(self) -> list[int]:
        return [self.access(i) for i in range(self.n)]

    def count_lt(self, x: int) -> int:
        """Number of stored values < x.

        Fast path through the high bitvector: h_i equals the number of
        zeros before the i-th set bit, so values with high part < hx
        are exactly the set bits before the (hx-1)-th zero (0-based).
        Within the equal-high group, low parts are increasing, so a
        short binary search over packed lows finishes the count -- no
        select1 per probe, unlike binary search over access().
        """
        if x <= 0 or self.n == 0:
            return 0
        hx = x >> self.l
        lx = x & ((1 << self.l) - 1) if self.l else 0
        zeros = self.high.length - self.n  # equals max high part
        if hx > zeros:
            return self.n
        start = self.high.rank1(self.high.select0(hx - 1)) if hx else 0
        end = self.high.rank1(self.high.select0(hx)) if hx < zeros else self.n
        lo, hi = start, end
        while lo < hi:
            mid = (lo + hi) // 2
            if self.low.get(mid) < lx:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def count_leq(self, x: int) -> int:
        return self.count_lt(x + 1)

    def contains(self, x: int) -> bool:
        i = self.count_lt(x)
        return i < self.n and self.access(i) == x

    __contains__ = contains

    def predecessor(self, x: int) -> int | None:
        """Largest stored value <= x, or None."""
        i = self.count_leq(x)
        return self.access(i - 1) if i else None

    def successor(self, x: int) -> int | None:
        """Smallest stored value >= x, or None."""
        i = self.count_lt(x)
        return self.access(i) if i < self.n else None

    def range_count(self, lo: int, hi: int) -> int:
        """Number of stored values in [lo, hi)."""
        if hi <= lo:
            return 0
        return self.count_lt(hi) - self.count_lt(lo)

    def range_values(self, lo: int, hi: int) -> list[int]:
        start = self.count_lt(lo)
        out = []
        for i in range(start, self.n):
            v = self.access(i)
            if v >= hi:
                break
            out.append(v)
        return out

    def payload_bits(self) -> int:
        return self.high.payload_bits() + self.low.payload_bits()

    def storage_bits(self) -> int:
        return self.high.storage_bits() + self.low.storage_bits()

    def bits_per_element(self) -> float:
        return self.payload_bits() / self.n if self.n else 0.0


def encode_nondecreasing(values, universe: int | None = None) -> EliasFano:
    """Encode a non-decreasing sequence via the v_i + i transform.

    Duplicates become strictly increasing at the cost of widening the
    universe by n; decoding subtracts the index back off.
    """
    vals = list(values)
    for a, b in zip(vals, vals[1:]):
        if b < a:
            raise ValueError("values must be non-decreasing")
    shifted = [v + i for i, v in enumerate(vals)]
    bound = None if universe is None else universe + len(vals)
    return EliasFano(shifted, universe=bound)


def decode_nondecreasing(ef: EliasFano) -> list[int]:
    return [ef.access(i) - i for i in range(ef.n)]


def intersect_two_pointer(a: EliasFano, b: EliasFano) -> list[int]:
    """Intersection by walking both sequences with access()."""
    out = []
    i = j = 0
    while i < a.n and j < b.n:
        va, vb = a.access(i), b.access(j)
        if va == vb:
            out.append(va)
            i += 1
            j += 1
        elif va < vb:
            i += 1
        else:
            j += 1
    return out


def intersect_galloping(a: EliasFano, b: EliasFano) -> list[int]:
    """Intersection iterating the shorter list, galloping in the longer.

    Each step jumps with count_lt (binary search over access), so the
    cost tracks the shorter list times a log factor instead of the sum
    of both lengths -- the win when list sizes are very unbalanced,
    which is the classic inverted-index case.
    """
    if a.n > b.n:
        a, b = b, a
    out = []
    j = 0
    for i in range(a.n):
        va = a.access(i)
        j = b.count_lt(va)
        if j < b.n and b.access(j) == va:
            out.append(va)
    return out


def naive_bits(n: int, universe: int) -> int:
    """Bits for n fixed-width values from [0, universe)."""
    width = max(1, (universe - 1).bit_length()) if universe > 1 else 1
    return n * width


def varint_delta_bytes(values) -> int:
    """Bytes for delta + unsigned LEB128 varint encoding (baseline)."""
    total = 0
    prev = 0
    for i, v in enumerate(values):
        delta = v if i == 0 else v - prev
        prev = v
        total += max(1, (delta.bit_length() + 6) // 7)
    return total
