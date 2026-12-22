import bisect
import random
import unittest

from eliasfano import (
    BitVector,
    EliasFano,
    decode_nondecreasing,
    encode_nondecreasing,
    intersect_galloping,
    intersect_two_pointer,
    naive_bits,
    optimal_l,
    textbook_l,
    varint_delta_bytes,
)


def random_sorted(rng, n, universe):
    return sorted(rng.sample(range(universe), n))


class TestBitVector(unittest.TestCase):
    def test_rank_select_oracle(self):
        rng = random.Random(42)
        for length in (0, 1, 63, 64, 65, 511, 512, 513, 5000):
            positions = sorted(p for p in range(length) if rng.random() < 0.3)
            bv = BitVector.from_positions(length, positions)
            self.assertEqual(bv.ones, len(positions))
            for k, p in enumerate(positions):
                self.assertEqual(bv.select1(k), p)
            zeros = [p for p in range(length) if p not in set(positions)]
            for k, p in enumerate(zeros):
                self.assertEqual(bv.select0(k), p)
            for pos in range(0, length + 1, max(1, length // 37)):
                self.assertEqual(bv.rank1(pos), bisect.bisect_left(positions, pos))
                self.assertEqual(bv.rank0(pos), pos - bisect.bisect_left(positions, pos))

    def test_block_sizes_agree(self):
        rng = random.Random(7)
        positions = sorted(rng.sample(range(10000), 2000))
        ref = BitVector.from_positions(10000, positions, block_bits=512)
        for block in (64, 128, 1024, 4096):
            bv = BitVector.from_positions(10000, positions, block_bits=block)
            for k in range(0, 2000, 97):
                self.assertEqual(bv.select1(k), ref.select1(k))
            for pos in range(0, 10001, 613):
                self.assertEqual(bv.rank1(pos), ref.rank1(pos))

    def test_errors(self):
        bv = BitVector.from_positions(10, [3])
        with self.assertRaises(IndexError):
            bv.select1(1)
        with self.assertRaises(IndexError):
            bv.rank1(11)
        with self.assertRaises(RuntimeError):
            bv.set(4)
        with self.assertRaises(ValueError):
            BitVector(10, block_bits=100)


class TestEliasFano(unittest.TestCase):
    def test_roundtrip_random(self):
        rng = random.Random(1234)
        for n, universe in ((0, 0), (1, 1), (1, 10**9), (10, 10), (10, 1000),
                            (100, 100), (1000, 10**6), (5000, 2**32)):
            vals = random_sorted(rng, n, universe) if n else []
            ef = EliasFano(vals, universe=universe or None)
            self.assertEqual(ef.to_list(), vals)
            self.assertEqual(len(ef), n)

    def test_dense_l_zero(self):
        vals = list(range(1000))
        ef = EliasFano(vals)
        self.assertEqual(ef.l, 0)
        self.assertEqual(ef.payload_bits(), 1999)  # high len 999+1000, low 0
        self.assertEqual(ef.to_list(), vals)

    def test_queries_oracle(self):
        rng = random.Random(99)
        vals = random_sorted(rng, 500, 100000)
        ef = EliasFano(vals)
        for x in [rng.randrange(-5, 100005) for _ in range(300)] + vals[:20]:
            self.assertEqual(ef.count_lt(x), bisect.bisect_left(vals, x))
            self.assertEqual(ef.count_leq(x), bisect.bisect_right(vals, x))
            self.assertEqual(ef.contains(x), x in set(vals))
            i = bisect.bisect_right(vals, x)
            self.assertEqual(ef.predecessor(x), vals[i - 1] if i else None)
            j = bisect.bisect_left(vals, x)
            self.assertEqual(ef.successor(x), vals[j] if j < len(vals) else None)
        for lo, hi in ((0, 100000), (12345, 54321), (50000, 50000), (90000, 10)):
            expect = [v for v in vals if lo <= v < hi]
            self.assertEqual(ef.range_count(lo, hi), len(expect))
            self.assertEqual(ef.range_values(lo, hi), expect)

    def test_payload_formula(self):
        rng = random.Random(5)
        vals = random_sorted(rng, 1000, 10**7)
        ef = EliasFano(vals)
        self.assertEqual(ef.payload_bits(),
                         (vals[-1] >> ef.l) + len(vals) + len(vals) * ef.l)
        self.assertLess(ef.payload_bits(), naive_bits(len(vals), 10**7))

    def test_optimal_l_never_worse_than_textbook(self):
        rng = random.Random(11)
        for _ in range(200):
            n = rng.randrange(1, 5000)
            universe = rng.randrange(n, 2**40)
            max_value = rng.randrange(n - 1, universe)
            l_opt = optimal_l(n, universe, max_value)
            l_txt = textbook_l(n, universe)
            bits = lambda l: (max_value >> l) + n + n * l
            self.assertLessEqual(bits(l_opt), bits(l_txt))
            for l in range(0, 45):
                self.assertLessEqual(bits(l_opt), bits(l))

    def test_loose_universe_free_with_optimal_l_costly_with_textbook(self):
        vals = list(range(0, 100000, 10))  # n=10000, max ~100k
        tight = EliasFano(vals)
        loose = EliasFano(vals, universe=2**32)
        self.assertEqual(tight.to_list(), loose.to_list())
        # Exact-optimal l depends on the actual maximum, not the
        # declared universe, so a loose universe costs nothing...
        self.assertEqual(loose.l, tight.l)
        self.assertEqual(loose.payload_bits(), tight.payload_bits())
        # ...while forcing the textbook l from the loose universe does.
        forced = EliasFano(vals, universe=2**32, l=textbook_l(len(vals), 2**32))
        self.assertGreater(forced.l, tight.l)
        self.assertGreater(forced.payload_bits(), tight.payload_bits())

    def test_validation(self):
        with self.assertRaises(ValueError):
            EliasFano([1, 1, 2])
        with self.assertRaises(ValueError):
            EliasFano([3, 2])
        with self.assertRaises(ValueError):
            EliasFano([-1, 2])
        with self.assertRaises(ValueError):
            EliasFano([1, 5], universe=5)
        ef = EliasFano([10, 20])
        with self.assertRaises(IndexError):
            ef.access(2)

    def test_nondecreasing_transform(self):
        rng = random.Random(3)
        vals = sorted(rng.randrange(0, 1000) for _ in range(500))
        ef = encode_nondecreasing(vals)
        self.assertEqual(decode_nondecreasing(ef), vals)
        with self.assertRaises(ValueError):
            encode_nondecreasing([2, 1])

    def test_intersections_oracle(self):
        rng = random.Random(2024)
        for na, nb, universe in ((0, 100, 1000), (100, 0, 1000), (10, 5000, 100000),
                                 (5000, 10, 100000), (1000, 1000, 5000),
                                 (2000, 2000, 10**7)):
            a = random_sorted(rng, na, universe)
            b = random_sorted(rng, nb, universe)
            ea, eb = EliasFano(a), EliasFano(b)
            expect = sorted(set(a) & set(b))
            self.assertEqual(intersect_two_pointer(ea, eb), expect)
            self.assertEqual(intersect_galloping(ea, eb), expect)

    def test_varint_baseline(self):
        self.assertEqual(varint_delta_bytes([]), 0)
        self.assertEqual(varint_delta_bytes([0]), 1)
        self.assertEqual(varint_delta_bytes([0, 1, 2, 300]), 1 + 1 + 1 + 2)
        self.assertEqual(varint_delta_bytes([2**28]), 5)

    def test_storage_overhead_positive(self):
        vals = list(range(0, 100000, 7))
        ef = EliasFano(vals)
        self.assertGreater(ef.storage_bits(), ef.payload_bits())
        # Overhead is word rounding + block prefixes: bounded and small.
        self.assertLess(ef.storage_bits() - ef.payload_bits(),
                        ef.payload_bits() // 4)


if __name__ == "__main__":
    unittest.main()
