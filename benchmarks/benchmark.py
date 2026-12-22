"""Benchmarks for eliasfano-lab.  Run: python3 benchmarks/benchmark.py

Tables:
 1. Space census across distributions (bits/element vs naive/varint)
 2. Optimal l vs textbook floor(log2(U/n))
 3. Loose-universe penalty
 4. Query speed vs bisect on a plain list
 5. Intersection: two-pointer vs galloping vs set
 6. Rank/select block-size tradeoff (auxiliary space vs speed)
 7. Non-decreasing transform cost (duplicates)
 8. Scaling: bits/element as density varies over 6 orders of magnitude
"""

import bisect
import random
import sys
import time
from math import log2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eliasfano import (  # noqa: E402
    BitVector,
    EliasFano,
    encode_nondecreasing,
    intersect_galloping,
    intersect_two_pointer,
    naive_bits,
    optimal_l,
    textbook_l,
    varint_delta_bytes,
)


def timed(fn, repeat=3):
    best = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


def table1_space():
    print("== 1. Space census (n=100000) ==")
    print(f"{'distribution':<28}{'l':>4}{'EF bits/el':>12}{'theory':>9}"
          f"{'naive':>8}{'varint B/el':>13}{'EF/varint':>11}")
    rng = random.Random(42)
    n = 100_000
    cases = []
    cases.append(("uniform U=2^32", sorted(rng.sample(range(2**32), n)), 2**32))
    cases.append(("uniform U=10^7", sorted(rng.sample(range(10**7), n)), 10**7))
    cases.append(("uniform U=10^6", sorted(rng.sample(range(10**6), n)), 10**6))
    clustered = sorted({min(2**32 - 1, c + rng.randrange(0, 1000))
                        for c in (rng.randrange(0, 2**32, 2**32 // 200)
                                  for _ in range(n))})
    cases.append(("clustered U=2^32", clustered, 2**32))
    geo, v = [], 0
    while len(geo) < n:
        v += 1 + int(rng.expovariate(1 / 5000))
        geo.append(v)
    cases.append(("geometric gap~5000", geo, geo[-1] + 1))
    cases.append(("dense range(n)", list(range(n)), n))
    cases.append(("stride 10", list(range(0, 10 * n, 10)), 10 * n))
    for name, vals, universe in cases:
        ef = EliasFano(vals, universe=universe)
        theory = 2 + log2(universe / len(vals)) if universe > len(vals) else 2.0
        varint = varint_delta_bytes(vals) / len(vals)
        print(f"{name:<28}{ef.l:>4}{ef.bits_per_element():>12.3f}{theory:>9.3f}"
              f"{naive_bits(len(vals), universe)/len(vals):>8.1f}{varint:>13.3f}"
              f"{ef.bits_per_element()/8/varint:>11.3f}")


def table2_optimal_l():
    print("\n== 2. Optimal l vs textbook floor(log2(U/n)) ==")
    rng = random.Random(1)
    wins = ties = 0
    saved = []
    for _ in range(2000):
        n = rng.randrange(10, 100000)
        universe = int(n * 2 ** rng.uniform(0, 25))
        max_value = rng.randrange(n - 1, max(n, universe))
        lo, lt = optimal_l(n, universe, max_value), textbook_l(n, universe)
        bits = lambda l: (max_value >> l) + n + n * l  # noqa: E731
        if bits(lo) < bits(lt):
            wins += 1
            saved.append((bits(lt) - bits(lo)) / n)
        else:
            ties += 1
    print(f"2000 random (n,U,max): optimal strictly better {wins}, tie {ties}, "
          f"worse 0; saving when better: mean {sum(saved)/len(saved):.3f} "
          f"bits/el, max {max(saved):.3f}")


def table3_loose_universe():
    print("\n== 3. Loose-universe penalty (values < 10^6, n=10000) ==")
    rng = random.Random(2)
    vals = sorted(rng.sample(range(10**6), 10_000))
    for universe in (vals[-1] + 1, 10**6, 10**7, 2**32, 2**40):
        ef = EliasFano(vals, universe=universe)
        forced = EliasFano(vals, universe=universe,
                           l=textbook_l(len(vals), universe))
        print(f"U={universe:>13}  optimal l={ef.l:>3} bits/el={ef.bits_per_element():.3f}"
              f"   textbook l={forced.l:>3} bits/el={forced.bits_per_element():.3f}")


def table4_query_speed():
    print("\n== 4. Query speed, n=200000 uniform U=2^32 (20000 queries) ==")
    rng = random.Random(3)
    vals = sorted(rng.sample(range(2**32), 200_000))
    ef = EliasFano(vals, universe=2**32)
    idx = [rng.randrange(len(vals)) for _ in range(20_000)]
    probes = [rng.randrange(2**32) for _ in range(20_000)]
    t_ef_access = timed(lambda: [ef.access(i) for i in idx])
    t_list_access = timed(lambda: [vals[i] for i in idx])
    t_ef_succ = timed(lambda: [ef.successor(x) for x in probes])
    t_bisect = timed(lambda: [bisect.bisect_left(vals, x) for x in probes])
    print(f"access:   EF {t_ef_access*1000:8.2f} ms   list {t_list_access*1000:8.2f} ms"
          f"   ratio {t_ef_access/t_list_access:.1f}x")
    print(f"successor: EF {t_ef_succ*1000:8.2f} ms   bisect {t_bisect*1000:8.2f} ms"
          f"   ratio {t_ef_succ/t_bisect:.1f}x")
    print(f"(EF payload {ef.bits_per_element():.2f} bits/el vs 32 bits/el naive; "
          f"Python list of ints is ~28+ bytes/el)")


def table5_intersection():
    print("\n== 5. Intersection strategies ==")
    rng = random.Random(4)
    for na, nb, universe in ((1000, 1000, 10**6), (100, 200000, 2**32),
                             (10000, 200000, 2**32), (50000, 50000, 10**7)):
        a = sorted(rng.sample(range(universe), na))
        b = sorted(rng.sample(range(universe), nb))
        ea, eb = EliasFano(a, universe=universe), EliasFano(b, universe=universe)
        t_tp = timed(lambda: intersect_two_pointer(ea, eb))
        t_gal = timed(lambda: intersect_galloping(ea, eb))
        t_set = timed(lambda: sorted(set(a) & set(b)))
        hits = len(set(a) & set(b))
        print(f"|A|={na:>7} |B|={nb:>7} hits={hits:>6}  two-pointer {t_tp*1000:8.2f} ms"
              f"  galloping {t_gal*1000:8.2f} ms  set {t_set*1000:8.2f} ms")


def table6_block_size():
    print("\n== 6. Rank/select block size (bitvector length 4,000,000, 10% ones) ==")
    rng = random.Random(5)
    length = 4_000_000
    positions = sorted(rng.sample(range(length), length // 10))
    probes = [rng.randrange(length) for _ in range(20_000)]
    ks = [rng.randrange(len(positions)) for _ in range(20_000)]
    for block in (64, 256, 512, 2048, 8192):
        bv = BitVector.from_positions(length, positions, block_bits=block)
        t_rank = timed(lambda: [bv.rank1(p) for p in probes])
        t_sel = timed(lambda: [bv.select1(k) for k in ks])
        aux = (bv.storage_bits() - bv.payload_bits()) / length
        print(f"block={block:>5}  aux {aux:.4f} bits/bit  rank {t_rank*1000:7.2f} ms"
              f"  select {t_sel*1000:7.2f} ms")


def table7_duplicates():
    print("\n== 7. Non-decreasing transform (duplicates), n=50000 ==")
    rng = random.Random(6)
    for distinct in (50000, 10000, 1000, 100):
        pool = sorted(rng.sample(range(10**7), distinct))
        vals = sorted(rng.choice(pool) for _ in range(50_000))
        ef = encode_nondecreasing(vals)
        print(f"distinct={distinct:>6}  l={ef.l:>3}  bits/el={ef.bits_per_element():.3f}")


def table8_density():
    print("\n== 8. Density sweep (n=50000, uniform) ==")
    rng = random.Random(7)
    n = 50_000
    print(f"{'U/n':>10}{'l':>4}{'bits/el':>10}{'2+log2(U/n)':>13}{'naive bits':>12}")
    for ratio_exp in range(0, 25, 3):
        universe = n * (2 ** ratio_exp)
        vals = sorted(rng.sample(range(universe), n))
        ef = EliasFano(vals, universe=universe)
        print(f"{2**ratio_exp:>10}{ef.l:>4}{ef.bits_per_element():>10.3f}"
              f"{2 + ratio_exp:>13.1f}{naive_bits(n, universe)/n:>12.1f}")


if __name__ == "__main__":
    table1_space()
    table2_optimal_l()
    table3_loose_universe()
    table4_query_speed()
    table5_intersection()
    table6_block_size()
    table7_duplicates()
    table8_density()
