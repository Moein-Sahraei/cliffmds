"""Sections 5-6: erasure-reduction lemma and the MDS-level profiles.
Usage: python 03_erasure.py [--q7]   (--q7 adds the 2,097,152-frame scans; several minutes)"""
import itertools as it
import sys

from cliffmds import (PolyCode, erasure_distance, erasure_distance_bruteforce, mds_profile_counts,
                      polynomial_frame)

code = PolyCode(5, 2)
print("Lemma 1 vs brute force, [[5,1,3]]_5, one erasure (worst case over the erased site):")
for f in [polynomial_frame(5, 2), (1, 1, 2, 3, 0), (0, 1, 2, 3, 4), (0,) * 5]:
    brute = min(erasure_distance_bruteforce(code, f, [a]) for a in range(5))
    print(f"  frame {f}: lemma {erasure_distance(code, f, 1)}, brute force {brute}")

runs = [(5, 2)] + ([(7, 2), (7, 3)] if "--q7" in sys.argv else [])
for q, m in runs:
    c = mds_profile_counts(q, m)
    print(f"\n[[{q},{q-2*m},{m+1}]]_{q}: frames by MDS levels (1..{m})")
    for k, v in sorted(c.items(), reverse=True):
        print(f"   {k}: {v}")
    adj = sum(v for k, v in c.items() if any(k[i] and k[i + 1] for i in range(len(k) - 1)))
    print(f"   frames MDS at two consecutive levels: {adj}")

print("\nPolynomial frames, MDS levels 1..m:")
from cliffmds import is_mds_level
for q in (5, 7, 11, 13):
    for m in range(1, (q - 1) // 2 + 1):
        f = [polynomial_frame(q, m)]
        print(f"   [[{q},{q-2*m},{m+1}]]_{q}: {[int(is_mds_level(q, f, s)[0]) for s in range(1, m + 1)]}")
