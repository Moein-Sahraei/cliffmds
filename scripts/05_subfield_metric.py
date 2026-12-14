"""Lambda-subfield distance (Grassl-Horlemann-Weger) of Clifford-adapted codes vs pure CSS codes.
Usage: python 05_subfield_metric.py [--q7]   (--q7 adds [[7,1,4]]_7, about 1 minute)"""
import itertools as it
import sys
from fractions import Fraction as Fr

from cliffmds import (PolyCode, css_subfield_upper_bound, nontrivial_logicals, polynomial_frame,
                      subfield_distance, subfield_distance_from_profile)
from cliffmds.subfield import diagonal_counts

lams = [Fr(1), Fr(3, 2), Fr(2), Fr(5, 2), Fr(3), Fr(4), Fr(5)]
runs = [(5, 2)] + ([(7, 3)] if "--q7" in sys.argv else [])
for q, m in runs:
    code = PolyCode(q, m)
    n, k = q, q - 2 * m
    L = nontrivial_logicals(code)
    frames = {"unadapted (CSS)": (0,) * q, "polynomial": polynomial_frame(q, m)}
    if q == 5:
        frames.update({"best MDS (X,X,XZ,XZ^2,Z)": (1, 1, 2, 3, 0),
                       "distance-4 (Z,X,XZ,XZ^2,XZ^3)": (0, 1, 2, 3, 4)})
    print(f"\n[[{q},{k},{m+1}]]_{q}: {len(L)} nontrivial logical operators")
    print(f"{'lambda':>32}: " + "  ".join(f"{str(l):>4}" for l in lams))
    print(f"{'best pure CSS (upper bound)':>32}: " + "  ".join(f"{str(css_subfield_upper_bound(n, k, l)):>4}" for l in lams))
    for name, f in frames.items():
        vals = [subfield_distance(code, f, l, L) for l in lams]
        assert vals == [subfield_distance_from_profile(code, f, l) for l in lams]
        print(f"{name:>32}: " + "  ".join(f"{str(v):>4}" for v in vals))
    if q == 5:
        best = {l: Fr(0) for l in lams}
        mism = 0
        for f in it.product(range(q + 1), repeat=q):
            nd, nn = diagonal_counts(code, L, f)
            pairs = set(zip(nd.tolist(), nn.tolist()))
            for l in lams:
                v = min(Fr(a) + l * b for a, b in pairs)
                best[l] = max(best[l], v)
                mism += v != subfield_distance_from_profile(code, f, l)
        print(f"{'best over all 7,776 frames':>32}: " + "  ".join(f"{str(best[l]):>4}" for l in lams))
        print(f"\nProfile formula vs brute force over all frames and lambdas: {mism} mismatches")
        print("Frames beat every pure CSS code at lambda = "
              + ", ".join(str(l) for l in lams if best[l] > css_subfield_upper_bound(n, k, l)))
