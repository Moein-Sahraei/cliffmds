"""Section 4: finite-bias performance of [[5,1,3]]_5 (Table 1, frame counts, full channel)."""
import itertools as it
from fractions import Fraction

import numpy as np

from cliffmds import (INF, LeadingCoefficient, PolyCode, direction_name, is_mds_level, logical_error,
                      polynomial_frame, unadapted_frame)

q, m = 5, 2
code = PolyCode(q, m)
LC = LeadingCoefficient(code)
orig, poly = unadapted_frame(q), polynomial_frame(q, m)
frames = list(it.product(range(q + 1), repeat=q))
mds = is_mds_level(q, frames, m)
name = lambda f: "(" + ", ".join(direction_name(q, i) for i in f) + ")"

print("Table 1: leading coefficient A(F, eta) = lim P_L / p^2")
print(f"{'eta':>8} | {'original':>9} | {'polynomial':>10} | {'best MDS':>9} | {'best':>9} | one best frame (ties exist)")
for eta in [Fraction(1, 5), 1, 10, 100, 10_000, INF]:
    vals = [LC(f, eta) for f in frames]
    best = min(range(len(frames)), key=lambda i: vals[i])
    best_mds = min((v for v, ok in zip(vals, mds) if ok))
    fmt = (lambda x: str(x)) if eta == INF else (lambda x: f"{float(x):.5f}")
    print(f"{str(eta):>8} | {fmt(LC(orig, eta)):>9} | {fmt(LC(poly, eta)):>10} | {fmt(best_mds):>9} |"
          f" {fmt(vals[best]):>9} | {name(frames[best])}")

ainf = np.array([LC(f, INF) for f in frames], dtype=object)
mn = min(ainf)
print(f"\nMDS frames: {mds.sum()} of {len(frames)};  frames reaching A_inf = {mn}: {(ainf == mn).sum()}"
      f" ({(mds & (ainf == mn)).sum()} MDS)")
improved, dist4 = (1, 1, 2, 3, 0), (0, 1, 2, 3, 4)
for lab, f in [("original", orig), ("polynomial", poly), ("best MDS", improved), ("distance-4", dist4)]:
    print(f"{lab:>11} {name(f):<26} collisions with non-dominant singles: {LC.collisions(f)}")

print("\nFull channel (all error weights), optimal recovery:")
for p, eta in [(1e-6, 100), (1e-2, 100), (1e-2, 1e4), (1e-3, INF)]:
    row = "  ".join(f"{lab} {logical_error(code, f, p, eta):.4e}"
                    for lab, f in [("poly", poly), ("bestMDS", improved), ("dist4", dist4)])
    print(f"  p={p:g}, eta={eta:g}: {row}")
print(f"\nInfinite bias, polynomial frame: P_L/p^3 at p=1e-3 = {logical_error(code, poly, 1e-3) / 1e-9:.5f}"
      f" (limit 55/16 = {55 / 16})")
