"""Exhaustive searches used in Section 6 of the paper."""
from __future__ import annotations

import itertools as it
import time
from collections import Counter

import numpy as np

from .distance import mds_profile


def mds_profile_counts(q: int, m: int, chunk: int = 200_000) -> Counter:
    """Count all (q+1)^q frames by which levels 1..m are MDS. q=7 takes a few minutes."""
    n = q
    total = (q + 1) ** n
    counts: Counter = Counter()
    for start in range(0, total, chunk):
        idx = np.arange(start, min(start + chunk, total))
        frames = np.stack([(idx // (q + 1) ** (n - 1 - i)) % (q + 1) for i in range(n)], 1)
        prof = mds_profile(q, m, frames)
        for row in (tuple(int(x) for x in r) for r in prof):
            counts[row] += 1
    return counts


def find_levels12_permutation(q: int):
    """Search for a frame that is MDS at levels 1 and 2 (Theorem 3).

    Equivalent problem: a permutation pi of F_q (WLOG pi(0)=0, pi(1)=1) agreeing with no
    Moebius map t -> (at+b)/(ct+d) at four points. Backtracking with incremental
    forbidden-value counts and most-constrained-site ordering.
    Returns (permutation or None, number of search nodes).
    """
    inv = np.array([0] + [pow(x, -1, q) for x in range(1, q)], dtype=np.int64)
    T = np.arange(q, dtype=np.int64)
    cnt = np.zeros((q, q), dtype=np.int64)
    pi = {0: 0, 1: 1}
    used = np.zeros(q, bool)
    used[[0, 1]] = True
    nodes = [0]

    def forbidden(p1, p2, p3):
        (x1, y1), (x2, y2), (x3, y3) = p1, p2, p3
        num = (T - x1) * (x2 - x3) % q
        den = (T - x3) * (x2 - x1) % q
        ok = den != 0
        c = num * inv[den] % q
        coef = ((y2 - y3) - c * (y2 - y1)) % q
        rhs = (y1 * (y2 - y3) - c * y3 * (y2 - y1)) % q
        ok &= coef != 0
        return T[ok], (rhs * inv[coef] % q)[ok]

    def place(t, y, sign):
        pts = list(pi.items())
        for i, j in it.combinations(range(len(pts)), 2):
            tt, yy = forbidden(pts[i], pts[j], (t, y))
            np.add.at(cnt, (tt, yy), sign)

    def rec():
        nodes[0] += 1
        free = [t for t in range(q) if t not in pi]
        if not free:
            return True
        best = None
        for t in free:
            allowed = np.flatnonzero((cnt[t] == 0) & ~used)
            if not len(allowed):
                return False
            if best is None or len(allowed) < len(best[1]):
                best = (t, allowed)
        t, allowed = best
        for y in map(int, allowed):
            place(t, y, +1)
            pi[t] = y
            used[y] = True
            if rec():
                return True
            del pi[t]
            used[y] = False
            place(t, y, -1)
        return False

    found = rec()
    return ([pi[t] for t in range(q)] if found else None), nodes[0]
