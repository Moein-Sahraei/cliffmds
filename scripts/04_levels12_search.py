"""Theorem 3 (small primes): no frame is MDS at levels 1 and 2.
Usage: python 04_levels12_search.py [primes...]   (default 5 7 11 13 17 19; 23 takes ~1-2 min)"""
import sys
import time

from cliffmds import find_levels12_permutation

primes = [int(x) for x in sys.argv[1:]] or [5, 7, 11, 13, 17, 19]
for q in primes:
    t0 = time.time()
    perm, nodes = find_levels12_permutation(q)
    verdict = f"FOUND {perm}" if perm else "no frame exists"
    print(f"q={q}: {verdict}  ({nodes} search nodes, {time.time() - t0:.1f} s)", flush=True)
