"""lambda-subfield distance (Grassl, Horlemann and Weger) of Clifford-adapted codes.

In the lab frame a diagonal (dephasing) error on one qudit has weight 1 and every other
nontrivial error has weight lambda. In the code frame of a frame F, the diagonal errors at
site t are the nonzero powers of the dominant operator W_t. The lambda-subfield distance is
the minimum weight of a nontrivial logical operator (an element of N(S) \\ S).
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from .codes import PolyCode, directions
from .distance import kernel_min_weight
from .field import nullspace_mod, span_vectors


def nontrivial_logicals(code: PolyCode, limit: int = 20_000_000) -> np.ndarray:
    """All elements of N(S) \\ S as rows (a | b). Size q^(2n-2m); small codes only."""
    q = code.q
    NS = nullspace_mod(code.symplectic(code.stabilizers), q)
    V = span_vectors(NS, q, limit=limit)
    lab = V @ code.label_matrix.T % q
    return V[lab[:, code.n_syndrome:].any(1)]


def diagonal_counts(code: PolyCode, logicals: np.ndarray, frame):
    """Per logical: number of sites with a diagonal entry, number with a non-diagonal entry."""
    q, n = code.q, code.n
    a, b = directions(q)[list(frame)].T
    x, z = logicals[:, :n], logicals[:, n:]
    nz = (x != 0) | (z != 0)
    diag = nz & ((x * b - z * a) % q == 0)
    return diag.sum(1), (nz & ~diag).sum(1)


def subfield_distance(code: PolyCode, frame, lam, logicals: np.ndarray | None = None) -> Fraction:
    """Exact lambda-subfield distance by enumerating every nontrivial logical operator."""
    lam = Fraction(lam)
    L = nontrivial_logicals(code) if logicals is None else logicals
    nd, nn = diagonal_counts(code, L, frame)
    return min(Fraction(int(i)) + lam * int(j) for i, j in set(zip(nd.tolist(), nn.tolist())))


def subfield_distance_from_profile(code: PolyCode, frame, lam) -> Fraction:
    """Observed formula (lambda >= 1): min over j of delta(M_{m-j}) + lambda * j, with
    delta(M_0) = 1. A logical with j non-diagonal sites acts like j erasures (Lemma 1).
    Checked against `subfield_distance` with no mismatch on all 7,776 frames of
    [[5,1,3]]_5 and on sample frames of [[7,1,4]]_7; not yet proved in general."""
    lam = Fraction(lam)
    if lam < 1:
        raise ValueError("formula stated for lambda >= 1")
    m = code.m
    best = None
    for j in range(m + 1):
        delta = kernel_min_weight(code.q, frame, m - j) if m - j > 0 else 1
        v = Fraction(delta) + lam * j
        best = v if best is None else min(best, v)
    return best


def css_subfield_upper_bound(n: int, k: int, lam) -> Fraction:
    """Largest lambda-subfield distance any pure asymmetric CSS [[n,k]] code can have:
    pure Z and pure X logicals give d_lambda <= min(d_Z, lambda d_X), and pure CSS codes obey
    the asymmetric Singleton bound d_X + d_Z <= n - k + 2."""
    lam = Fraction(lam)
    return max(min(Fraction(dz), lam * (n - k + 2 - dz)) for dz in range(1, n - k + 2))
