"""Exact logical error rates under independent biased Weyl noise with optimal (ML) recovery.

Noise model (per qudit, independently): an error occurs with probability p. With probability
eta/(1+eta) it is one of the q-1 nonzero powers of the dominant operator W_t (uniformly);
otherwise one of the remaining q^2-q nontrivial Weyl operators (uniformly).
eta = inf is pure dominant noise; eta = 1/q is depolarising noise.
"""
from __future__ import annotations

import itertools as it
from fractions import Fraction
from math import comb

import numpy as np

from .codes import PolyCode, directions

INF = float("inf")


def _ops(q):
    return [(x, z) for x in range(q) for z in range(q) if (x, z) != (0, 0)]


def _is_dominant(q, direction, op):
    a, b = direction
    return (op[0] * b - op[1] * a) % q == 0


def site_probabilities(q: int, direction, p: float, eta: float) -> np.ndarray:
    """Probabilities of the q^2-1 nontrivial single-qudit errors (order of _ops)."""
    if eta == INF:
        dom, oth = p / (q - 1), 0.0
    else:
        dom, oth = p * eta / ((1 + eta) * (q - 1)), p / ((1 + eta) * (q * q - q))
    return np.array([dom if _is_dominant(q, direction, op) else oth for op in _ops(q)])


# ------------------------------------------------------------------ full channel
def logical_error(code: PolyCode, frame, p: float, eta: float = INF, max_labels: int = 30_000_000) -> float:
    """Exact optimal-recovery logical error probability, all error weights included.

    Works by convolution in syndrome-logical label space (size q^(2n-2m)) and sums the
    probabilities of the losing logical classes directly (no 1 - fidelity cancellation).
    Feasible for e.g. [[5,1,3]]_5 (5^6 labels) and [[7,1,4]]_7 (7^8 labels).
    """
    q, n = code.q, code.n
    L = code.label_matrix.shape[0]
    if q ** L > max_labels:
        raise ValueError(f"label space q^{L} too large")
    D = directions(q)
    arr = np.zeros((q,) * L)
    arr[(0,) * L] = 1.0
    axes = tuple(range(L))
    for t in range(n):
        probs = site_probabilities(q, D[frame[t]], p, eta)
        old = arr
        arr = old * (1 - p)
        for pr, (x, z) in zip(probs, _ops(q)):
            if pr == 0:
                continue
            shift = tuple(int(v) for v in code.single(t, x, z) @ code.label_matrix.T % q)
            arr = arr + pr * np.roll(old, shift, axis=axes)
    arr = arr.reshape(q ** code.n_syndrome, -1)
    arr = np.sort(arr, axis=1)
    return float(arr[:, :-1].sum())


# ------------------------------------------------------------------ leading coefficient
class LeadingCoefficient:
    """Exact A(F, eta) = lim_{p->0} P_L / p^2 for codes of distance >= 3 (m >= 2).

    Only errors of weight <= 2 matter. Syndromes occupied by a single-qudit error are always
    decoded as that error, so every weight-2 error there fails; on the remaining (free)
    syndromes the decoder keeps the most probable logical class. Labels are computed once and
    reused for every frame, so all (q+1)^n frames can be scanned for small codes.
    eta = inf gives the sequential limit eta -> inf after p -> 0.
    """

    def __init__(self, code: PolyCode):
        if code.m < 2:
            raise ValueError("distance-2 codes have P_L = Theta(p); need m >= 2")
        self.code = code
        q, n = code.q, code.n
        self.ops = _ops(q)
        T = code.label_matrix
        L1 = np.array([[code.single(i, *op) @ T.T % q for op in self.ops] for i in range(n)])
        R = q ** np.arange(T.shape[0] - 1, -1, -1)
        ns = code.n_syndrome
        Rs = q ** np.arange(ns - 1, -1, -1)
        syn1 = (L1.reshape(-1, T.shape[0])[:, :ns] @ Rs)
        self.syn1 = syn1.reshape(n, -1)
        assert len(np.unique(syn1)) == len(syn1), "single errors must have distinct syndromes"
        nops = len(self.ops)
        P = np.array([(i, j, a, b) for i, j in it.combinations(range(n), 2)
                      for a in range(nops) for b in range(nops)])
        lab2 = (L1[P[:, 0], P[:, 2]] + L1[P[:, 1], P[:, 3]]) % q
        syn2 = lab2[:, :ns] @ Rs
        cls2 = lab2 @ R
        self.P = P
        self.syn2 = syn2
        self.occupied = np.isin(syn2, syn1)
        free = ~self.occupied & (syn2 != 0)
        assert not (syn2 == 0).any()
        self.fi = np.flatnonzero(free)
        uk, self.ci = np.unique(cls2[self.fi], return_inverse=True)
        self.K = len(uk)
        csyn = uk // (q ** (T.shape[0] - ns))
        _, si = np.unique(csyn, return_inverse=True)
        self.order = np.argsort(si, kind="stable")
        sorted_si = si[self.order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(sorted_si)) + 1]
        self.dom_table = np.array([[_is_dominant(q, v, op) for op in self.ops] for v in directions(q)])

    def types(self, frame) -> np.ndarray:
        """Per weight-2 error: 2 = both dominant, 1 = one dominant, 0 = none."""
        dm = self.dom_table[list(frame)]
        return dm[self.P[:, 0], self.P[:, 2]].astype(np.int64) + dm[self.P[:, 1], self.P[:, 3]]

    def _weights(self, eta):
        q = self.code.q
        if eta == INF:
            return (0, 0, 1), (q - 1) ** 2  # sequential limit: only dominant pairs survive
        eta = Fraction(str(eta)) if isinstance(eta, float) else Fraction(eta)
        a, b = eta.numerator, eta.denominator
        wD, wN = a * q, b  # per-op weights scaled by (a+b) q (q-1)
        return (wN * wN, wD * wN, wD * wD), ((a + b) * q * (q - 1)) ** 2

    def __call__(self, frame, eta=INF) -> Fraction:
        (wNN, wDN, wDD), den = self._weights(eta)
        c = np.bincount(self.ci * 3 + self.types(frame)[self.fi], minlength=3 * self.K).reshape(self.K, 3)
        if max(wNN, wDN, wDD) < 10 ** 14:
            Q = c @ np.array([wNN, wDN, wDD], dtype=np.int64)
        else:
            Q = c.astype(object) @ np.array([wNN, wDN, wDD], dtype=object)
        best = np.maximum.reduceat(Q[self.order], self.starts) if len(Q) else np.array([0])
        return Fraction(comb(self.code.n, 2)) - Fraction(int(sum(int(x) for x in best)), den)

    def collisions(self, frame, nondominant_only: bool = True) -> int:
        """Number of dominant weight-2 errors whose syndrome is occupied by a single error
        (by default: a single *non-dominant* error, as in the paper)."""
        mask = (self.types(frame) == 2) & self.occupied
        if not nondominant_only:
            return int(mask.sum())
        dm = self.dom_table[list(frame)]
        nd_syn = self.syn1[~dm]
        return int(np.isin(self.syn2[mask], nd_syn).sum())
