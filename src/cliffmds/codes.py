"""Polynomial (Grassl-Beth-Roetteler) qudit quantum MDS codes and local Clifford frames.

Conventions
-----------
* q is an odd prime; sites are indexed by t in F_q (n = q sites).
* A Weyl operator X^a Z^b on n qudits is the vector (a | b) in F_q^{2n}.
* Symplectic product: <(a|b), (a'|b')> = a.b' - b.a' (mod q).
* A *direction* is a point (a : b) of P^1(F_q). Direction index 0 is Z = (0 : 1);
  index 1 + c is X Z^c = (1 : c).  A *frame* is a tuple of n direction indices.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from functools import cached_property

import numpy as np

from .field import nullspace_mod, rank_mod


def directions(q: int) -> np.ndarray:
    """The q+1 directions of P^1(F_q) as rows (a, b): Z first, then X Z^c."""
    return np.array([(0, 1)] + [(1, c) for c in range(q)], dtype=np.int64)


def direction_name(q: int, idx: int) -> str:
    a, b = directions(q)[idx]
    if a == 0:
        return "Z"
    return "X" if b == 0 else ("XZ" if b == 1 else f"XZ^{b}")


def polynomial_frame(q: int, m: int) -> tuple:
    """The frame W_t = X Z^{t^m} of Theorem 1."""
    return tuple(1 + pow(t, m, q) for t in range(q))


def unadapted_frame(q: int) -> tuple:
    """Every site dephases as Z (no Clifford adaptation)."""
    return (0,) * q


def vandermonde(q: int, s: int) -> np.ndarray:
    """s x q matrix with rows (t^j)_{t in F_q}, j < s, using 0^0 = 1."""
    return np.array([[pow(t, j, q) for t in range(q)] for j in range(s)], dtype=np.int64).reshape(s, q)


@dataclass
class PolyCode:
    """CSS code with H_X = H_Z = H_m: parameters [[q, q-2m, m+1]]_q."""

    q: int
    m: int
    _cache: dict = dc_field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.q < 3 or any(self.q % d == 0 for d in range(2, int(self.q ** 0.5) + 1)):
            raise ValueError("q must be an odd prime")
        if not 1 <= self.m <= (self.q - 1) // 2:
            raise ValueError("need 1 <= m <= (q-1)/2")
        assert not (self.H @ self.H.T % self.q).any(), "checks do not commute"

    # ---- basic data -------------------------------------------------
    @property
    def n(self) -> int:
        return self.q

    @property
    def k(self) -> int:
        return self.q - 2 * self.m

    @property
    def d(self) -> int:
        return self.m + 1

    @cached_property
    def H(self) -> np.ndarray:
        return vandermonde(self.q, self.m)

    @cached_property
    def stabilizers(self) -> np.ndarray:
        """2m x 2n stabilizer generators (a | b): X-type rows then Z-type rows."""
        Z = np.zeros_like(self.H)
        return np.vstack([np.c_[self.H, Z], np.c_[Z, self.H]]) % self.q

    def symplectic(self, V: np.ndarray) -> np.ndarray:
        """Matrix J such that  E @ J.T  gives symplectic products of E with the rows of V."""
        n = self.n
        V = np.atleast_2d(V)
        return np.c_[V[:, n:], -V[:, :n]] % self.q

    @cached_property
    def logical_basis(self) -> np.ndarray:
        """2k vectors completing the stabilizers to a basis of the normalizer N(S)."""
        q, n = self.q, self.n
        NS = nullspace_mod(self.symplectic(self.stabilizers), q)  # N(S): commute with all of S
        chosen = []
        cur = self.stabilizers.copy()
        r = rank_mod(cur, q)
        for v in NS:
            trial = np.vstack([cur, v])
            rt = rank_mod(trial, q)
            if rt > r:
                cur, r = trial, rt
                chosen.append(v)
        L = np.array(chosen, dtype=np.int64).reshape(len(chosen), 2 * n)
        assert len(L) == 2 * self.k
        return L

    @cached_property
    def label_matrix(self) -> np.ndarray:
        """T with label(E) = E @ T.T mod q: first 2m entries = syndrome, last 2k = logical class."""
        return np.vstack([self.symplectic(self.stabilizers), self.symplectic(self.logical_basis)])

    @property
    def n_syndrome(self) -> int:
        return 2 * self.m

    def label(self, E: np.ndarray) -> np.ndarray:
        return np.asarray(E) @ self.label_matrix.T % self.q

    def single(self, site: int, x: int, z: int) -> np.ndarray:
        E = np.zeros(2 * self.n, np.int64)
        E[site] = x % self.q
        E[self.n + site] = z % self.q
        return E

    # ---- frames -----------------------------------------------------
    def dominant_error(self, frame, c) -> np.ndarray:
        """E(c) = prod_t W_t^{c_t} as a vector (a | b)."""
        D = directions(self.q)[list(frame)]
        c = np.asarray(c, dtype=np.int64)
        return np.r_[c * D[:, 0], c * D[:, 1]] % self.q

    def level_matrix(self, frame, s: int) -> np.ndarray:
        """M_s(F): rows a_t t^j and b_t t^j for j < s (2s x q)."""
        return level_matrix(self.q, frame, s)


def level_matrix(q: int, frame, s: int) -> np.ndarray:
    D = directions(q)[list(frame)]
    P = vandermonde(q, s)
    return np.vstack([P * D[:, 0], P * D[:, 1]]) % q


def level_matrices_batch(q: int, frames: np.ndarray, s: int) -> np.ndarray:
    """Batch version: frames (N, n) -> (N, 2s, n)."""
    D = directions(q)
    a = D[frames][..., 0]
    b = D[frames][..., 1]
    P = vandermonde(q, s)
    return np.concatenate([a[:, None, :] * P[None], b[:, None, :] * P[None]], 1) % q
