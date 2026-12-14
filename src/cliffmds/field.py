"""Linear algebra over the prime field F_p (p prime)."""
from __future__ import annotations

import numpy as np


def inv_table(p: int) -> np.ndarray:
    """Multiplicative inverses mod p as a lookup table (inv[0] = 0)."""
    return np.array([0] + [pow(x, -1, p) for x in range(1, p)], dtype=np.int64)


def rank_mod(M, p: int) -> int:
    """Rank of a single matrix over F_p."""
    A = np.array(M, dtype=np.int64) % p
    r = 0
    rows, cols = A.shape
    for c in range(cols):
        piv = np.flatnonzero(A[r:, c])
        if not len(piv):
            continue
        i = r + int(piv[0])
        A[[r, i]] = A[[i, r]]
        A[r] = A[r] * pow(int(A[r, c]), -1, p) % p
        for j in range(rows):
            if j != r and A[j, c]:
                A[j] = (A[j] - A[j, c] * A[r]) % p
        r += 1
        if r == rows:
            break
    return r


def batch_rank(M: np.ndarray, p: int) -> np.ndarray:
    """Ranks over F_p of a batch of matrices M with shape (N, r, c)."""
    M = np.array(M, dtype=np.int64) % p
    N, r, c = M.shape
    inv = inv_table(p)
    rank = np.zeros(N, np.int64)
    for col in range(c):
        avail = np.arange(r)[None, :] >= rank[:, None]
        nz = (M[:, :, col] != 0) & avail
        idx = np.flatnonzero(nz.any(1))
        if not len(idx):
            continue
        piv = np.argmax(nz[idx], 1)
        rk = rank[idx]
        a = M[idx, rk].copy()
        b = M[idx, piv].copy()
        M[idx, rk] = b
        M[idx, piv] = a
        M[idx, rk] = M[idx, rk] * inv[M[idx, rk, col]][:, None] % p
        f = M[idx, :, col].copy()
        f[np.arange(len(idx)), rk] = 0
        M[idx] = (M[idx] - f[:, :, None] * M[idx, rk][:, None, :]) % p
        rank[idx] += 1
    return rank


def nullspace_mod(A, p: int) -> np.ndarray:
    """Basis (as rows) of the right null space {x : A x = 0} over F_p."""
    A = np.array(A, dtype=np.int64) % p
    rows, cols = A.shape
    pivots = []
    r = 0
    for c in range(cols):
        if r == rows:
            break
        piv = np.flatnonzero(A[r:, c])
        if not len(piv):
            continue
        i = r + int(piv[0])
        A[[r, i]] = A[[i, r]]
        A[r] = A[r] * pow(int(A[r, c]), -1, p) % p
        for j in range(rows):
            if j != r and A[j, c]:
                A[j] = (A[j] - A[j, c] * A[r]) % p
        pivots.append(c)
        r += 1
    free = [c for c in range(cols) if c not in pivots]
    basis = []
    for f in free:
        v = np.zeros(cols, np.int64)
        v[f] = 1
        for i, pc in enumerate(pivots):
            v[pc] = (-A[i, f]) % p
        basis.append(v)
    return np.array(basis, dtype=np.int64).reshape(len(basis), cols)


def span_vectors(B: np.ndarray, p: int, limit: int = 20_000_000) -> np.ndarray:
    """All q^dim vectors of the row span of B (use only for small spans)."""
    dim = B.shape[0]
    if p ** dim > limit:
        raise ValueError(f"span has {p}^{dim} vectors; above limit {limit}")
    if dim == 0:
        return np.zeros((1, B.shape[1]), np.int64)
    coeff = np.indices((p,) * dim).reshape(dim, -1).T
    return coeff @ B % p
