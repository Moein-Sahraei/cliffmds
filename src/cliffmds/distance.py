"""Restricted distance, MDS levels, the Reed-Solomon structure theorem and erasures."""
from __future__ import annotations

import itertools as it

import numpy as np

from .codes import PolyCode, directions, level_matrices_batch, level_matrix, polynomial_frame, vandermonde
from .field import batch_rank, nullspace_mod, rank_mod, span_vectors


# ---------------------------------------------------------------- MDS levels
def is_mds_level(q: int, frames, s: int, chunk: int = 200_000) -> np.ndarray:
    """For each frame, is every set of 2s columns of M_s(frame) independent?"""
    frames = np.atleast_2d(np.asarray(frames, dtype=np.int64))
    n = frames.shape[1]
    out = np.ones(len(frames), bool)
    if s == 0:
        return out
    for start in range(0, len(frames), chunk):
        F = frames[start:start + chunk]
        M = level_matrices_batch(q, F, s)
        ok = np.ones(len(F), bool)
        for J in it.combinations(range(n), 2 * s):
            ok &= batch_rank(M[:, :, list(J)], q) == 2 * s
        out[start:start + chunk] = ok
    return out


def mds_profile(q: int, m: int, frames) -> np.ndarray:
    """(N, m) boolean array: column s-1 says whether level s is MDS."""
    frames = np.atleast_2d(np.asarray(frames, dtype=np.int64))
    return np.stack([is_mds_level(q, frames, s) for s in range(1, m + 1)], 1)


def kernel_min_weight(q: int, frame, s: int) -> int:
    """delta(M_s): minimum weight of a nonzero vector in ker M_s(frame)."""
    K = nullspace_mod(level_matrix(q, frame, s), q)
    if len(K) == 0:
        return np.inf
    V = span_vectors(K, q)
    w = np.count_nonzero(V, 1)
    return int(w[w > 0].min())


# ---------------------------------------------------------------- restricted distance
def restricted_distance(code: PolyCode, frame) -> int:
    """Minimum weight of an undetected dominant error that is not a stabilizer (inf if none)."""
    q = code.q
    K = nullspace_mod(code.level_matrix(frame, code.m), q)  # undetected dominant errors
    if len(K) == 0:
        return np.inf
    C = span_vectors(K, q)[1:] if len(K) else np.zeros((0, q), np.int64)
    D = directions(q)[list(frame)]
    E = np.c_[C * D[:, 0], C * D[:, 1]] % q
    lab = E @ code.label_matrix.T % q
    assert not lab[:, :code.n_syndrome].any()
    nontrivial = lab[:, code.n_syndrome:].any(1)
    if not nontrivial.any():
        return np.inf
    return int(np.count_nonzero(C[nontrivial], 1).min())


def check_rs_structure(code: PolyCode) -> dict:
    """Verify Theorem 1 for one code in the polynomial frame.

    Returns a dict with: kernel_is_RS (undetected dominant errors = RS_k),
    no_stabilizer (no nonzero E(c) is a stabilizer), every_2m_independent,
    and min_weight (exhaustive, None when q^k is too large).
    """
    q, m, k = code.q, code.m, code.k
    frame = polynomial_frame(q, m)
    M = code.level_matrix(frame, m)
    RSk = vandermonde(q, k)
    kernel_is_RS = (not (M @ RSk.T % q).any()) and (q - rank_mod(M, q) == k)
    # E(c) stabilizer <=> c in RS_m and t^m c in RS_m  <=> overlap of the two spaces
    t = np.arange(q)
    H = vandermonde(q, m)
    overlap = 2 * m - rank_mod(np.vstack([H, H * np.array([pow(int(x), m, q) for x in t])]), q)
    every = bool(is_mds_level(q, [frame], m)[0])
    mw = None
    if q ** k <= 20_000_000:
        V = span_vectors(RSk, q)
        w = np.count_nonzero(V, 1)
        mw = int(w[w > 0].min())
    return dict(kernel_is_RS=bool(kernel_is_RS), no_stabilizer=(overlap == 0),
                every_2m_independent=every, min_weight=mw, predicted=2 * m + 1)


# ---------------------------------------------------------------- erasures
def erasure_distance(code: PolyCode, frame, e: int) -> int:
    """Lemma 1: worst case, over all sets of e <= m erased sites, of the dominant-error
    distance on the surviving sites; equals delta(M_{m-e}). For one specific erased set use
    erasure_distance_bruteforce."""
    if not 0 <= e <= code.m:
        raise ValueError("need 0 <= e <= m")
    if e == code.m:
        return 1  # level 0 imposes no condition: erasures alone are still correctable (t = 0)
    return kernel_min_weight(code.q, frame, code.m - e)


def erasure_distance_bruteforce(code: PolyCode, frame, erased) -> int:
    """Direct check of Lemma 1 for one erased set: minimum weight on the surviving sites of
    an operator that is arbitrary on `erased`, dominant elsewhere, undetected and not a stabilizer.
    Cost q^(2|erased|) * q^(n-|erased|); intended for small cases (q <= 7, |erased| <= 2)."""
    q, n = code.q, code.n
    erased = list(erased)
    B = [i for i in range(n) if i not in erased]
    D = directions(q)
    T = code.label_matrix
    dom = np.array([code.single(i, *D[frame[i]]) @ T.T % q for i in B])
    arb = [code.single(a, x, z) @ T.T % q for a in erased for x in range(q) for z in range(q)]
    arb = np.array(arb).reshape(len(erased), q * q, -1)
    C = np.indices((q,) * len(B)).reshape(len(B), -1).T
    W = np.count_nonzero(C, 1)
    lb = C @ dom % q
    ns = code.n_syndrome
    best = np.inf
    for combo in it.product(range(q * q), repeat=len(erased)):
        extra = sum(arb[j, c] for j, c in enumerate(combo)) % q if erased else 0
        tot = (lb + extra) % q
        ok = (~tot[:, :ns].any(1)) & tot[:, ns:].any(1)
        if ok.any():
            best = min(best, int(W[ok].min()))
    return best
