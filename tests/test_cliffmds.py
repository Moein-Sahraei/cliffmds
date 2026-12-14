from fractions import Fraction

import numpy as np
import pytest

from cliffmds import (INF, LeadingCoefficient, PolyCode, check_rs_structure, erasure_distance,
                      erasure_distance_bruteforce, find_levels12_permutation, is_mds_level,
                      logical_error, polynomial_frame, restricted_distance, unadapted_frame)

POLY5 = polynomial_frame(5, 2)
IMPROVED = (1, 1, 2, 3, 0)   # (X, X, XZ, XZ^2, Z)
DIST4 = (0, 1, 2, 3, 4)      # (Z, X, XZ, XZ^2, XZ^3)


@pytest.fixture(scope="module")
def code5():
    return PolyCode(5, 2)


@pytest.fixture(scope="module")
def lc5(code5):
    return LeadingCoefficient(code5)


@pytest.mark.parametrize("q,m", [(5, 1), (5, 2), (7, 1), (7, 2), (7, 3), (11, 4), (11, 5)])
def test_theorem1(q, m):
    r = check_rs_structure(PolyCode(q, m))
    assert r["kernel_is_RS"] and r["no_stabilizer"] and r["every_2m_independent"]
    assert r["min_weight"] in (None, 2 * m + 1)


def test_restricted_distances(code5):
    assert restricted_distance(code5, unadapted_frame(5)) == 3
    assert restricted_distance(code5, POLY5) == 5
    assert restricted_distance(code5, IMPROVED) == 5
    assert restricted_distance(code5, DIST4) == 4


def test_leading_coefficients(lc5):
    assert lc5(unadapted_frame(5)) == Fraction(19, 2)
    assert lc5(POLY5) == Fraction(3, 2)
    assert lc5(IMPROVED) == Fraction(3, 4)
    assert lc5(POLY5, Fraction(1, 5)) == lc5(unadapted_frame(5), Fraction(1, 5))  # depolarising
    assert abs(float(lc5(POLY5, 100)) - 1.6239) < 1e-4
    assert lc5.collisions(POLY5) == 24 and lc5.collisions(IMPROVED) == 12


def test_full_channel(code5):
    assert logical_error(code5, POLY5, 1e-3) / 1e-9 == pytest.approx(3.4355, abs=1e-3)
    assert logical_error(code5, IMPROVED, 1e-2, 1e4) == pytest.approx(5.4138e-6, rel=1e-3)
    assert logical_error(code5, DIST4, 1e-6, 100) / 1e-12 == pytest.approx(0.88962, rel=1e-3)


def test_erasure_lemma(code5):
    for f in (POLY5, IMPROVED, DIST4, unadapted_frame(5)):
        brute = min(erasure_distance_bruteforce(code5, f, [a]) for a in range(5))
        assert erasure_distance(code5, f, 1) == brute


def test_level1_is_injectivity():
    frames = [(0, 1, 2, 3, 4), (1, 1, 2, 3, 4), (5, 4, 3, 2, 1)]
    assert list(is_mds_level(5, frames, 1)) == [True, False, True]


@pytest.mark.parametrize("q", [5, 7, 11])
def test_levels12_impossible(q):
    perm, _ = find_levels12_permutation(q)
    assert perm is None


def test_subfield_distance(code5):
    from cliffmds import css_subfield_upper_bound, nontrivial_logicals, subfield_distance, subfield_distance_from_profile
    L = nontrivial_logicals(code5)
    assert len(L) == 15000
    assert subfield_distance(code5, POLY5, 3, L) == 5 > css_subfield_upper_bound(5, 1, 3) == 4
    assert subfield_distance(code5, DIST4, Fraction(3, 2), L) == 4 > css_subfield_upper_bound(5, 1, Fraction(3, 2))
    for f in (POLY5, IMPROVED, DIST4, unadapted_frame(5)):
        for lam in (1, Fraction(3, 2), 2, 3, 5):
            assert subfield_distance(code5, f, lam, L) == subfield_distance_from_profile(code5, f, lam)
