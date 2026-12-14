# cliffmds

**Clifford-adapted qudit quantum MDS codes under dephasing and erasure.**
Exact, finite-field tools for qudit stabilizer codes under biased noise. This is the companion code
to the manuscript *"Clifford-adapted qudit quantum MDS codes under dephasing and erasure"*
(M. Sahraei, in preparation).

Every number is computed exactly: linear algebra over F_q and complete enumeration with optimal
(maximum-likelihood) recovery. There is no Monte Carlo.

## What it does

The package works with the Grassl–Beth–Rötteler quantum MDS codes [[q, q−2m, m+1]]_q
(CSS, H_X = H_Z = rows t^j, q an odd prime) and with *frames*: a choice of single-qudit Clifford
on each site, which decides what physical dephasing becomes in the code frame.

| Result | Function |
| --- | --- |
| **Theorem 1.** In the frame W_t = X Z^{t^m}, the dominant errors see the Reed–Solomon code [q, q−2m, 2m+1]_q. | `check_rs_structure` |
| Restricted (infinite-bias effective) distance of any frame | `restricted_distance` |
| Exact logical error rate, all error weights, any bias η | `logical_error` |
| Exact leading coefficient lim P_L / p², scanned over every frame | `LeadingCoefficient` |
| **Lemma 1.** Dominant-error distance after e erasures, via the lemma or by brute force | `erasure_distance`, `erasure_distance_bruteforce` |
| Which levels M_1 … M_m of a frame are MDS | `is_mds_level`, `mds_profile`, `mds_profile_counts` |
| **Theorem 3.** Search for frames MDS at levels 1 and 2 | `find_levels12_permutation` |
| λ-subfield distance (Grassl–Horlemann–Weger) of a frame, exact and from its erasure profile | `subfield_distance`, `subfield_distance_from_profile` |

## Results and their status

| Result | Status |
| --- | --- |
| Theorem 1: Reed–Solomon structure of the dominant errors, for every odd prime q | Proved; checked for all 16 codes with q ≤ 13 |
| Exact finite-bias coefficients and frame optimisation for [[5,1,3]]_5 | Exact computation over all 7,776 frames |
| Lemma 1: erasure reduction and the joint bound t + e ≤ m | Proved, except one step (minimum-weight solutions are never stabilizers) verified by brute force on all tested frames |
| Trade-off: no frame is MDS at two consecutive levels | Exhaustive for q ≤ 7; levels 1–2 proved by search for primes ≤ 23 and, via a classical arc theorem, for large primes; conjectured in general |
| λ-subfield distance: adapted frames exceed every pure asymmetric CSS code for several λ, and equal min_j δ(M_(m−j)) + λj | Preliminary: exact computation for [[5,1,3]]_5 (all frames) and [[7,1,4]]_7 (polynomial frame); formula not yet proved; overlap with Galindo et al. (arXiv:2611.37843) still to be checked |

A manuscript is in preparation.

## Install

```bash
git clone https://github.com/Moein-Sahraei/cliffmds.git
cd cliffmds
pip install -e ".[test]"
pytest            # 16 tests, about a second
```

Requires Python ≥ 3.9 and NumPy. The legacy stage-VI script also needs `networkx`
(`pip install -e ".[legacy]"`).

## Quick start

```python
from cliffmds import PolyCode, polynomial_frame, restricted_distance, LeadingCoefficient, logical_error

code = PolyCode(q=5, m=2)                 # [[5,1,3]]_5
poly = polynomial_frame(5, 2)             # (X, XZ, XZ^4, XZ^4, XZ)
best = (1, 1, 2, 3, 0)                    # (X, X, XZ, XZ^2, Z)

restricted_distance(code, poly)           # 5   (the original frame gives 3)
lc = LeadingCoefficient(code)
lc(poly), lc(best)                        # Fraction(3, 2), Fraction(3, 4)  (eta -> inf)
float(lc(best, eta=100))                  # 0.8901
logical_error(code, best, p=1e-2, eta=1e4)  # 5.4138e-06
```

**Frame encoding:** direction index `0` is Z; index `1 + c` is X Z^c. A frame is a tuple of
q direction indices, one per site t = 0, …, q−1. `direction_name(q, i)` prints them.

## Reproducing the results

| Script | Paper | Runtime |
| --- | --- | --- |
| `python scripts/01_rs_theorem.py` | Theorem 1, all 16 codes with q ≤ 13 | seconds |
| `python scripts/02_finite_bias.py` | Section 4: Table 1, frame counts, collisions, full channel | ~10 s |
| `python scripts/03_erasure.py` | Sections 5–6 for q = 5, plus polynomial frames to q = 13 | seconds |
| `python scripts/03_erasure.py --q7` | adds the 2,097,152-frame scans for q = 7 (Table 2) | ~8 min |
| `python scripts/04_levels12_search.py 5 7 11 13 17 19 23` | Theorem 3 for primes ≤ 23 | ~2 min |
| `python scripts/05_subfield_metric.py [--q7]` | λ-subfield distance vs pure CSS codes | seconds (~1 min with `--q7`) |

Reference outputs are in `results/`.

## Repository layout

```
src/cliffmds/   field.py (F_p linear algebra) · codes.py (codes, frames, labels)
                distance.py (Theorem 1, restricted distance, MDS levels, erasures)
                channel.py (exact logical error, leading coefficients) · search.py (Section 6)
                subfield.py (λ-subfield distance)
scripts/        one script per result
tests/          pytest suite
results/        reference outputs of the scripts
legacy/         earlier stage-by-stage verification scripts (see legacy/README.md)
```

## Scope and open points

- **Assumptions.** Odd prime q, full-length codes (n = q), independent noise, and non-dominant
  errors uniform over the q² − q remaining Weyl operators.
- **Exponential cost.** `logical_error` needs q^(2n−2m) labels (fine for [[5,1,3]]_5 and
  [[7,1,4]]_7). Exhaustive frame scans cost (q+1)^q.
- **Open points:** prime powers q = p^r; the exact hypotheses of the arc theorem used for large
  primes; primes 29–83 in Theorem 3; a general proof of the trade-off conjecture and of the
  λ-subfield formula.

## Citation

See `CITATION.cff`. Until the manuscript is public, please cite this repository.

## License

MIT, see `LICENSE`.
