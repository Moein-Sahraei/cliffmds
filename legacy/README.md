# Legacy stage scripts

Earlier, self-contained verification scripts from the development of the project. They are kept
for the record; the `cliffmds` package reproduces and supersedes their results.

| Script | What it checks | Extra dependency |
| --- | --- | --- |
| `stage_VI_qutrit_matching.py` | Qutrit [[3,1]]_3 code: syndrome matching, Hall obstruction, weighted matching on [[5,3,2]]_3 | `networkx` |
| `stage_VIII_mds.py` | [[5,1,3]]_5 polynomial adaptation at infinite bias, family minors for q = 3, 5, 7, binary counterexample | — |
| `stage_IX_fixed_bias_coefficients.py` | Exhaustive leading-coefficient optimisation over all 7,776 frames of [[5,1,3]]_5 | — |

Notes: `stage_VIII_mds.py` and `stage_IX_fixed_bias_coefficients.py` hard-code the logical operators
of the one-qudit code and should not be reused for k > 1. The binary counterexample in
`stage_VIII_mds.py` fails for field-size reasons (no 5-arc in PG(2, 2)), not because of the
accessibility constraints.
