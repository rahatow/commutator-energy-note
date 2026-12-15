# Supplement to "A lower bound for the commutator energy of orthonormal observables, and strongly regular quantum graphs"

Rakhat Aitzhan. Numbering refers to the version of 15 December 2026.

[![verify](https://github.com/rahatow/commutator-energy-note/actions/workflows/verify.yml/badge.svg)](https://github.com/rahatow/commutator-energy-note/actions/workflows/verify.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25240125.svg)](https://doi.org/10.5281/zenodo.25240125)

The note itself (PDF and LaTeX source) is published on Zenodo: https://doi.org/10.5281/zenodo.25240125

This repository lets a reader check the formulas, examples and numerical data of the note without writing code.

## Contents

| File | What it is |
|---|---|
| `derivations.pdf`, `derivations.tex` | The algebra of the note written out step by step, and a table of boundary cases |
| `verify_exact.py` | Exact checks in rational arithmetic. Python standard library only. No rounding |
| `verify_numeric.py` | Floating-point checks in higher dimensions and of the stored data. Needs numpy |
| `search.py` | The searches behind Section 6. Rebuilds everything in `data/`. Needs numpy and scipy |
| `data/spaces.npz` | Coordinates of all spaces found by the searches |
| `data/table_runs.csv` | The value reached by each of the 2800 runs for the table in Question 14 and for (7,14) |
| `data/scan_D_le_7.csv` | Best value for every D <= 7 and D-1 <= M <= (D^2-1)/2 |
| `data/question15.json` | Counts of strongly regular spaces found for Question 15 |
| `logs/` | Recorded output of the three programs |
| `.github/workflows/verify.yml` | Runs both verification programs on GitHub after every change |

## How to run

```
python verify_exact.py                 # about 10 s
python -m pip install -r requirements.txt
python verify_numeric.py               # a few seconds
python search.py                       # about 1-2 minutes on 8 or more cores, optional
```

Python 3.9 or later. The recorded runs used Python 3.14.5, numpy 2.5.5 and scipy 1.18.1.
Each verification program prints one line per check and ends with `ALL CHECKS PASSED`. The exit code is 1 if a check fails.

## Which check covers which statement

| Statement | `derivations.pdf` | Exact | Numerical |
|---|---|---|---|
| Theorem 1, equations (1), (3) | Section 2 | random rational subspaces, D = 2, 3, 4 | (1): D = 2 to 7 |
| Lemma 2(ii), Corollary 3 | Section 3 | D = 2, 3, 4; minimum for all r <= D-1 | |
| Equation (5) | Section 4 | all matrix units, D = 2, 3, 4 | D = 2 to 7 |
| Theorem 4, parameters (4) | Section 4 | all 2 <= D <= 40, 0 < M < D^2-1 | 29 extremal examples up to D = 9 |
| Proposition 5 | Section 5 | through Example 6 | stored space with D = M = 4 |
| Example 6 | | complete enumeration of 5005 spaces | |
| Proposition 7 | Section 6 | tetrahedron ETF; difference set; conference matrix | simplex, harmonic and Paley ETFs; unbiased bases for D = 3, 5, 7 |
| Quantum rook's graph | | | D = 5 |
| Proposition 8 | Section 6 | rational phases, D = 2 to 5 | random phases, D = 2 to 8 |
| Proposition 9, Remark 10 | Section 6 | formula for 2x2, 2x3, 3x3, 2x4; 2x2x2 not extremal | formula and spectrum, also 2x5, 3x4 |
| Corollary 11 | | arithmetic for D <= 1000 | |
| Proposition 12, Corollary 13 | Section 7 | D = 3, 4; attained example | D = 3 to 6, random bases |
| Table in Question 14 | | | recomputed from stored coordinates |
| Question 15 | | | recomputed from stored coordinates |

## Method of the exact check

A space V is given by any basis Y_1, ..., Y_M with entries in Q(i). With the Gram matrix g, the operator K = sum X_i (x) X_i equals D * sum (g^-1)_ab Y_a (x) Y_b. The other quantities are rational in the same way, so no square roots appear.

## Format of `spaces.npz`

Each array has shape (D^2-1, M) and orthonormal columns c_1, ..., c_M. The matrices are X_i = sum_p c_i[p] * B_p, where B is the output of `basis(D)` in `verify_numeric.py`.

- `best_D*_M*`: best space found for the table of Question 14, and for (7,14)
- `scan_D*_M*`: best space for each pair of the scan
- `srg_nonextremal_D4_M4`: strongly regular but not extremal, S/D^2 = 3

## What this does not show

- The searches give upper bounds for the minimum. They do not prove that no extremal space exists in the five exceptional cases.
- The checks on random spaces test the formulas. The proofs are in the note.
- The counts of successful runs can change slightly with library versions.
- Statements quoted from the literature are not checked here.

## How to cite

R. Aitzhan, *A lower bound for the commutator energy of orthonormal observables, and strongly regular quantum graphs*, Zenodo (2026), https://doi.org/10.5281/zenodo.25240125

## License

The programs and data are under the MIT License (see `LICENSE`). The text of `derivations.tex` and `derivations.pdf` is not covered by it.

The programs and texts were prepared with substantial use of AI assistants, as stated in the note.
