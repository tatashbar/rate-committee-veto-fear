# Programs and saved outputs

Programs for "When a Tougher Hawk Means Fewer Hikes: Veto Fear in a Rate Committee with an Endogenous State".
Every program is run from its own folder (`cd code2`, then `python classify.py`). The programs read each other by
relative paths (`../code2`, `../code13`, ...), so the folder layout must be kept.

## Packages

Python 3.11.0, NumPy 2.4.2, SciPy 1.17.1, SymPy 1.14.0 (only `code2/core_symbolic.py` and `code3/cstat.py`),
matplotlib 3.11.0 (only `figures/fig.py`). All arithmetic is IEEE double precision; no program uses interval
arithmetic or directed rounding.

## What is shipped

- `*.out` files hold the printed output of the program of the same name; their first line gives the command
  (the three files `supplement/scan_cover_part*.out` are written by `scan_cover.py` and start with a column header).
  All `.out` files are from runs made on 8 December 2026 with the package versions above.
- `*.txt`, `*.csv` and `*.npy` files are data files written by the programs (named below). Except for
  `code14/final_dov.txt` (run of 8 December 2026) they are the files of the original runs behind the numbers of the text.
- No shipped file is empty.
- Run times are wall times of a single run on a desktop computer under load, with one worker unless stated;
  they are a guide only.

## Notes for a reader who reruns

- Identical copies. `cut2.py` and `cutcont.py` (the solver of the Gaussian model) are identical in `code13` to `code16`;
  `curve.py` and `final.py` are identical in `code13` and `code14`; `deriv.py`, `deriv.txt` and `dersum.py` in `code15`
  and `code16`; `validate2.py` in `code14` and `code16`. Each folder keeps its copy so that its programs run in place.
- Workers. `curve.py`, `final.py`, `valrun.py`, `deriv.py` and `gslope15.py` start a pool of 4 worker processes,
  `deriv16.py` a pool of 2, `hawkhike2.py` a pool of the size given as its argument. The size is set in the program.
- Fixed output names. `roundbud.py`, `lowend.py`, `gslope15.py`, `hawkhike2.py`, `deriv.py`, `deriv16.py`, `homog.py`
  and `homog_check.py` write files with fixed names in their folder and overwrite the shipped ones.
- `code16/homog.py` loads `g.npy` if it is present with the right length. To recompute the one-member gain, move
  `g.npy` away first.
- `code4/estar.py` imports `tight.py` and `lemmaL.py`, whose loops run at import, so it prints three results
  (the third line is its own).
- `code14/validate2.py` (and its copy in `code16`): the Gauss-Legendre term of the error bound uses the exponent
  `2(FN-1)` for the rule with `FN = 16` nodes. The shipped `val_all.txt`, the files derived from it (`valsum.out`,
  `roundbud.txt`, `roundbud.out`, `supplement/mesh_summary.out`) and `code16/val_bd.out` were produced with the
  exponent `2 FN` in that line, which made this one term smaller by the factor e^6, about 403. With the corrected
  exponent the term is below `2e-29` for the X part and `3e-33` for the Z part. It is added to residual bounds of
  `1e-11` or more, so no printed digit of these files changes; `validate2.out` (run with the corrected line)
  prints the same numbers as the run before the correction.
- `code15/gslope15.py` counts sign changes of the hawk's gain on a mesh that contains the cut threshold `b` itself,
  where the gain is zero up to rounding; at one row this gives a count of 2 instead of 1.
- `code14/ms_tail.txt` is the continuation of one run of `multistart.py` at x = 0.28 (it prints the cutoff pair at each
  step); `mssum.py` reports zero starts for it because it has a different format.
- In the programs of the Gaussian model `x` and `y` are the weights divided by the cost of the high rate, c = 3:
  x = theta_H / 3, y = theta_D / 3 = 1/15.

## Two-state core and finite-state model

| Program | Command | Time | Output | What it gives |
|---|---|---|---|---|
| `code2/core_symbolic.py` | `python core_symbolic.py` | 29 min | `core_symbolic.out` | closed forms of the two-state core (thresholds of Lemma Structure, three identities of Lemma Ordering, welfare ratio, feedback ceiling), symbolically; classification by exact enumeration |
| `code2/classify.py` | `python classify.py` | 2 min | `classify.out` | Theorem Classification against enumeration of all sixteen maps, exact rational arithmetic, 1,772 draws |
| `code2/closed.py` | `python closed.py` | 2 min | `closed.out` | exact enumeration of the equilibria of the core (module used by other programs) and its own checks |
| `code2/checks.py` | `python checks.py` | 0.5 min | `checks.out` | equilibria and long-run shares at the parameters of Figure 1 |
| `code2/uniq.py` | `python uniq.py` | 1.5 min | `uniq.out` | regions with one and with two equilibria in the core |
| `code2/beta.py` | `python beta.py` | 0.5 min | `beta.out` | Proposition Feedback |
| `code2/three.py` | `python three.py` | 1 min | `three.out` | three members, simple majority against unanimity |
| `code2/threelevel.py` | `python threelevel.py 1 1`, `python threelevel.py 1 2` | 0.5 min each | `tl_conv1.txt`, `tl_conv2.txt` (redirect the output) | three-level example, cost r and r^2 |
| `code2/core.py`, `code2/kstate.py` | modules | | | finite models with two and with K inflation states |
| `code3/cstat.py` | `python cstat.py` | 3 min | `cstat.out` | Proposition Persistence and patience (SymPy) |
| `code3/gradual.py` | `python gradual.py` | 0.5 min | `gradual.out` | Theorem Gradualism, parts (a) to (c), exact |
| `code3/lemmaL.py` | module (its loop runs at import) | 0.5 min | | random monotone chains |
| `code4/estar.py` | `python estar.py` | 1 min | `estar.out` | Theorem Sharp collapse: 9,200 maps over 300 arbitrary chains |
| `code4/tight.py` | `python tight.py` | 1 min | `tight.out` | Theorem Sharp collapse, part 1: 38,632 maps over 400 chains |
| `code4/tight_detail.py` | `python tight_detail.py` | 2 min | `tight_detail.out` | the four ceilings that `tight.py` counts above the bound (relative excess 2.1e-7); conditions (M) and (D) for the 400 chains |
| `code4/fixes.py` | `python fixes.py` | 1 min | `fixes.out` | bound of Theorem Gradualism (d) in the three-level example |
| `code5/patience.py` | `python patience.py` | 2 min | `patience.out` | Proposition Patience |
| `code6/qFRex.py` (uses `qFR.py`, `agl.py`) | `python qFRex.py` | 0.5 min | `qFRex.out` | counterexamples with an interior target |
| `supplement/threelevel_protocols.py` | `python threelevel_protocols.py` | 3 min | `threelevel_protocols.out` | three-level example under four voting protocols: the largest hawk weight with a cut from the top rate |

## Gaussian model

| Program | Command | Time | Output | What it gives |
|---|---|---|---|---|
| `code10/consts.py` | `python consts.py` | 2.5 min | `consts.out` | constants of the model |
| `code11/tails.py` | `python tails.py` | 11 min | `tails.out` | Lemma Tails on a mesh of width 0.05, four weights |
| `supplement/tails_cell.py` | `python tails_cell.py` | 2 min | `tails_cell.out` | Lemma Tails: cell-by-cell lower bounds, the constants 150.95 and -54.875, the linear bounds beyond 167 and -85 |
| `code11/cont.py` | `python cont.py` | 1 min | `cont.out` | the stopping boundary c* |
| `code13/binf.py` | `python binf.py` | 3.5 min | `binf.out` | b_inf and a(b_inf) |
| `code13/cut2.py`, `cutcont.py` | `python cut2.py` (self-test) | 0.5 min | `cut2.out` | solver for a cutoff pair (a, b) |
| `code13/curve.py` | `python curve.py -7.56 -2.0 0.02 curve_fine.txt`; `python curve.py -55 2.5 0.5 curve_coarse.txt` | about 5 min per value of b with one worker | `curve_fine.txt`, `curve_coarse.txt` | curve of cutoff pairs, full scan of the hike threshold |
| `code14/curve.py` | `python curve.py -2.3 -1.36 0.02 curve_dov_partial.txt` | as above | `curve_dov_partial.txt` (48 rows) | dovish branch, first part |
| `code14/curvefast.py` | `python curvefast.py b0 b1 step a0 out` | 0.5 min per value of b | `cd1.txt` to `cd4.txt` | dovish branch by continuation from the start value a0; `curve_dov.txt` is `curve_dov_partial.txt` followed by the rows of `cd1.txt` to `cd4.txt`, without the last row of `cd4.txt` (b = 2.50, above b_d, no hike threshold) |
| `code13/final.py` | `python final.py curve_fine.txt final_fine.txt` (also `curve_coarse.txt final_coarse.txt`) | 0.5 min per row | `final_fine.txt`, `final_coarse.txt` | vote conditions on a mesh of [-60, 160] and their margins |
| `code14/final.py` | `python final.py curve_dov.txt final_dov.txt` | 70 min | `final_dov.txt` | the same on the dovish branch |
| `code13/solvex.py` | `python solvex.py 0.4 3.3333333333333335 33.333333333333336` | 9 min | `solvex.out` | rows of the table of Proposition Cutoff equilibria |
| `code14/solvex028.py` | `python solvex028.py` | 5 min | `solvex028.txt` (redirect the output) | the three cutoff pairs at theta_H = 0.84 |
| `code14/hawkhike2.py` | `python hawkhike2.py 4` | 3.5 min per row | `hawkhike2.txt` | gamma(a) on 11,843 pairs (a, b) |
| `code15/beyond.py` | `python beyond.py` | not rerun | `beyond.txt` | no hike threshold for b in (b_d, 2.7] |
| `code15/lowend.py` | `python lowend.py` | 12 min | `lowend.txt`, `lowend.out` | b_d and the low end of the dovish branch |
| `supplement/scan_cover.py` | `python scan_cover.py 1`, `2`, `3` | 20 to 45 min each | `scan_cover_part1.out` to `scan_cover_part3.out` | one hike threshold for each cut threshold; no cutoff pair with b > b_d or b < b_inf |
| `supplement/mesh_summary.py` | `python mesh_summary.py` | 5 s | `mesh_summary.out` | counts of mesh points, error bounds and margins quoted in the text, read from the saved outputs |
| `code14/validate2.py` | `python validate2.py` (one cutoff pair) | 8 min | `validate2.out` | a-posteriori error bound |
| `code14/valrun.py` | `python valrun.py val_all.txt ../code13/curve_fine.txt curve_dov.txt` | about 6 min per row with one worker (510 rows) | `val_all.txt` | the bound at every row of the two curve files |
| `code14/valsum.py` | `python valsum.py val_all.txt` | 10 s | `valsum.out` | summary of `val_all.txt` |
| `code15/supratio.py` | `python supratio.py` | not rerun | (prints) | the two constants used by `roundbud.py` |
| `code15/roundbud.py` | `python roundbud.py` | 1 min | `roundbud.txt`, `roundbud.out` | rounding budget added to the bounds of `val_all.txt` |
| `code15/deriv.py`, `code16/deriv.py` | `python deriv.py` | about 1.5 min per row with one worker (491 rows) | `deriv.txt` | s', s'', s''' along the curve |
| `code15/dersum.py` | `python dersum.py` | 10 s | `dersum.out` | requirement on the third derivative between mesh points |
| `code16/deriv16.py`, `dersum16.py` | `python deriv16.py`; `python dersum16.py` | not rerun; 10 s | `deriv16.txt`, `dersum16.out` | the 15 points where the number of panels changes |
| `hsign/scan.py` | `python scan.py scan.txt` | not rerun | `scan.txt` | sign changes of h_D and h_H along the curve |
| `hsign/check_b15.py`, `diag.py` | `python check_b15.py` | 0.5 min | `check_b15.out` | h_D at b = 1.5 |
| `code16/homog.py` | `python homog.py` | 25 min | `grid.npy`, `g.npy`, `dg.npy`, `homog.out` | Theorem on a nearly homogeneous committee: constants, one-member gain and slope |
| `code16/homog_check.py` | `python homog_check.py` | 10 min | `eta_cell.npy`, `homog_check.out` | the cell check of the inequality of that theorem |
| `code16/val_bd.py` | `python val_bd.py` | 6.5 min | `val_bd.out` | error of the solver at a = b = b_d |
| `supplement/homog_pointwise.py` | `python homog_pointwise.py` | 8 min | `homog_pointwise.out` | envelopes at b_d, the pointwise form of the inequality, the interval that contains every zero |
| `supplement/refpolicy_check.py` | `python refpolicy_check.py` | 1 min | `refpolicy_check.out` | the reference policy outside the box |
| `code15/gslope15.py` | `python gslope15.py` | 40 min with one worker | `gslope15.txt`, `gslope15.out` | slopes of both gains at 99 cutoff equilibria |
| `code14/multistart.py` | `python multistart.py 0.28 12 14 ms_x0.28.txt`; `0.4 12 11 ms_x0.4.txt`; `3.3333333333333335 12 12 ms_x3.33.txt`; `33.333333333333336 12 13 ms_x33.3.txt` | not rerun | `ms_x*.txt` | best-response iteration from random multi-interval policies |
| `code14/mssum.py` | `python mssum.py ms_x0.28.txt ms_x0.4.txt ms_x3.33.txt ms_x33.3.txt ms_tail.txt` | 2 s | `mssum.out` | summary of the 48 runs |
| `code14/ms_tail.py` | `python ms_tail.py` | not rerun | `ms_tail.txt` (redirect the output) | 40 more steps of one run at x = 0.28 |
| `supplement/solver2.py` | `python solver2.py` (self-test) | 7 min | `solver2.out` | second solver for the Gaussian model, used by the programs in `supplement` |
| `figures/fig.py` | `python fig.py` | 1 min | `curve_points.csv`, `fig.out`; the program also writes `fig_core.pdf`, `fig_core.png`, `fig_cutoffs.pdf` and `fig_cutoffs.png` (the two PDF files are in the folder `paper`) | the two figures |

"Not rerun" means that the shipped output is the file of the original run and the program was not run again in full
for this release.
