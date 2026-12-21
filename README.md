# When a Tougher Hawk Means Fewer Hikes: Veto Fear in a Rate Committee with an Endogenous State

Tohid Atashbar. Version v1.0, 9 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24991755 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.24991756 .

## What this is

A paper (`paper/committee_hawk.pdf`, with its LaTeX source) and the programs behind its computations and its
numbers, with their saved outputs side by side (`code/`).

## Summary

A committee of a hawk and a dove sets a policy rate each period. A change of the rate needs both votes, so last
period's rate is the status quo, and the rate moves next period's inflation. The paper shows that a more hawkish
hawk can make the committee respond less to inflation: the dove foresees that a hike, once made, will be vetoed
from being reversed, and refuses it. In a model with two inflation states the equilibria are classified in closed
form. When the dove's weight on inflation is below a threshold, a hawk above a second threshold leaves a single
equilibrium, in which no hike is ever approved from the low rate, and if the dove ruling alone would respond to
inflation, both members, the hawk included, are worse off from the low rate than under the dove alone. In that
model the collapse exists only when the vote moves the state. For any finite number of inflation states the paper
proves a sharp bound on the hawk's weight beyond which no equilibrium cuts, shows that simple majority with an odd
number of members removes the collapse while an even committee without a casting vote keeps it, and shows that
with a grid of rates and a convex cost the freeze survives finer grids exactly when the first step has a positive
marginal cost. In a model with Gaussian inflation on the real line, every equilibrium is shown to consist of
finitely many hike and cut intervals, and for one set of parameters the cutoff equilibria are computed for every
hawk weight: one above a hawk weight of 0.894, three between 0.806 and 0.894, and one below; along the hawkish
branch a stronger hawk pushes the hike threshold toward about ten standard deviations above mean inflation.

Limits. The model is stylized: a binary rate (or a grid of rates), two members with commonly known weights,
sincere voting between two continuations. The collapse and the welfare comparison hold under the stated
conditions on the dove's weight and for the low rate as the status quo. The Gaussian results are for one set of
parameters and are not calibrated to any central bank. The classification of cutoff equilibria is a
floating-point computation with error bounds at its 491 mesh points for the gains at the two cutoffs only; the
uniqueness of the hike threshold, the absence of cutoff pairs beyond the ends of the curve, the vote conditions
away from the cutoffs and the behaviour between mesh points are computed without an error bound. That every
equilibrium is a cutoff pair is shown only for hawk weights within 1.44e-5 of the dove's, with one inequality
checked in floating-point arithmetic without interval arithmetic and the optimality of the one-member cutoff
policy computed, not proved; for all larger hawk weights it is a conjecture.
Two constants of the tail bounds are evaluated numerically (by hand the bounds hold with weaker constants). The
last section of the paper lists, statement by statement, what is proved, what is computer-assisted, what is only
computed and what is conjectured.

## How to run

Python 3.11.0 with NumPy 2.4.2, SciPy 1.17.1, SymPy 1.14.0 and matplotlib 3.11.0. Each program is run from its
own folder inside `code/`. `code/README.md` gives the command, the run time and the output file of each program
and the statement of the paper that it supports. The saved outputs (`*.out`, `*.txt`, `*.npy`, `*.csv`) lie next
to the programs. To rebuild the paper: `pdflatex committee_hawk.tex`, three times, in `paper/`; the reference
list is written out in the source, so no bibliography program is needed (`committee_hawk.bbl` holds the same
list in natbib form).

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Claude Fable 5.2
(Anthropic) and Astra 6.2 (OpenAI), inside his own AI modeling tool, Economic Modeling Studio ("The Studio"),
https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance;
see the section of that name in the paper. The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to separate AI-assisted checks of the arguments, with corrections where needed. The author is responsible for the content and for any errors.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *When a Tougher Hawk Means Fewer Hikes: Veto Fear in a Rate Committee with an Endogenous State.* Version 1.0, 9 December 2026. https://doi.org/10.5281/zenodo.24991755 (all versions); https://github.com/tatashbar/rate-committee-veto-fear.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
