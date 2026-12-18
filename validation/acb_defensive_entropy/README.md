# Defensive entropy

Who is each defender guarding, frame by frame? A Franks et al. (2015) guarding-point model, fitted on
SkillCorner matchups, gives P(defender -> attacker). It yields two numbers:

* **Guard mass** G (column sum): how much of the defense is on an attacker. Near 0 means he's being left.
* **Split attention** H (a defender's entropy): 0 means locked on his man, ln 2 means split 50/50.

On top of closest-defender distance, guard mass improves the prediction of who gets the pass in 10 of
10 held-out games (it complements distance rather than replacing it). It adds nothing for the ball
handler. This is a spacing and shot-selection metric, not a contest metric.

**Full documentation: [`model_notes.md`](../model_notes.md)**
(provenance and prior art, model, every test, animations).

Standalone: reads only `data/matches/`. From this folder, with the environment from the main README:

```bash
../../.venv/bin/python common.py                 # tracking -> cache/
../../.venv/bin/python assignment.py             # LOGO fit -> outputs/assignment_fit.csv, assignment_frames.pkl
../../.venv/bin/python assignment_tests.py > outputs/assignment_tests.log
../../.venv/bin/python assignment_selection.py > outputs/assignment_selection.log
../../.venv/bin/python animate_assignment.py --n 2 --still     # also: --pnr, --coach
```

## R version (`R/`)

The same soft assignment and the stage-2 openness G_eff (s = 6 ft) rewritten in R (dplyr / tidyr / purrr,
jsonlite, nanoparquet for the comparison). It is standalone too and writes only to `R/outputs/`. From the repo root:

```bash
Rscript validation/acb_defensive_entropy/R/MAIN.R    # ~3 min the first time (tracking parse), then ~1 min
```

`utils/` holds the functions (data, assignment, openness). `src/` holds the numbered scripts
(01 cache → 02 frames → 03 LOGO fit → 04 openness at passes and before shots → 99 comparison with Python).
Against the Python outputs: same frames (79,215), targets and rows (11,516 pass options, 5,430 shooter frames).
With the same weights, P, G, G_eff and the hole agree to ~1e-14. The R fit (`optim` Nelder–Mead) stops slightly away
from scipy's: weights within 5e-5, σ within 3e-4, so G and G_eff differ by at most ~4e-4.
