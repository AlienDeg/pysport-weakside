# Validation: does coverage carry signal?

OBMV's defense model reads who is guarding whom (`model/matchups.py`). These scripts check that the coverage
it produces predicts what happens next, on the 10 SkillCorner Liga ACB games, leave one game out. They are
standalone research scripts and do not import `model/`.

| Folder | Role |
|---|---|
| `acb_defensive_entropy/` | Guarding point (attacker, ball, hoop) and a softmax over defenders, fitted on SkillCorner matchups. Coverage G, defender entropy, hole. Python, with an R port in `R/`. Notes: [`model_notes.md`](model_notes.md) |
| `acb_coverage_shot_quality/` | Coverage before the shot → SkillCorner shotQuality (`shooter_check.py`); the hole after picks → points (`stage2.py`, `tests.py`); showcase plays (`showcase_candidates.py`) |

`acb_coverage_shot_quality` reads the loader and the held-out fit from `acb_defensive_entropy/` (run that first).
Both read `data/matches/` at the repo root.

## Run

From the repo root, with the environment from the main README:

```bash
cd validation/acb_defensive_entropy
../../.venv/bin/python common.py                 # tracking -> cache/ (~15 s)
../../.venv/bin/python assignment.py             # leave-one-game-out fit (~1 min)
../../.venv/bin/python assignment_tests.py > outputs/assignment_tests.log      # receiver choice

cd ../acb_coverage_shot_quality
../../.venv/bin/python build.py                               # pass rows + pick timelines (~20 s)
../../.venv/bin/python tests.py > outputs/tests.log           # hole, recovery, receiver choice
../../.venv/bin/python stage2.py > outputs/stage2.log         # stage-2 openness G_eff, picks
../../.venv/bin/python shooter_check.py > outputs/shooter_check.log   # coverage -> shotQuality; hole -> points split
```
