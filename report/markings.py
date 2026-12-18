"""What does each SkillCorner marking buy? For someone with tracking only: what is lost without it.

One function per marking, returning the score with it and without it, or None until the comparison has been run.
The numbers come from analysis/results.json (analysis.look_check and analysis.sources).

    python -m report.markings           ->  report/out/markings.csv
"""
import json
from pathlib import Path

import pandas as pd

from analysis import common as A

OUT = Path(__file__).resolve().parent / "out"


def _results(section):
    return json.loads(A.RESULTS.read_text()).get(section) if A.RESULTS.exists() else None


def matchups():
    """Who is guarding whom: weights fitted on the matchups against published weights that use no tags."""
    r = (_results("sources") or {}).get("matchups_top1")
    return r and dict(metric="agrees with the tagged matchup, held-out games", with_marking=r["fitted_on_tags"],
                      without=r["published_weights_no_tags"], without_is="weights published by Franks et al. (2015)")


def shot_quality():
    """Look value trained on shotQuality against the same model trained on makes."""
    r = _results("look_check")
    return r and dict(metric="log-loss on real makes (lower is better)",
                      with_marking=r["logloss_on_makes_shot_quality_trained"], without=r["logloss_on_makes_make_trained"],
                      without_is="the same model trained on makes and misses",
                      games_better=r["games_shot_quality_trained_better"], games=r["games"])


def passes():
    """Not measured. A possible extension: fit the pass model on passes found in the tracking as a change of ball
    holder between teammates, and compare it with the one fitted on marked passes."""
    return None


def chances():
    """Half-court chances and attack direction from the events against the same derived from tracking."""
    r = _results("sources")
    return r and dict(metric="share of scoreable time found", with_marking=1.0, without=r["scoreable_time_recovered"],
                      without_is="chances derived from positions and the shot clock (model/tracking_only.py)",
                      games=r["games"])


ROWS = [  # (marking, what it is used for, function)
    ("matchups", "fitting who guards whom", matchups),
    ("shotQuality", "the label of the look value", shot_quality),
    ("passes", "the labels of the pass value", passes),
    ("chances, possessions", "half-court segments, attack direction", chances),
]


def table():
    rows = []
    for marking, use, fn in ROWS:
        r = fn()
        rows.append(dict(marking=marking, used_for=use, **(r or dict(metric="not measured (possible extension)"))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    t = table()
    t.to_csv(OUT / "markings.csv", index=False)
    print(t.round(3).to_string(index=False))
