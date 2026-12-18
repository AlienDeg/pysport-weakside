"""Paths and helpers shared by the analysis scripts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model import data as D

HERE = Path(__file__).resolve().parent
SOURCE = D.SOURCE.__name__.split(".")[-1]
OUT = HERE / "outputs" / ("" if SOURCE == "skillcorner" else SOURCE)       # tables rebuilt by the scripts (not in git)
RESULTS = HERE / "results.json"         # every number the write-up quotes (in git)
FIGURES = OUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
KEY = ["chance_id", "t", "mover"]       # one off-ball player at one read
INK, MUTED, LINE, SERIES = "#1f1f1d", "#6b6a66", "#c9c6bf", ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def moves():
    """The scored games, one table each (analysis.score)."""
    return [pd.read_parquet(f) for f in sorted(OUT.glob("moves_*.parquet"))]


def record(section, **numbers):
    """Store a script's numbers under its section of results.json."""
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    res[section] = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in numbers.items()}
    RESULTS.write_text(json.dumps(dict(sorted(res.items())), indent=1) + "\n")


def game_bootstrap(stat, games, n=1000, seed=0):
    """95% interval of stat(row indices) when whole games are resampled."""
    rng, ug = np.random.default_rng(seed), np.unique(games)
    idx = {g: np.where(games == g)[0] for g in ug}
    bs = [stat(np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])) for _ in range(n)]
    return [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]
