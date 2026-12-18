"""Component 1. Look value: what would a shot from here, right now, be worth?

xgboost on SkillCorner's shotQuality (a make probability: the same information as makes and misses with far less
noise), features read 0.32 s before the release, before the shooting motion. Look value = P(make) x 2 or 3.
One model per held-out game; tree depth, leaf size and rounds are tuned inside its nine training games.

    python -m model.look_value        ->  trained/look_{game}.ubj, trained/look_all.ubj, trained/look_tail.json
    python -m model.look_value --all  # only the model fitted on all games
"""
import itertools
import json
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed

from . import data as D
from . import features as F

EPS = 8                                       # frames before the release
GRID = [dict(max_depth=d, min_child_weight=w) for d, w in itertools.product([2, 3, 4], [5, 20])]
ROUNDS = [25, 50, 100, 150, 200, 300, 400]
TAIL_START, TAIL_CAP = 22.0, 25.0             # long-range offset: starts 22 ft from the rim, capped 25 ft later
RIM = "ball_carrier_rim_distance"
TRAINED_MODEL = str(D.TRAINED / "look_{}.ubj")


# ------------------------------------------------------------------ the model
def _params(combo):
    return dict(objective="reg:logistic", eta=0.05, subsample=0.8, colsample_bytree=0.8, nthread=1, seed=0,
                verbosity=0, **combo)


def _tail_fit(d, y):
    """Very few shots come from beyond 30 ft, so trees alone predict ~25% out to half court. Fix: an offset in the
    logit, a + b u + c u^2 with u = feet beyond TAIL_START, fitted on the training shots out there."""
    u = np.clip(d - TAIL_START, 0, TAIL_CAP)
    far, yc = u > 0, np.clip(y, 0.01, 0.99)
    c, b, _ = np.polyfit(u[far], np.log(yc[far] / (1 - yc[far])), 2)
    m = np.clip(y.mean(), 0.01, 0.99)
    return float(np.log(m / (1 - m))), float(min(b, 0.0)), float(min(c, 0.0))


def _dmatrix(X, d, coef, y=None):
    m = xgb.DMatrix(X, label=y)
    u = np.clip(d - TAIL_START, 0, TAIL_CAP)
    m.set_base_margin((coef[0] + coef[1] * u + coef[2] * u ** 2).astype(np.float32))
    return m


@lru_cache(maxsize=None)
def load(g):
    """The model that never saw game g (see data.fold)."""
    bst = xgb.Booster(dict(nthread=1))
    bst.load_model(TRAINED_MODEL.format(D.fold(g)))
    return bst, json.loads((D.TRAINED / "look_tail.json").read_text())[D.fold(g)]


def make_prob(g, carrier, TM, DF, shot_clock, period):
    """P(make) of n catch-and-shoot states. carrier: dict xy (n, 2), v, speed, accel; TM (n, 4, ..); DF (n, 5, ..)."""
    bst, coef = load(g)
    n = len(carrier["xy"])
    f = F.node_features(carrier, TM, DF)
    f["shot_clock"] = np.full(n, 12.0 if np.isnan(shot_clock) else shot_clock)
    f["period"], f["shot_dribbles"] = np.full(n, period), np.zeros(n)
    f[F.INTERACTION] = f[RIM] * f["shot_clock"]
    X = np.column_stack([f[k] for k in F.FEATURES]).astype(np.float32)
    return bst.predict(_dmatrix(X, f[RIM], coef))


def look_points(g, carrier, TM, DF, shot_clock, period):
    """Look value in points: P(make) x 2 or 3."""
    return make_prob(g, carrier, TM, DF, shot_clock, period) * np.where(
        F.is_three(carrier["xy"][:, 0], carrier["xy"][:, 1]), 3, 2)


# ------------------------------------------------------------------ training table: one row per shot
def _features_at(g, fr, shot, chance):
    """Feature row at one frame, or None if the ten players aren't all tracked."""
    K, (period, shot_clock) = D.kinematics(g), D.clocks(g)
    shooter, off, dfn = shot["shooter_id"], chance["off"], chance["dfn"]
    if len(off) != 5 or len(dfn) != 5 or shooter not in off or any(p not in K for p in off + dfn):
        return None
    if not 2 * D.VEL <= fr < len(period):
        return None
    s = chance["sign"]

    def side(ids):
        return dict(xy=np.stack([K[p]["xy"][fr] for p in ids])[None] * s,
                    v=np.stack([K[p]["v"][fr] for p in ids])[None] * s,
                    speed=np.array([[K[p]["speed"][fr] for p in ids]]),
                    accel=np.array([[K[p]["accel"][fr] for p in ids]]))
    f = F.node_features({k: v[:, 0] for k, v in side([shooter]).items()}, side([p for p in off if p != shooter]),
                        side(dfn))
    f = {k: float(v[0]) for k, v in f.items()}
    sc = shot_clock[fr]
    if np.isnan(sc) and shot["touch_shot_clock"] is not None:
        sc = np.clip(shot["touch_shot_clock"] - (fr - shot["touch_start"]) / D.FPS, 0, 24)
    f["shot_clock"], f["period"] = sc, min(period[fr], 5)                   # overtimes share one value
    f["shot_dribbles"] = float(np.searchsorted(shot["dribbles"], fr, side="right"))
    f[F.INTERACTION] = f[RIM] * sc
    return f if not np.isnan([f[c] for c in F.FEATURES]).any() else None


def shots(g):
    chance = D.chance_index(g)
    out = []
    for s in D.SOURCE.shots(g):
        if s["quality"] is None or np.isnan(s["quality"]) or s["chance_id"] not in chance:
            continue
        release = int(s["frame"])
        label = release - EPS if s["touch_start"] is None else max(release - EPS, s["touch_start"])
        rows = [_features_at(g, fr, s, chance[s["chance_id"]]) for fr in (label, release)]
        if None not in rows:                                  # tracked both before and at the release
            out.append(dict(game=g, shot_id=s["id"], sq=s["quality"], **rows[0]))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ training
def _fit_fold(held, X, y, g, d):
    tr = g != held
    X1, y1, g1, d1 = X[tr], y[tr], g[tr], d[tr]
    loss = np.zeros((len(GRID), len(ROUNDS)))
    for inner in np.unique(g1):
        a, b = g1 != inner, g1 == inner
        coef = _tail_fit(d1[a], y1[a])
        da, db = _dmatrix(X1[a], d1[a], coef, y1[a]), _dmatrix(X1[b], d1[b], coef)
        for i, combo in enumerate(GRID):
            bst = xgb.train(_params(combo), da, ROUNDS[-1])
            for j, r in enumerate(ROUNDS):
                loss[i, j] += float(np.sum((y1[b] - bst.predict(db, iteration_range=(0, r))) ** 2))
    i, j = np.unravel_index(loss.argmin(), loss.shape)
    coef = _tail_fit(d1, y1)
    bst = xgb.train(_params(GRID[i]), _dmatrix(X1, d1, coef, y1), ROUNDS[j])
    bst.save_model(TRAINED_MODEL.format(held))
    return coef, bst.predict(_dmatrix(X[~tr], d[~tr], coef)) if (~tr).any() else None


def main(only_all=False):
    """One model per held-out game, then one on all games ("all", for games outside them)."""
    s = pd.concat(Parallel(n_jobs=4)(delayed(shots)(g) for g in D.GAMES), ignore_index=True)
    X, y, g = s[F.FEATURES].to_numpy(np.float32), s.sq.to_numpy(), s.game.to_numpy()
    d = s[RIM].to_numpy()
    folds = ["all"] if only_all else D.GAMES + ["all"]
    res = Parallel(n_jobs=-1)(delayed(_fit_fold)(h, X, y, g, d) for h in folds)
    path = D.TRAINED / "look_tail.json"
    tail = json.loads(path.read_text()) if only_all else {}
    path.write_text(json.dumps({**tail, **{h: r[0] for h, r in zip(folds, res)}}, indent=1))
    if only_all:
        return print(f"look value: fitted on all {len(D.GAMES)} games, {len(s)} shots")
    pred = np.empty(len(y))
    for h, r in zip(D.GAMES, res):
        pred[g == h] = r[1]
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    print(f"look value: {len(s)} shots, R2 vs shotQuality on held-out games {r2:.3f}")


if __name__ == "__main__":
    main(only_all="--all" in sys.argv)
