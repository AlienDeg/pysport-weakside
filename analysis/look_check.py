"""Is shotQuality a better label than makes and misses? The look model against the same pipeline trained on makes.

Both are scored on real makes (non-fouled shots) in the game they never saw. The shotQuality-trained predictions
come from the shipped models; the make-trained model is fitted here and not kept.

    python -m analysis.look_check     ->  results.json
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from model import data as D
from model import features as F
from model import look_value as L

from . import common as A


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _tail_fit(d, y):
    """Long-range offset for make / miss labels (look_value._tail_fit needs a probability label)."""
    u = np.clip(d - L.TAIL_START, 0, L.TAIL_CAP)
    far = u > 0
    m = LogisticRegression(C=1e6, max_iter=2000).fit(np.c_[u[far], u[far] ** 2 / 10], y[far])
    m0 = np.clip(y.mean(), 0.01, 0.99)
    return float(np.log(m0 / (1 - m0))), float(min(m.coef_[0][0], 0.0)), float(min(m.coef_[0][1] / 10, 0.0))


def _fit_fold(held, X, y, g, d):
    """look_value._fit_fold with a make / miss label: tuned by log-loss inside the nine training games."""
    tr = g != held
    X1, y1, g1, d1 = X[tr], y[tr], g[tr], d[tr]
    par = lambda combo: {**L._params(combo), "objective": "binary:logistic"}  # noqa: E731
    loss = np.zeros((len(L.GRID), len(L.ROUNDS)))
    for inner in np.unique(g1):
        a, b = g1 != inner, g1 == inner
        coef = _tail_fit(d1[a], y1[a])
        da, db = L._dmatrix(X1[a], d1[a], coef, y1[a]), L._dmatrix(X1[b], d1[b], coef)
        for i, combo in enumerate(L.GRID):
            bst = xgb.train(par(combo), da, L.ROUNDS[-1])
            for j, r in enumerate(L.ROUNDS):
                loss[i, j] += logloss(y1[b], bst.predict(db, iteration_range=(0, r))).sum()
    i, j = np.unravel_index(loss.argmin(), loss.shape)
    coef = _tail_fit(d1, y1)
    bst = xgb.train(par(L.GRID[i]), L._dmatrix(X1, d1, coef, y1), L.ROUNDS[j])
    return bst.predict(L._dmatrix(X[~tr], d[~tr], coef))


def main():
    s = pd.concat(Parallel(n_jobs=4)(delayed(L.shots)(g) for g in D.GAMES), ignore_index=True)
    lab = pd.concat([pd.DataFrame(D.SOURCE.shots(g))[["id", "made", "fouled"]] for g in D.GAMES])
    s = s.merge(lab, left_on="shot_id", right_on="id")
    X, g, d = s[F.FEATURES].to_numpy(np.float32), s.game.to_numpy(), s[L.RIM].to_numpy()
    sq, made = s.sq.to_numpy(), s.made.to_numpy(float)
    p_sq, p_made = np.empty(len(s)), np.empty(len(s))
    for h, p in zip(D.GAMES, Parallel(n_jobs=5)(delayed(_fit_fold)(h, X, made, g, d) for h in D.GAMES)):
        bst, coef = L.load(h)
        p_made[g == h] = p
        p_sq[g == h] = bst.predict(L._dmatrix(X[g == h], d[g == h], coef))
    nf = ~s.fouled.to_numpy()
    delta = (logloss(made, p_sq) - logloss(made, p_made))[nf]
    per_game = pd.Series(delta).groupby(g[nf]).mean()
    res = dict(games=len(D.GAMES), shots=len(s), shots_not_fouled=int(nf.sum()),
               r2_vs_shot_quality=float(1 - np.sum((sq - p_sq) ** 2) / np.sum((sq - sq.mean()) ** 2)),
               logloss_on_makes_shot_quality_trained=float(logloss(made, p_sq)[nf].mean()),
               logloss_on_makes_make_trained=float(logloss(made, p_made)[nf].mean()),
               logloss_difference_ci=A.game_bootstrap(lambda i: delta[i].mean(), g[nf]),
               games_shot_quality_trained_better=int((per_game < 0).sum()))
    A.record("look_check", **res)
    print(f"look check: log-loss on real makes {res['logloss_on_makes_shot_quality_trained']:.3f} (trained on "
          f"shotQuality) vs {res['logloss_on_makes_make_trained']:.3f} (trained on makes), better in "
          f"{res['games_shot_quality_trained_better']} of {res['games']} games ({res['shots_not_fouled']} shots)")


if __name__ == "__main__":
    main()
