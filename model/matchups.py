"""Component 3a. Who is guarding whom: soft assignment after Franks et al. (2015).

A defender guards a point, not a man: mu_k = w_o O_k + w_b Ball + w_h Hoop for attacker k. His attention over the
five attackers is a softmax of -|D_j - mu_k|^2 / 2 s^2. Weights and s are fitted on SkillCorner's matchups, one set
per held-out game.

    python -m model.matchups          ->  trained/matchups.csv (one row per held-out game, and "all")
    python -m model.matchups --all    # only the fit on all games
"""
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import optimize

from . import data as D

STRIDE = 5                                    # frames between sampled moments


@lru_cache(maxsize=None)
def _fit_table():
    return pd.read_csv(D.TRAINED / "matchups.csv", dtype={"game": str}).set_index("game")


def params(g):
    """(w_o, w_b, w_h), s fitted without game g (see data.fold)."""
    r = _fit_table().loc[D.fold(g)]
    return np.array([r.w_off, r.w_ball, r.w_hoop]), float(r.sigma)


def frames(g):
    """Sampled half-court moments: O (n, 5, 2), D (n, 5, 2), B (n, 2), hoop (n, 2) in raw coordinates, and each
    defender's labelled matchup T (n, 5), -1 if none."""
    K, B = D.kinematics(g), D.ball(g)
    by_chance = {}
    for m in D.SOURCE.matchups(g):
        by_chance.setdefault(m["chance_id"], []).append(m)
    out = []
    for c in D.SOURCE.chances(g):
        f0, off, dfn = c["start"], c["off"], c["dfn"]
        if f0 is None or c["id"] not in by_chance or len(off) != 5 or len(dfn) != 5:
            continue
        if any(p not in K for p in off + dfn):
            continue
        hoop = D.HOOP * c["sign"]
        for f in range(f0, c["end"] + 1, STRIDE):
            if f >= len(B) or f >= len(K[off[0]]["xy"]):
                break
            O, Df = np.stack([K[p]["xy"][f] for p in off]), np.stack([K[p]["xy"][f] for p in dfn])
            if np.isnan(O).any() or np.isnan(Df).any() or np.isnan(B[f]).any():
                continue
            t = np.full(5, -1)
            for m in by_chance[c["id"]]:
                if m["start"] <= f <= m["end"] and m["defender_id"] in dfn and m["attacker_id"] in off:
                    t[dfn.index(m["defender_id"])] = off.index(m["attacker_id"])
            out.append((O, Df, B[f, :2], hoop, t))
    return tuple(np.stack(x) for x in zip(*out))


def attention(theta, O, Df, B, hoop):
    """theta = (raw weights of man, ball, hoop; log s). P[..., j, k]: attention of defender j on attacker k."""
    w = np.exp(theta[:3]); w = w / w.sum()
    mu = w[0] * O + w[1] * B[..., None, :] + w[2] * hoop[..., None, :]
    u = -((Df[..., :, None, :] - mu[..., None, :, :]) ** 2).sum(-1) / (2 * np.exp(2 * theta[3]))
    e = np.exp(u - u.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _nll(theta, O, Df, B, hoop, T):
    P, m = attention(theta, O, Df, B, hoop), T >= 0
    p = np.take_along_axis(P, np.where(m, T, 0)[..., None], -1)[..., 0]
    return -np.log(np.clip(p[m], 1e-12, 1)).mean()


def _fit_fold(held, rows):
    tr = tuple(np.concatenate(x) for x in zip(*(rows[g] for g in D.GAMES if g != held)))
    x0 = np.log([0.6, 0.1, 0.3, 3.0])
    th = optimize.minimize(_nll, x0, args=tr, method="Nelder-Mead", options=dict(maxiter=2000)).x
    w = np.exp(th[:3]); w /= w.sum()
    hit = near = np.nan                                       # "all" has no held-out game to score
    if held in rows:
        O, Df, B, hoop, T = rows[held]
        hit = (attention(th, O, Df, B, hoop).argmax(-1) == T)[T >= 0].mean()
        near = (((Df[:, :, None] - O[:, None]) ** 2).sum(-1).argmin(-1) == T)[T >= 0].mean()
    return dict(game=held, w_off=w[0], w_ball=w[1], w_hoop=w[2], sigma=np.exp(th[3]), top1=hit, nearest_top1=near)


def main(only_all=False):
    """One fit per held-out game, then one on all games ("all", for games outside them)."""
    rows = dict(zip(D.GAMES, Parallel(n_jobs=4)(delayed(frames)(g) for g in D.GAMES)))
    folds = ["all"] if only_all else D.GAMES + ["all"]
    res = pd.DataFrame(Parallel(n_jobs=5)(delayed(_fit_fold)(g, rows) for g in folds))
    if only_all:
        old = pd.read_csv(D.TRAINED / "matchups.csv", dtype={"game": str})
        res = pd.concat([old[old.game != "all"], res], ignore_index=True)
    res.to_csv(D.TRAINED / "matchups.csv", index=False)
    print(f"matchups: right man {res.top1.mean():.1%} of the time in held-out games "
          f"(closest attacker: {res.nearest_top1.mean():.1%})")


if __name__ == "__main__":
    main(only_all="--all" in sys.argv)
