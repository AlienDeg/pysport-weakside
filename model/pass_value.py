"""Component 2. Pass value: who gets the ball next, and where does he catch it?

  who    conditional logit over the holder's four teammates (pass length, closest defender, defender nearest the
         passing lane, distance to the rim)
  where  forest conditional density of the catch displacement (catch spot - spot when the pass leaves): a random
         forest gives each training pass a weight, and the density is the weighted Gaussian kernel of their
         displacements

Pass value = sum over teammates of P(pass to k) x expected look value at his catch spot. It assumes a pass happens:
no turnovers and no holder's own shot. One model per held-out game.

    python -m model.pass_value        ->  trained/pass_{game}.joblib, trained/pass_all.joblib
    python -m model.pass_value --all  # only the model fitted on all games
"""
import sys
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.ensemble import RandomForestRegressor

from . import data as D

LOGIT_X = ["pass_dist", "pass_dist2", "cdd", "lane", "rim_dist"]
DISP_X = ["vx", "vy", "speed", "v_along", "v_across", "pass_dist", "cdd", "rim_dist", "x", "y", "passer_x", "passer_y"]
LEAVES = [5, 10, 25, 50]
BANDWIDTHS = [0.5, 0.75, 1.0, 1.5, 2.0]       # ft
N_TREES = 200

# 1 ft grid over the frontcourt
GX, GY = np.arange(0.5, 47, 1.0), np.arange(-24.5, 25, 1.0)
CELLS = np.stack(np.meshgrid(GX, GY, indexing="ij"), -1).reshape(-1, 2)


# ------------------------------------------------------------------ features
def _lane(P, a, b):
    """Distance from the closest of P (k, 2) to the segment a -> b."""
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1).min()


def option_rows(O, Dxy, a):
    """The four pass options of holder index a. O: dict xy (5, 2), v (5, 2), speed (5,); Dxy (5, 2)."""
    pas, out = O["xy"][a], []
    for k in range(5):
        if k == a:
            continue
        xy, v = O["xy"][k], O["v"][k]
        u = (xy - pas) / max(np.linalg.norm(xy - pas), 1e-6)
        out.append(dict(k=k, x=xy[0], y=xy[1], vx=v[0], vy=v[1], speed=O["speed"][k], v_along=v @ u,
                        v_across=v[0] * -u[1] + v[1] * u[0], pass_dist=np.linalg.norm(xy - pas),
                        rim_dist=np.linalg.norm(xy - D.HOOP), cdd=np.linalg.norm(Dxy - xy, axis=1).min(),
                        lane=_lane(Dxy, pas, xy), passer_x=pas[0], passer_y=pas[1]))
    return out


# ------------------------------------------------------------------ who: conditional logit
def _logit_X(d):
    return d.assign(pass_dist2=d.pass_dist ** 2 / 10)[LOGIT_X].to_numpy(float).reshape(-1, 4, len(LOGIT_X))


def _fit_logit(d):
    X = _logit_X(d)
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0)
    Xs, y = (X - mu) / sd, d.chosen.to_numpy().reshape(-1, 4).argmax(1)

    def nll(b):
        u = Xs @ b
        return -(u[np.arange(len(y)), y] - logsumexp(u, axis=1)).sum()
    return minimize(nll, np.zeros(X.shape[-1]), method="BFGS").x, mu, sd


# ------------------------------------------------------------------ where: forest conditional density
def _forest(X, Z, leaf):
    return RandomForestRegressor(N_TREES, min_samples_leaf=leaf, max_features=0.5, n_jobs=1, random_state=0).fit(X, Z)


def _weights(rf, leaves, Xq):
    """Weight of every training pass for each query: how often they share a leaf. (q, n)."""
    lq = rf.apply(Xq)
    W = np.zeros((len(Xq), len(leaves)))
    for t in range(lq.shape[1]):
        same = lq[:, t][:, None] == leaves[:, t][None]
        W += same / same.sum(1, keepdims=True)
    return W / lq.shape[1]


class PassModel:
    def __init__(self, rf, leaves, Z, h, logit):
        self.rf, self.leaves, self.Z, self.h, self.logit = rf, leaves, Z, h, logit

    def probs(self, opts):
        """Pass probability of each option, four consecutive rows per moment -> (moments, 4)."""
        b, mu, sd = self.logit
        u = ((_logit_X(opts) - mu) / sd) @ b
        return np.exp(u - logsumexp(u, axis=1, keepdims=True))

    def catch_grids(self, opts):
        """Where each option would catch the ball: density on the court grid, summing to 1 (all zero if off the
        grid). (options, 47, 50)."""
        W = _weights(self.rf, self.leaves, opts[DISP_X].to_numpy(float))
        out = []
        for w, (ox, oy) in zip(W, opts[["x", "y"]].to_numpy(float)):
            keep = w > 1e-6
            zx, zy = self.Z[keep, 0] + ox, self.Z[keep, 1] + oy
            ax = np.exp(-(GX[:, None] - zx[None]) ** 2 / (2 * self.h ** 2))
            ay = np.exp(-(GY[:, None] - zy[None]) ** 2 / (2 * self.h ** 2))
            out.append((ax * w[keep]) @ ay.T / (2 * np.pi * self.h ** 2))
        G = np.stack(out)
        return G / np.maximum(G.sum((1, 2), keepdims=True), 1e-12)


@lru_cache(maxsize=None)
def load(g):
    """The model that never saw game g (see data.fold)."""
    return PassModel(**joblib.load(D.TRAINED / f"pass_{D.fold(g)}.joblib"))


# ------------------------------------------------------------------ training table: passes x the four teammates
def _positions(g, fr, chance):
    """O, D dicts at one frame in the attack frame, or None if it isn't a tracked 5 v 5."""
    K, off, dfn = D.kinematics(g), chance["off"], chance["dfn"]
    if len(off) != 5 or len(dfn) != 5 or any(p not in K for p in off + dfn):
        return None
    if not 2 * D.VEL <= fr < len(K[off[0]]["xy"]):
        return None
    s = chance["sign"]
    O, Df = (dict(xy=np.stack([K[p]["xy"][fr] for p in ids]) * s, v=np.stack([K[p]["v"][fr] for p in ids]) * s,
                  speed=np.array([K[p]["speed"][fr] for p in ids])) for ids in (off, dfn))
    return None if any(np.isnan(P[k]).any() for P in (O, Df) for k in ("xy", "v")) else (O, Df)


def passes(g):
    """Every completed frontcourt pass x the passer's four teammates, read when the pass leaves."""
    chance = D.chance_index(g)
    out = []
    for p in D.SOURCE.passes(g):
        if p["receiver_id"] == p["passer_id"]:
            continue
        c = chance.get(p["chance_id"])
        if c is None:
            continue
        now, then = _positions(g, int(p["start"]), c), _positions(g, int(p["end"]), c)
        off = c["off"]
        if now is None or then is None or p["passer_id"] not in off or p["receiver_id"] not in off:
            continue
        a, r = off.index(p["passer_id"]), off.index(p["receiver_id"])
        catch = then[0]["xy"][r]
        if now[0]["xy"][a][0] <= 0 or catch[0] <= 0:                     # frontcourt only
            continue
        for o in option_rows(now[0], now[1]["xy"], a):
            out.append(dict(game=g, pass_id=p["id"], chosen=int(o["k"] == r), **o,
                            dx=catch[0] - o["x"], dy=catch[1] - o["y"]))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ training
def _fit_fold(d, held):
    tr, te = d[d.game != held], d[d.game == held]
    ch = tr[tr.chosen == 1]
    g, X, Z = ch.game.to_numpy(), ch[DISP_X].to_numpy(float), ch[["dx", "dy"]].to_numpy(float)
    score = np.zeros((len(LEAVES), len(BANDWIDTHS)))                     # inner leave-one-game-out log density
    for inner in np.unique(g):
        a, b = g != inner, g == inner
        d2 = ((Z[b][:, None] - Z[a][None]) ** 2).sum(-1)
        for i, leaf in enumerate(LEAVES):
            rf = _forest(X[a], Z[a], leaf)
            W = _weights(rf, rf.apply(X[a]), X[b])
            score[i] += [(logsumexp(-d2 / (2 * h * h), b=W, axis=1) - np.log(2 * np.pi * h * h)).sum()
                         for h in BANDWIDTHS]
    i, j = np.unravel_index(score.argmax(), score.shape)
    rf = _forest(X, Z, LEAVES[i])
    m = dict(rf=rf, leaves=rf.apply(X).astype(np.int32), Z=Z, h=BANDWIDTHS[j], logit=_fit_logit(tr))
    joblib.dump(m, D.TRAINED / f"pass_{held}.joblib", compress=("xz", 6))
    return PassModel(**m).probs(te)[te.chosen.to_numpy().reshape(-1, 4) == 1] if len(te) else np.empty(0)


def main(only_all=False):
    """One model per held-out game, then one on all games ("all", for games outside them)."""
    d = pd.concat(Parallel(n_jobs=4)(delayed(passes)(g) for g in D.GAMES), ignore_index=True)
    d = d.sort_values(["pass_id", "k"]).reset_index(drop=True)
    folds = ["all"] if only_all else D.GAMES + ["all"]
    p = np.concatenate(Parallel(n_jobs=-1)(delayed(_fit_fold)(d, g) for g in folds))
    if only_all:
        return print(f"pass value: fitted on all {len(D.GAMES)} games, {d.pass_id.nunique()} passes")
    print(f"pass value: {len(p)} passes, mean probability on the real receiver in held-out games {p.mean():.3f} "
          "(guessing: 0.25)")


if __name__ == "__main__":
    main(only_all="--all" in sys.argv)
