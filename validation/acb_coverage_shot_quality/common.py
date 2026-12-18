"""Coverage checks: does the defense resolve correctly (not just quickly), and is it late?

Reuses the loader and the held-out (LOGO) assignment fit of acb_defensive_entropy/. Adds:
  * a "guarding nobody" option in the softmax (cost c^2 / 2 sigma^2), giving G_null
  * arrival time T[j, k] for defender j to reach attacker k's guarding point (reaction TAU, then VMAX)
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CORE = REPO / "acb_defensive_entropy"
_spec = importlib.util.spec_from_file_location("core_common", CORE / "common.py")
_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_core)
GAMES, ball, events, hoop_of, players = _core.GAMES, _core.ball, _core.events, _core.hoop_of, _core.players

OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
FIT = pd.read_csv(CORE / "outputs" / "assignment_fit.csv").assign(game=lambda d: d.game.astype(str)).set_index("game")
TAU, VMAX = 0.3, 18.0       # s, ft/s (VMAX ~ 99th pct of player speed, 16.9-20.6 ft/s at 99/99.9)
VEL = 6                     # frames for velocity (10 Hz knots at 25 fps)
C_GRID = [3, 4, 5, 6, 8, 10, 15]


def params(g):
    r = FIT.loc[str(g)]
    return np.array([r.g_off, r.g_ball, r.g_hoop]), r.sigma


def state(g, off, dfn, f, PL, B):
    """O (5,2), D (5,2), Vd (5,2) defender velocity, ball xy; None if anything missing."""
    if f - VEL < 0 or f >= len(B):
        return None
    try:
        O = np.stack([PL[p][f] for p in off]); D = np.stack([PL[p][f] for p in dfn])
        D0 = np.stack([PL[p][f - VEL] for p in dfn])
    except (KeyError, IndexError):
        return None
    if np.isnan(O).any() or np.isnan(D).any() or np.isnan(B[f, :2]).any():
        return None
    V = (D - D0) * 25 / VEL
    V = np.where(np.isnan(V), 0, V)
    return O, D, V, B[f, :2]


def guard_points(w, O, Bxy, H):
    return w[0] * O + w[1] * Bxy + w[2] * H


def assign(g, O, D, Bxy, H, c=None):
    """P (5 def x 5 off). With c: softmax includes a 'nobody' option with logit -c^2/2s^2 (rows sum < 1)."""
    w, s = params(g)
    mu = guard_points(w, O, Bxy, H)
    d2 = ((D[:, None] - mu[None]) ** 2).sum(-1)
    u = -d2 / (2 * s * s)
    if c is not None:
        u = np.concatenate([u, np.full((5, 1), -c * c / (2 * s * s))], 1)
    m = u.max(1, keepdims=True)
    e = np.exp(u - m)
    P = e / e.sum(1, keepdims=True)
    return (P[:, :5] if c is not None else P), mu


def entropy(P):
    return -(P * np.log(np.clip(P, 1e-12, 1))).sum(-1)


def arrival(D, V, mu):
    """T[j, k] seconds for defender j to reach guarding point k."""
    p = D + V * TAU
    return TAU + np.linalg.norm(p[:, None] - mu[None], axis=-1) / VMAX


def holder(O, Bxy, prev=None, r=4.0):
    d = np.linalg.norm(O - Bxy, axis=1)
    return int(d.argmin()) if d.min() <= r or prev is None else prev


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def option_feats(O, D, hidx, H):
    """Receiver-model base features for the 4 off-ball attackers (passer = holder hidx)."""
    c = O[hidx]
    rows = []
    for k in range(5):
        if k == hidx:
            continue
        rd = np.linalg.norm(O[k] - H)
        rows.append(dict(k=k, pass_dist=np.linalg.norm(O[k] - c), rim_dist=rd,
                         three=int(rd >= 22.15 or abs(O[k][1]) >= 21.65),
                         lane=seg_dist(D, c, O[k]).min(), cdd=np.linalg.norm(D - O[k], axis=1).min()))
    return rows
