"""Component 4. Off-ball movement: what would the offense's next pass be worth if this player went somewhere else?

At a read t, for an off-ball attacker i:
  1. candidate moves: from his current position and velocity, a constant push at 1/4, 1/2, 3/4 and all of an attacker's
     top acceleration in 24 directions for 1.2 s (speed capped), plus `coast` (no push), `stop` (brake) and `actual`
  2. the ball, the holder and the other three attackers follow the recording
  3. the defense model reacts to each candidate for 1.2 s
  4. the pass value of the resulting state: sum over the holder's teammates of P(pass) x expected look at the catch

Every model used was trained without the game being scored.
"""
import numpy as np
import pandas as pd

from model import data as D
from model import defense, limits, look_value, pass_value

K = 3                                         # horizon, steps of 0.4 s (1.2 s)
H = K * D.STEP
VMAX, AMAX = limits.load()
N_DIR = 24
PUSH = np.array([0.25, 0.5, 0.75, 1.0])       # share of AMAX
CELL_MASS = 0.99                              # keep the densest cells holding 99% of each catch density
FPS, VEL, STEP, NHIST = D.FPS, D.VEL, D.STEP, D.NHIST


def reads(c):
    """Moments that can be scored, every 0.4 s: everyone tracked, and the same player holding the ball for the next
    1.2 s. Returns a list of (index into the chance, holder index)."""
    O, B = c["O"], c["B"]
    out = []
    for t in range(max(c["fc"] - c["f0"], NHIST * STEP + 2 * VEL), len(B) - H, STEP):
        idx = np.arange(t - NHIST * STEP - 2 * VEL, t + H + 1)
        if any(np.isnan(x[idx]).any() for x in (O, c["D"], B)):
            continue
        d = np.linalg.norm(O[t:t + H + 1] - B[t:t + H + 1, None, :2], axis=-1)
        h = d.argmin(1)
        if (h == h[0]).all() and (d[np.arange(len(h)), h] <= D.HOLD_R).all():
            out.append((t, int(h[0])))
    return out


# ------------------------------------------------------------------ 1. where he can go
def _push(p0, v0, acc, n):
    """Constant accelerations acc (m, 2) from (p0, v0), speed capped at VMAX. Positions (m, n, 2) at 25 fps."""
    p, v = np.repeat(p0[None], len(acc), 0), np.repeat(v0[None], len(acc), 0)
    P = [p]
    for _ in range(n - 1):
        v = v + acc / FPS
        v = v * np.minimum(1, VMAX / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9))
        p = p + v / FPS
        P.append(p)
    return np.stack(P, 1)


def _stop(p0, v0, n):
    """Brake at AMAX, then stand."""
    s0 = np.linalg.norm(v0)
    if s0 < 1e-6:
        return np.repeat(p0[None], n, 0)
    tc = np.minimum(np.arange(n) / FPS, s0 / AMAX)
    return p0 + (v0 / s0) * (s0 * tc - 0.5 * AMAX * tc ** 2)[:, None]


def candidates(c, t, i):
    """Names (m,) and paths (m, 31, 2) from t to t + 1.2 s. The last two are `stop` and `actual`."""
    O = c["O"]
    p0 = O[t, i].astype(float)
    v0 = ((O[t] - O[t - VEL]) * FPS / VEL)[i].astype(float)
    ang = np.arange(N_DIR) * 2 * np.pi / N_DIR
    acc = (PUSH[:, None, None] * AMAX * np.stack([np.cos(ang), np.sin(ang)], -1)[None]).reshape(-1, 2)
    names = ["coast"] + [f"push{s:.2f}_dir{np.degrees(a):.0f}" for s in PUSH for a in ang]
    P = _push(p0, v0, np.vstack([np.zeros((1, 2)), acc]), H + 1)
    x = P[:, -1]
    ok = (x[:, 0] > 1) & (x[:, 0] < 46) & (np.abs(x[:, 1]) < 24.5)                        # stays on the court
    return (np.array([n for n, k in zip(names, ok) if k] + ["stop", "actual"]),
            np.concatenate([P[ok], _stop(p0, v0, H + 1)[None], O[t:t + H + 1, i].astype(float)[None]]))


# ------------------------------------------------------------------ 2-3. the world if he goes there
def _ghosts(g, c, t, i, paths):
    """Defense at t, t + 0.4, t + 0.8 and t + 1.2 s for each candidate: (m, K + 1, 5, 2)."""
    m, gi = len(paths), t + STEP * np.arange(-NHIST, K + 1)
    O, Dt, B = (np.repeat(c[k][gi][None].astype(np.float32), m, 0) for k in "ODB")
    O[:, NHIST:, i] = paths[:, ::STEP].astype(np.float32)
    return np.concatenate([Dt[:, NHIST:NHIST + 1], defense.react(g, Dt, O, B, K)], 1)


def _states(c, t, i, paths, G):
    """Position, velocity, speed and acceleration of everyone at t + 1.2 s: dicts of (m, 5, ...) arrays."""
    m, e, X = len(paths), t + H, c["O"].astype(float)
    v, vp = (X[e] - X[e - VEL]) * FPS / VEL, (X[e - VEL] - X[e - 2 * VEL]) * FPS / VEL
    s = np.linalg.norm(v, axis=-1)
    O = {k: np.repeat(a[None], m, 0) for k, a in
         dict(xy=X[e], v=v, speed=s, accel=(s - np.linalg.norm(vp, axis=-1)) * FPS / VEL).items()}
    v = (paths[:, -1] - paths[:, -1 - VEL]) * FPS / VEL
    vp = (paths[:, -1 - VEL] - paths[:, -1 - 2 * VEL]) * FPS / VEL
    O["xy"][:, i], O["v"][:, i], O["speed"][:, i] = paths[:, -1], v, np.linalg.norm(v, axis=-1)
    O["accel"][:, i] = (O["speed"][:, i] - np.linalg.norm(vp, axis=-1)) * FPS / VEL
    dt = STEP / FPS
    dv, dvp = (G[:, -1] - G[:, -2]) / dt, (G[:, -2] - G[:, -3]) / dt
    ds = np.linalg.norm(dv, axis=-1)
    return O, dict(xy=G[:, -1].astype(float), v=dv, speed=ds, accel=(ds - np.linalg.norm(dvp, axis=-1)) / dt)


# ------------------------------------------------------------------ 4. what the next pass is worth there
OTHERS = np.array([[j for j in range(5) if j != k] for k in range(5)])


def _pick(P, rows, players):
    return {k: v[rows[:, None], players] for k, v in P.items()}


def _pass_value(g, O, Df, a, frame):
    """Pass value (m,) and expected look at the catch of each of the holder's teammates OTHERS[a] (m, 4)."""
    period, shot_clock = D.clocks(g)
    m, pm = len(O["xy"]), pass_value.load(g)
    opts = pd.DataFrame([o for r in range(m)
                         for o in pass_value.option_rows({k: O[k][r] for k in ("xy", "v", "speed")}, Df["xy"][r], a)])
    pi = pm.probs(opts)
    # the cells where each option is likely to catch the ball, stacked over options
    cells, weights = [], []
    for h in pm.catch_grids(opts):
        h = h.ravel()
        if h.sum() < 0.5:                                                # off the grid: where he stands
            cells.append(np.array([-1])); weights.append(np.array([1.0]))
            continue
        order = np.argsort(h)[::-1]
        order = order[:np.searchsorted(np.cumsum(h[order]), CELL_MASS) + 1]
        cells.append(order); weights.append(h[order] / h[order].sum())
    opt = np.repeat(np.arange(len(opts)), [len(x) for x in cells])
    cells, weights = np.concatenate(cells), np.concatenate(weights)
    row, k = opt // 4, opts.k.to_numpy()[opt]
    catcher = {q: v[row, k] for q, v in O.items()}
    catcher["xy"] = np.where(cells[:, None] >= 0, pass_value.CELLS[np.maximum(cells, 0)], catcher["xy"])
    pts = look_value.look_points(g, catcher, _pick(O, row, OTHERS[k]), {q: v[row] for q, v in Df.items()},
                                 shot_clock[frame], min(period[frame], 5))
    look = np.bincount(opt, weights * pts, minlength=len(opts)).reshape(m, 4)
    return (pi * look).sum(1), look


def score(g, c, t, a, i):
    """Every candidate move of off-ball attacker i at read t (ball held by a). Returns names (m,), paths (m, 31, 2),
    pass value (m,) and the look value at his own catch spot (m,)."""
    names, paths = candidates(c, t, i)
    O, Df = _states(c, t, i, paths, _ghosts(g, c, t, i, paths))
    value, look = _pass_value(g, O, Df, a, c["f0"] + t + H)
    return names, paths, value, look[:, list(OTHERS[a]).index(i)]
