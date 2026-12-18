"""Tracking-only source: possessions built from positions alone, with no event tags.

Reads only the tracking file: player and ball positions, which side each player is on, the period and the shot
clock. Everything the SkillCorner adapter takes from events is derived here:
    who has the ball     the closest player within HOLD_R of it; kept through passes of up to MAX_FLIGHT s, and a
                         defender closest for less than MIN_TOUCH s does not take the possession
    attack direction     per team and period, the half where it holds the ball with all ten players in one half
    a chance             a stretch where one team has the ball in the half it attacks, 5 v 5, with the shot clock
                         running (so no free throws or dead balls), cut at shot-clock resets; it starts when the
                         ball crosses half court and ends at the offense's last touch
    half court or not    transition if it starts at half court (within CROSSING ft) with fewer than MIN_BACK
                         defenders between the ball and the hoop
No names, no points scored and no training labels: it scores games with the shipped models, it cannot retrain them.

    WEAKSIDE_SOURCE=tracking_only python -m tool.build --game 188630
"""
import gzip
import json
from functools import lru_cache

import numpy as np

from .skillcorner import DATA, games, tracking  # noqa: F401  (same tracking files, nothing else)

MAX_FLIGHT = 2.0                        # s without a holder before the possession is dropped
MIN_TOUCH = 0.6                         # s a team must be closest to the ball to have it
MIN_BACK = 4                            # defenders goal-side of the ball for a half-court chance
CROSSING = 15.0                         # ft from half court: a chance that starts deeper is not a fast break


@lru_cache(maxsize=None)
def _sides(g):
    """player id -> 0 (home) or 1 (away)."""
    from . import data as D
    path = D.CACHE / f"{g}_sides.json"
    if not path.exists():
        out = {}
        with gzip.open(DATA / g / f"{g}_tracking_data.jsonl.gz", "rt") as f:
            for line in f:
                d = json.loads(line)
                for s, key in enumerate(("homePlayers", "awayPlayers")):
                    for p in d.get(key) or []:
                        if p.get("playerId") is not None:
                            out[int(p["playerId"])] = s
        path.write_text(json.dumps(out))
    return {int(k): v for k, v in json.loads(path.read_text()).items()}


def rosters(g):
    return {p: str(p) for p in _sides(g)}, {0: "home", 1: "away"}


@lru_cache(maxsize=None)
def chances(g):
    from . import data as D
    K, B, (period, clock), side = D.kinematics(g), D.ball(g), D.clocks(g), _sides(g)
    ids = np.array(sorted(K))
    X = np.stack([K[p]["xy"][:len(B)] for p in ids], 1)                  # (frames, players, 2), NaN off court
    s, on, n = np.array([side[p] for p in ids]), ~np.isnan(X[..., 0]), len(B)
    five = (on[:, s == 0].sum(1) == 5) & (on[:, s == 1].sum(1) == 5) & ~np.isnan(B[:, 0])
    # who has the ball, kept through passes
    d = np.where(on, np.linalg.norm(X - B[:, None, :2], axis=-1), np.inf)
    j = d.argmin(1)
    near = np.where(d[np.arange(n), j] <= D.HOLD_R, s[j], -1)
    edges = np.r_[0, np.where(near[1:] != near[:-1])[0] + 1, n]
    for a, b in zip(edges[:-1], edges[1:]):                              # drop touches too short to be a possession
        if near[a] >= 0 and b - a < MIN_TOUCH * D.FPS:
            near[a:b] = -1
    held = near >= 0
    last = np.maximum.accumulate(np.where(held, np.arange(n), 0))
    team = np.where(held[last] & (np.arange(n) - last <= MAX_FLIGHT * D.FPS), near[last], -1)
    # which way each team attacks in each period
    xs = np.where(on, X[..., 0], 0.0)
    one_half = five & ((xs >= 0).all(1) | (xs <= 0).all(1))
    sign = np.zeros(n)
    for p in np.unique(period[~np.isnan(period)]):
        for t in (0, 1):
            m = (period == p) & (team == t)
            sign[m] = 1.0 if np.sign(B[m & one_half & held, 0]).sum() >= 0 else -1.0
    sec = int(D.FPS)
    live = np.r_[np.zeros(sec, bool), clock[:-sec] - clock[sec:] > 0.5]      # the shot clock ran over the last second
    live |= np.r_[live[sec:], np.zeros(sec, bool)]                           # or runs over the next one
    front = five & live & (team >= 0) & (B[:, 0] * sign > 0)
    # cut into chances: same team, same period, no shot-clock reset
    reset = np.r_[False, np.diff(clock) > 1.0]
    cut = np.r_[True, (team[1:] != team[:-1]) | (period[1:] != period[:-1]) | ~front[1:] | ~front[:-1]] | reset
    starts = np.where(cut & front)[0]
    out = []
    for a in starts:
        b = a
        while b + 1 < n and front[b + 1] and not cut[b + 1]:
            b += 1
        touched = np.where(near[a:b + 1] == team[a])[0]
        if not len(touched):
            continue
        b = a + touched[-1]
        off, dfn = ids[on[a] & (s == team[a])], ids[on[a] & (s != team[a])]
        xd = X[a, np.isin(ids, dfn), 0] * sign[a]
        out.append(dict(id=f"chance-{g}-{int(period[a])}-t{len(out)}", period=int(period[a]), start=int(a), end=int(b),
                        off=[int(p) for p in off], dfn=[int(p) for p in dfn],
                        off_team=("home", "away")[team[a]], def_team=("away", "home")[team[a]], pts=0,
                        sign=float(sign[a]),
                        halfcourt=bool(B[a, 0] * sign[a] > CROSSING or (xd > B[a, 0] * sign[a]).sum() >= MIN_BACK)))
    return out
