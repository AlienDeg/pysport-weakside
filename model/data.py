"""Paths, the data source and kinematics shared by every model.

The models never read a vendor's files. They read a data source: a module with the functions below, set as SOURCE.
skillcorner.py reads SkillCorner's tracking and event tags; tracking_only.py builds the same records from positions
alone. Pick one with the environment variable WEAKSIDE_SOURCE (default skillcorner); another source is one more
module with the same functions.

  needed to score a game with the shipped models
    games()       game ids
    tracking(g)   tables frames (frame, period, shot_clock), ball (frame, x, y, z), players (frame, player_id, x, y)
    rosters(g)    (player id -> label, team id -> name)
    chances(g)    list of dicts: id, period, start (frame the ball crosses half court), end, off and dfn (five player
                  ids each), off_team, def_team, pts, sign (multiply raw x, y by it so the offense attacks +x) and
                  halfcourt (False for transition or unusable chances)
  needed only to retrain
    shots(g)      dicts: id, chance_id, shooter_id, frame (release), quality (make probability), touch_start,
                  touch_shot_clock, dribbles (frames); made, fouled, three, assisted for analysis/
    passes(g)     dicts: id, chance_id, passer_id, receiver_id, start, end (completed, in play)
    matchups(g)   dicts: chance_id, defender_id, attacker_id, start, end
    picks(g)      dicts: id, chance_id, coverage (only for model/tendencies.py)
  optional
    actions(g)    dicts: kind, player_id, start, end (screens, picks, handoffs, drives, closeouts; context in report/)

Conventions a source must deliver
  * Feet and seconds, origin at the centre of the court, hoops at (+-40.75, 0).
  * 25 frames per second. The SkillCorner tracking is interpolated from 10 Hz, so velocities use a 6-frame (VEL)
    backward difference.
  * "Attack frame": positions times `sign`, so the offense always attacks the hoop at (+40.75, 0).

The tracking is parsed once per game into model/cache/.
"""
import importlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = importlib.import_module(f"{__package__}.{os.environ.get('WEAKSIDE_SOURCE', 'skillcorner')}")

HERE = Path(__file__).resolve().parent
DATA = SOURCE.DATA
CACHE = HERE / "cache"                  # parsed tracking and training tables (rebuilt from the data, not in git)
TRAINED = HERE / "trained"              # fitted models: one per held-out game and one on all games (in git)
CACHE.mkdir(exist_ok=True)
TRAINED.mkdir(exist_ok=True)

GAMES = SOURCE.games()
HOOP = np.array([40.75, 0.0])           # feet from the centre of the court
FPS = 25
VEL = 6                                 # frames, backward span for velocity and acceleration
STEP = 10                               # frames per step of the defense model and between reads (0.4 s)
NHIST = 3                               # past steps the defense model sees (1.2 s)
HOLD_R = 4.0                            # ft: the closest attacker within this of the ball is its holder


# ------------------------------------------------------------------ the source
def _table(g, name):
    path = CACHE / f"{g}_{name}.parquet"
    if not path.exists():
        for k, df in SOURCE.tracking(g).items():
            df.to_parquet(CACHE / f"{g}_{k}.parquet", index=False)
    return pd.read_parquet(path)


def rosters(g):
    """(player id -> 'First Last (#jersey)', team id -> team name)."""
    return SOURCE.rosters(g)


def fold(g):
    """Which fitted models score game g: the ones trained without it, or, for a game outside the training games,
    the ones trained on all of them ("all"). WEAKSIDE_MODELS=all forces the second, as on a new game."""
    held_out = (TRAINED / f"look_{g}.ubj").exists() and os.environ.get("WEAKSIDE_MODELS") != "all"
    return g if held_out else "all"


@lru_cache(maxsize=None)
def chance_index(g):
    """Chance id -> the source's chance record."""
    return {c["id"]: c for c in SOURCE.chances(g)}


# ------------------------------------------------------------------ tracks (raw coordinates, NaN where missing)
@lru_cache(maxsize=2)
def ball(g):
    """(n_frames, 3): ball x, y, z."""
    b = _table(g, "ball")
    a = np.full((int(b.frame.max()) + 1, 3), np.nan)
    a[b.frame.to_numpy()] = b[["x", "y", "z"]].to_numpy()
    return a


@lru_cache(maxsize=2)
def kinematics(g):
    """player id -> dict(xy (n, 2), v (n, 2), speed (n,), accel (n,))."""
    p = _table(g, "players")
    n = int(p.frame.max()) + 1
    out = {}
    for pid, d in p.groupby("player_id"):
        xy = np.full((n, 2), np.nan)
        xy[d.frame.to_numpy()] = d[["x", "y"]].to_numpy()
        v = np.full((n, 2), np.nan)
        v[VEL:] = (xy[VEL:] - xy[:-VEL]) * FPS / VEL
        speed = np.hypot(v[:, 0], v[:, 1])
        accel = np.full(n, np.nan)
        accel[VEL:] = (speed[VEL:] - speed[:-VEL]) * FPS / VEL
        out[pid] = dict(xy=xy, v=v, speed=speed, accel=accel)
    return out


@lru_cache(maxsize=2)
def clocks(g):
    """(n_frames,) arrays: period and shot clock."""
    f = _table(g, "frames")
    n = int(f.frame.max()) + 1
    period, shot_clock = np.full(n, np.nan), np.full(n, np.nan)
    period[f.frame.to_numpy()] = f.period.to_numpy(float)
    shot_clock[f.frame.to_numpy()] = f.shot_clock.to_numpy(float)
    return period, shot_clock


# ------------------------------------------------------------------ half-court possessions
PAD = NHIST * STEP                      # frames kept before the ball crosses half court (history)


@lru_cache(maxsize=None)
def chances(g):
    """Every usable, non-transition 5 v 5 half-court chance: attack-frame tracks O (n, 5, 2), D (n, 5, 2),
    B (n, 3) from PAD frames before the ball crosses half court (index fc - f0) to the end of the chance."""
    K, B = kinematics(g), ball(g)
    out = []
    for c in SOURCE.chances(g):
        fc, off, dfn = c["start"], c["off"], c["dfn"]
        if fc is None or len(off) != 5 or len(dfn) != 5 or not c["halfcourt"]:
            continue
        f0, f1 = fc - PAD, c["end"]
        if f0 < 0 or f1 >= len(B) or f1 - fc < STEP:
            continue
        fr = np.arange(f0, f1 + 1)
        try:
            O = np.stack([K[p]["xy"][fr] for p in off], 1)
            D = np.stack([K[p]["xy"][fr] for p in dfn], 1)
        except (KeyError, IndexError):
            continue
        s = c["sign"]
        out.append(dict(game=g, chance_id=c["id"], period=c["period"], f0=f0, fc=fc, off=list(off), dfn=list(dfn),
                        off_team_name=c["off_team"], def_team_name=c["def_team"],
                        pts=c["pts"], O=(O * s).astype(np.float32), D=(D * s).astype(np.float32),
                        B=(B[fr] * [s, s, 1]).astype(np.float32)))
    return out


def holder(O, Bxy):
    """O (..., 5, 2), Bxy (..., 2) -> one-hot (..., 5); zeros when nobody is within HOLD_R (pass in flight)."""
    d = np.linalg.norm(O - Bxy[..., None, :], axis=-1)
    h = np.zeros(d.shape, np.float32)
    k = d.argmin(-1)[..., None]
    np.put_along_axis(h, k, (np.take_along_axis(d, k, -1) <= HOLD_R).astype(np.float32), -1)
    return h
