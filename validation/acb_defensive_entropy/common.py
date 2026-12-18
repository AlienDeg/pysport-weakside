"""Shared paths and loaders for the defensive entropy project (standalone: reads only data/matches).

Tracking: the raw SkillCorner `*_tracking_data.jsonl.gz` is parsed once per game into
cache/{game}_players.parquet (frame, player_id, x, y) and cache/{game}_ball.parquet
(frame, ball_x, ball_y, ball_z). Player and ball tracks are 10 Hz knots interpolated to 25 fps,
so velocities need spans of >= 5-6 frames (VEL).

    ../../.venv/bin/python common.py      # build the cache for all games
"""
import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DATA = REPO / "data" / "matches"
CACHE = HERE / "cache"
OUT = HERE / "outputs"
for _d in (CACHE, OUT):
    _d.mkdir(exist_ok=True)
GAMES = sorted(d.name for d in DATA.iterdir() if d.is_dir())
HOOP_X = 40.75
VEL = 6  # backward span in frames for velocities


def _parse(path):
    with open(path, "rb") as f:
        if f.read(64).startswith(b"version https://git-lfs"):
            raise RuntimeError(f"{path} is a Git LFS pointer, not the tracking data.")
    ball, players = [], []
    with gzip.open(path, "rt") as f:
        for line in f:
            d = json.loads(line)
            frame = d["frameIdx"]
            xyz = (d.get("ball") or {}).get("xyz")
            if xyz is not None:
                ball.append((frame, xyz[0], xyz[1], xyz[2]))
            for p in (d.get("homePlayers") or []) + (d.get("awayPlayers") or []):
                if p.get("xyz") is not None and p.get("playerId") is not None:
                    players.append((frame, int(p["playerId"]), p["xyz"][0], p["xyz"][1]))
    ball = pd.DataFrame(ball, columns=["frame", "ball_x", "ball_y", "ball_z"])
    ball = ball.drop_duplicates("frame").sort_values("frame").reset_index(drop=True)
    players = pd.DataFrame(players, columns=["frame", "player_id", "x", "y"]).drop_duplicates(["frame", "player_id"])
    return ball, players.sort_values(["player_id", "frame"]).reset_index(drop=True)


def ensure_cache(g):
    g = str(g)
    bp, pp = CACHE / f"{g}_ball.parquet", CACHE / f"{g}_players.parquet"
    if not (bp.exists() and pp.exists()):
        ball, players = _parse(DATA / g / f"{g}_tracking_data.jsonl.gz")
        ball.to_parquet(bp, index=False)
        players.to_parquet(pp, index=False)
    return bp, pp


@lru_cache(maxsize=None)
def events(g):
    return json.load(open(DATA / g / f"{g}_dynamic_events.json"))


@lru_cache(maxsize=2)
def players(g):
    """dict pid -> (n_frames, 2) array of (x, y), NaN where missing."""
    p = pd.read_parquet(ensure_cache(g)[1], columns=["frame", "player_id", "x", "y"])
    n = int(p.frame.max()) + 1
    out = {}
    for pid, d in p.groupby("player_id"):
        a = np.full((n, 2), np.nan)
        a[d.frame.to_numpy()] = d[["x", "y"]].to_numpy()
        out[pid] = a
    return out


@lru_cache(maxsize=2)
def ball(g):
    """(n_frames, 3) array of ball x, y, z."""
    b = pd.read_parquet(ensure_cache(g)[0])
    n = int(b.frame.max()) + 1
    a = np.full((n, 3), np.nan)
    a[b.frame.to_numpy()] = b[["ball_x", "ball_y", "ball_z"]].to_numpy()
    return a


def hoop_of(g, possession_id):
    """Raw-tracking hoop for the attacking team (leftHoop True -> x = -40.75)."""
    poss = {p["id"]: p for p in events(g)["possessions"]}
    return np.array([-HOOP_X if poss[possession_id]["leftHoop"] else HOOP_X, 0.0])


def pos(g, pid, fr):
    a = players(g).get(pid)
    if a is None or fr < 0 or fr >= len(a):
        return np.array([np.nan, np.nan])
    return a[fr]


def vel(g, pid, fr, span=VEL):
    return (pos(g, pid, fr) - pos(g, pid, fr - span)) * 25 / span


if __name__ == "__main__":
    for g in GAMES:
        print(g, *[p.name for p in ensure_cache(g)])
