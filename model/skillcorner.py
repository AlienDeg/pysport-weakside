"""SkillCorner adapter: the only module that reads SkillCorner's files.

Reads data/matches/{game}/{game}_tracking_data.jsonl.gz, _dynamic_events.json and _game_data.json and returns the
records described in data.py. Another data source is one module with the same functions.
"""
import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "matches"


def games():
    return sorted(d.name for d in DATA.iterdir() if d.is_dir()) if DATA.exists() else []


# ------------------------------------------------------------------ needed to score a game
def tracking(g):
    """Tables frames (frame, period, shot_clock), ball (frame, x, y, z) and players (frame, player_id, x, y)."""
    path = DATA / g / f"{g}_tracking_data.jsonl.gz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Put the SkillCorner match folders in {DATA}.")
    with open(path, "rb") as f:
        if f.read(64).startswith(b"version https://git-lfs"):
            raise RuntimeError(f"{path} is a Git LFS pointer, not the tracking data. Run `git lfs pull` there.")
    frames, ball, players = [], [], []
    with gzip.open(path, "rt") as f:
        for line in f:
            d = json.loads(line)
            fr = d["frameIdx"]
            frames.append((fr, d.get("period"), d.get("shotClock")))
            xyz = (d.get("ball") or {}).get("xyz")
            if xyz is not None:
                ball.append((fr, *xyz[:3]))
            for p in (d.get("homePlayers") or []) + (d.get("awayPlayers") or []):
                if p.get("xyz") is not None and p.get("playerId") is not None:
                    players.append((fr, int(p["playerId"]), p["xyz"][0], p["xyz"][1]))
    frames = pd.DataFrame(frames, columns=["frame", "period", "shot_clock"]).drop_duplicates("frame")
    ball = pd.DataFrame(ball, columns=["frame", "x", "y", "z"]).drop_duplicates("frame")
    players = pd.DataFrame(players, columns=["frame", "player_id", "x", "y"]).drop_duplicates(["frame", "player_id"])
    return dict(frames=frames.sort_values("frame"), ball=ball.sort_values("frame"),
                players=players.sort_values(["player_id", "frame"]))


@lru_cache(maxsize=None)
def _events(g):
    return json.load(open(DATA / g / f"{g}_dynamic_events.json"))


@lru_cache(maxsize=None)
def rosters(g):
    """(player id -> 'First Last (#jersey)', team id -> team name)."""
    gd = json.load(open(DATA / g / f"{g}_game_data.json"))
    sides = [gd[s] for s in ("homeTeam", "awayTeam")]
    names = {p["playerId"]: f"{p['firstName']} {p['lastName']} (#{p['jersey']})" for s in sides for p in s["players"]}
    return names, {int(s["teamId"]): s.get("teamName") or s.get("name") for s in sides}


@lru_cache(maxsize=None)
def chances(g):
    """Every chance, in order. `start` is the frame the ball crosses half court (None if it never does)."""
    ev, teams = _events(g), rosters(g)[1]
    left = {p["id"]: p["leftHoop"] for p in ev["possessions"]}
    out = []
    for c in ev["chances"]:
        pid = c.get("possessionId")
        out.append(dict(id=c["id"], period=c.get("period"), start=c.get("frontcourtFrame"), end=c.get("endFrame"),
                        off=list(c["offPlayerIds"]), dfn=list(c["defPlayerIds"]),
                        off_team=teams.get(c.get("offTeamId")), def_team=teams.get(c.get("defTeamId")),
                        pts=c.get("ptsScored", 0), sign=None if pid not in left else -1.0 if left[pid] else 1.0,
                        halfcourt=not c.get("transition") and bool(c.get("usable", True))))
    return out


# ------------------------------------------------------------------ needed only to retrain
def shots(g):
    """Every shot with its quality label (a make probability, None if missing) and the touch it came from.
    made, fouled, three and assisted are only read by analysis/."""
    ev = _events(g)
    touch = {t["id"]: t for t in ev["touches"]}
    drib = pd.DataFrame(ev["dribbles"]).groupby("touchId").frame.apply(lambda s: np.sort(s.to_numpy())).to_dict()
    out = []
    for s in ev["shots"]:
        t = touch.get(s.get("touchId")) if isinstance(s.get("touchId"), str) else None
        q = s.get("shotQuality")
        out.append(dict(id=s["id"], chance_id=s["chanceId"], shooter_id=s.get("shooterId"), frame=s.get("startFrame"),
                        quality=None if q is None else q / 100, touch_start=t["startFrame"] if t else None,
                        touch_shot_clock=t.get("shotClock") if t else None, made=bool(s.get("outcome")), fouled=bool(s.get("fouled")),
                        three=bool(s.get("three")), assisted=bool(s.get("passerId")),
                        dribbles=drib.get(s.get("touchId"), np.array([], int))))
    return out


def passes(g):
    """Completed passes in play: no inbounds, no backcourt."""
    return [dict(id=p["id"], chance_id=p["chanceId"], passer_id=p["passerId"], receiver_id=p["receiverId"],
                 start=p["startFrame"], end=p["endFrame"])
            for p in _events(g)["passes"] if p["complete"] and not p["inbounds"] and not p["backcourt"]]


ACTIONS = {  # kind: (event table, player field, start field, end field)
    "off_screen": ("off_ball_screens", "cutterId", "frame", "frame"),       # he came off a screen
    "set_screen": ("off_ball_screens", "screenerId", "frame", "frame"),     # he set it
    "set_pick": ("picks", "screenerId", "frame", "frame"),                  # he screened for the ball
    "handoff": ("handoffs", "setterId", "frame", "frame"),                  # he handed the ball off
    "drive": ("drives", "ballhandlerId", "startFrame", "endFrame"),         # the holder is driving
    "closeout": ("closeouts", "ballhandlerId", "startFrame", "endFrame"),   # the holder is closed out on
}


def actions(g):
    """Tagged actions, for context in report/: dicts kind, player_id, start, end. Optional for a source."""
    ev, out = _events(g), []
    for kind, (table, who, start, end) in ACTIONS.items():
        out += [dict(kind=kind, player_id=e[who], start=e[start], end=e[end]) for e in ev.get(table, [])
                if e.get(who) is not None and e.get(start) is not None and e.get(end) is not None]
    return out


def picks(g):
    """Every pick with the coverage the source tagged (switch, show, blitz, ...)."""
    return [dict(id=p["id"], chance_id=p["chanceId"], coverage=p.get("scrDefType")) for p in _events(g)["picks"]]


def matchups(g):
    """Who guards whom, as frame intervals."""
    return [dict(chance_id=m["chanceId"], defender_id=m["defPlayerId"], attacker_id=m["offPlayerId"],
                 start=m["startFrame"], end=m["endFrame"]) for m in _events(g)["matchups"]]
