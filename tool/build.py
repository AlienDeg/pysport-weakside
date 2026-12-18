"""Score plays and export them for the viewer (tool/index.html).

    python -m tool.build                                  # the plays in the README and the write-up (under a minute)
    python -m tool.build --game 188630                    # every play of a game (10-17 min)
    python -m tool.build --chance chance-188630-1-1       # one play (SkillCorner chance ids)

Writes tool/data/{chance_id}.js and tool/data/index.js; plays exported before are kept.
"""
import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from model import data as D  # noqa: E402
from tool import moves as M  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
PLAYS = {  # chance: (player to open on, menu label), in menu order
    "chance-188630-1-1": (59157, "Tobey: handoff, slip and cut · Q1 9:43"),
    "chance-188630-1-25": (59157, "Tobey: handoff and cut, kick to Jefferson for three · Q1 4:23"),
    "chance-184439-2-89": (36019, "Tavares: dive to a dunk · Q2 2:15"),
    "chance-114243-4-196": (59183, "Benítez: corner three · Q4 3:33"),
    "chance-179612-1-15": (59127, "Balcerowski: after a ball screen · Q1 6:57"),
    "chance-114086-2-55": (32336, "Robertson: flare vs curl · Q2 8:43")}
STRIDE = 2                                    # export every other frame


def _round(a, nd=1):
    return np.round(np.asarray(a, float), nd).tolist()


def _raster(ends, delta, lim):
    """The value surface: linear interpolation over the end points of his moves on a 1 ft grid, as base64 int8
    (127 = lim, -128 = out of reach)."""
    (x0, y0), (x1, y1) = np.floor(ends.min(0)), np.ceil(ends.max(0))
    gx, gy = np.arange(x0, x1 + 1e-9), np.arange(y0, y1 + 1e-9)
    q = np.full((len(gx), len(gy)), -128, np.int8)
    try:
        tri = mtri.Triangulation(ends[:, 0], ends[:, 1])
        Z = mtri.LinearTriInterpolator(tri, delta)(*np.meshgrid(gx, gy, indexing="ij"))
        ok = ~np.ma.getmaskarray(Z)
        q[ok] = np.clip(np.round(np.asarray(Z)[ok] / lim * 127), -127, 127).astype(np.int8)
    except (ValueError, RuntimeError):                       # all end points on a line
        pass
    return dict(x0=float(x0), y0=float(y0), nx=len(gx), ny=len(gy), q=base64.b64encode(q.tobytes()).decode())


def _score(g, ci, t, a):
    c = D.chances(g)[ci]
    return {i: M.score(g, c, t, a, i) for i in range(5) if i != a}


def export(g, c, scored):
    """The play as the viewer reads it. scored: list of (t, holder, {player: score})."""
    deltas = np.concatenate([np.abs(v - v[-1]) for _, _, s in scored for _, _, v, _ in s.values()])
    lim = float(max(0.05, np.ceil(np.quantile(deltas, 0.98) * 20) / 20))         # colour limit, vs his real move
    qlim = float(max(lim, deltas.max()))                                         # storage limit
    out = []
    for t, a, s in scored:
        movers = {}
        for i, (_, paths, v, look) in s.items():
            b = int(np.argmax(v[:-1]))                                           # last candidate = his real move
            movers[i] = dict(gain=round(float(v[b] - v[-1]), 3), value=round(float(v[-1]), 3),
                             look=[round(float(look[-1]), 2), round(float(look[b]), 2)],
                             best=_round(paths[b][::3]), real=_round(paths[-1][::3]),
                             surf=_raster(paths[:-1, -1], v[:-1] - v[-1], qlim))
        out.append(dict(t=t, holder=a, movers=movers))
    names, fc = D.rosters(g)[0], c["fc"] - c["f0"]
    frames = list(range(max(0, fc - 10), len(c["B"]), STRIDE))
    return dict(chance_id=c["chance_id"], game=g, offense=c["off_team_name"], defense=c["def_team_name"],
                pts=int(c["pts"]), fc=fc, stride=STRIDE, frames=frames, lim=lim, qlim=qlim,
                players=[names.get(p, str(p)) for p in c["off"]], defenders=[names.get(p, str(p)) for p in c["dfn"]],
                O=_round(c["O"][frames]), D=_round(c["D"][frames]), B=_round(c["B"][frames, :2]), reads=out)


def main():
    ap = argparse.ArgumentParser(description="Score plays and export them for tool/index.html")
    ap.add_argument("--game", nargs="*", default=[], help="game ids: export every play")
    ap.add_argument("--chance", nargs="*", default=[], help="SkillCorner chance ids")
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()
    want = set(a.chance) or (set() if a.game else set(PLAYS))
    games = sorted(set(a.game) | {w.split("-")[1] for w in want})
    missing = [g for g in games if g not in D.GAMES]
    if missing:
        sys.exit(f"No match folder for {', '.join(missing)} in {D.DATA}.")
    OUT.mkdir(exist_ok=True)
    idx = OUT / "index.js"
    index = {r["chance_id"]: r for r in json.loads(idx.read_text().split("=", 1)[1].rstrip(";\n"))} if idx.exists() else {}
    done = set()
    for g in games:
        t0 = time.time()
        C = D.chances(g)
        jobs = [(ci, t, h) for ci, c in enumerate(C) if g in a.game or c["chance_id"] in want for t, h in M.reads(c)]
        res = Parallel(n_jobs=a.jobs)(delayed(_score)(g, ci, t, h) for ci, t, h in jobs)
        plays = {}
        for (ci, t, h), s in zip(jobs, res):
            plays.setdefault(ci, []).append((t, h, s))
        for ci, scored in plays.items():
            c, cid = C[ci], C[ci]["chance_id"]
            p = export(g, c, scored)
            (OUT / f"{cid}.js").write_text(
                f'window.OFFBALL_PLAYS = window.OFFBALL_PLAYS || {{}};\nwindow.OFFBALL_PLAYS["{cid}"] = '
                + json.dumps(p, separators=(",", ":")) + ";\n")
            index[cid] = dict(chance_id=cid, offense=p["offense"], defense=p["defense"], pts=p["pts"])
            if cid in PLAYS:
                index[cid].update(player=c["off"].index(PLAYS[cid][0]), label=PLAYS[cid][1])
            done.add(cid)
        print(f"{g}: {len(plays)} plays, {len(jobs)} reads, {time.time() - t0:.0f} s", flush=True)
    for cid in sorted(want - done):
        print(f"{cid}: no reads to score (not a usable half-court chance, or nobody holds the ball for 1.2 s)")
    order = {cid: k for k, cid in enumerate(PLAYS)}
    rows = sorted(index.values(), key=lambda r: (order.get(r["chance_id"], 99), r["chance_id"]))
    idx.write_text("window.OFFBALL_INDEX = " + json.dumps(rows, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()
