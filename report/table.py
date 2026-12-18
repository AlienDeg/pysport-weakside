"""The scoring table every report section reads: one row per read and off-ball attacker.

    python -m report.table 188630                 ->  report/data/moves_188630.parquet   (10-17 min per game)
    python -m report.table 188630 --chances 6     # the first 6 chances only (a quick check)

Columns
  game, chance_id, period, frame, t         where: t is the index into the chance (see model.data.chances)
  off_team, def_team, pts                   the chance
  holder_id, mover_id                       who has the ball, whose moves are scored
  n_moves                                   reachable moves scored (his real move not counted)
  value_real, value_best, gain              pass value of his real move, of the best move, best - real
  pct                                       share of the reachable moves his real move matches or beats
  spread                                    best - worst reachable move
  look_real, look_best                      look value at his own catch spot
  best_move                                 name of the best move (see tool.moves.candidates)
  x, y, real_x, real_y, best_x, best_y      where he is, and where the two moves end 1.2 s later (attack frame, ft)
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from analysis import common as A  # noqa: E402
from model import data as D  # noqa: E402
from tool import moves as M  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"


def _rows(g, ci, t, a):
    c = D.chances(g)[ci]
    out = []
    for i in range(5):
        if i == a:
            continue
        names, paths, v, look = M.score(g, c, t, a, i)
        b = int(np.argmax(v[:-1]))                                               # last candidate = his real move
        out.append(dict(
            game=g, chance_id=c["chance_id"], period=c["period"], frame=c["f0"] + t, t=t,
            off_team=c["off_team_name"], def_team=c["def_team_name"], pts=int(c["pts"]),
            holder_id=c["off"][a], mover_id=c["off"][i], n_moves=len(v) - 1,
            value_real=v[-1], value_best=v[b], gain=v[b] - v[-1], pct=float((v[:-1] <= v[-1]).mean()),
            spread=v[:-1].max() - v[:-1].min(), look_real=look[-1], look_best=look[b], best_move=names[b],
            x=paths[-1, 0, 0], y=paths[-1, 0, 1], real_x=paths[-1, -1, 0], real_y=paths[-1, -1, 1],
            best_x=paths[b, -1, 0], best_y=paths[b, -1, 1]))
    return out


def build(g, jobs=-1, chances=None):
    C = D.chances(g)[:chances]
    todo = [(ci, t, a) for ci, c in enumerate(C) for t, a in M.reads(c)]
    res = Parallel(n_jobs=jobs)(delayed(_rows)(g, ci, t, a) for ci, t, a in todo)
    return pd.DataFrame([r for rows in res for r in rows])


def from_scores(g):
    """The same table from analysis/outputs/moves_{g}.parquet (analysis.score), without scoring again."""
    key = ["chance_id", "t", "mover"]
    m = pd.read_parquet(A.OUT / f"moves_{g}.parquet")
    act, cand = m[m.cand == "actual"].set_index(key), m[m.cand != "actual"]
    grp = cand.groupby(key).next_pts
    best = cand.loc[grp.idxmax()].set_index(key)
    beats = (cand.next_pts.to_numpy() <= act.next_pts.reindex(pd.MultiIndex.from_frame(cand[key])).to_numpy())
    d = pd.DataFrame(dict(n_moves=grp.size(), value_real=act.next_pts, value_best=best.next_pts,
                          gain=best.next_pts - act.next_pts, pct=pd.Series(beats, cand.index).groupby([cand[k] for k in key]).mean(),
                          spread=grp.max() - grp.min(), look_real=act.ev_mover, look_best=best.ev_mover,
                          best_move=best.cand, real_x=act.dest_x, real_y=act.dest_y, best_x=best.dest_x,
                          best_y=best.dest_y, holder=act.holder, mover_id=act.mover_id)).reset_index()
    ch = {c["chance_id"]: c for c in D.chances(g)}
    c = d.chance_id.map(ch)
    d["game"], d["period"], d["pts"] = g, [x["period"] for x in c], [int(x["pts"]) for x in c]
    d["frame"] = [x["f0"] + t for x, t in zip(c, d.t)]
    d["off_team"], d["def_team"] = [x["off_team_name"] for x in c], [x["def_team_name"] for x in c]
    d["holder_id"] = [x["off"][a] for x, a in zip(c, d.holder)]
    d["x"], d["y"] = np.array([x["O"][t, i] for x, t, i in zip(c, d.t, d.mover)]).T
    d = d.astype({k: "float64" for k in d.select_dtypes("float32")})
    return d.drop(columns=["holder", "mover"])


def load(g):
    path = OUT / f"moves_{g}.parquet"
    if not path.exists() and (A.OUT / f"moves_{g}.parquet").exists():
        OUT.mkdir(exist_ok=True)
        from_scores(g).to_parquet(path, index=False)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m analysis.score {g}` or `python -m report.table {g}`.")
    return pd.read_parquet(path)


def main():
    ap = argparse.ArgumentParser(description="Score every read of a game for the report")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--chances", type=int, default=None, help="only the first n chances")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for g in a.games:
        t0 = time.time()
        d = build(g, a.jobs, a.chances)
        d.to_parquet(OUT / f"moves_{g}.parquet", index=False)
        print(f"{g}: {d.chance_id.nunique()} chances, {len(d)} player-reads, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
