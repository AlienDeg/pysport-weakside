"""Score every off-ball move in every game: one row per (read, off-ball player, candidate move).

    python -m analysis.score [games ...] [--jobs 8]     ->  analysis/outputs/moves_{game}.parquet

About 10-17 min per game on a 10-core laptop. Games already scored are skipped.
"""
import argparse
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from model import data as D  # noqa: E402
from tool import moves as M  # noqa: E402

from . import common as A  # noqa: E402


def _chance(g, ci):
    c = D.chances(g)[ci]
    rows = []
    for t, a in M.reads(c):
        for i in range(5):
            if i == a:
                continue
            names, paths, value, look = M.score(g, c, t, a, i)
            rows.append(pd.DataFrame(dict(chance_id=c["chance_id"], t=t, mover=i, holder=a, mover_id=c["off"][i],
                                          cand=names, dest_x=paths[:, -1, 0].astype("float32"),
                                          dest_y=paths[:, -1, 1].astype("float32"), next_pts=value.astype("float32"),
                                          ev_mover=look.astype("float32"))))
    return pd.concat(rows, ignore_index=True) if rows else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games", nargs="*", default=D.GAMES)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    for g in a.games:
        out = A.OUT / f"moves_{g}.parquet"
        if out.exists():
            continue
        t0 = time.time()
        res = Parallel(n_jobs=a.jobs, batch_size=1)(delayed(_chance)(g, ci) for ci in range(len(D.chances(g))))
        d = pd.concat([r for r in res if r is not None], ignore_index=True).assign(game=g)
        d.to_parquet(out, index=False)
        print(f"{g}: {d.groupby(['chance_id', 't']).ngroups} reads, {d.groupby(A.KEY).ngroups} player-reads, "
              f"{len(d)} rows, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
