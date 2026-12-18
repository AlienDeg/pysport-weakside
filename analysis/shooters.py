"""Did the players who caught and shot move better in the 3 s before the catch than their teammates did?

    python -m analysis.shooters     ->  results.json      (after analysis.score)
"""
import numpy as np
import pandas as pd

from model import data as D

from . import common as A


def main():
    rows, others = [], []
    for m in A.moves():
        g = m.game.iloc[0]
        ch = {c["chance_id"]: c for c in D.chances(g)}
        m["pct"] = m.groupby(A.KEY).next_pts.rank(pct=True)
        a = m[m.cand == "actual"]
        for s in D.SOURCE.shots(g):
            c = ch.get(s["chance_id"])
            if c is None or not s["assisted"] or s["touch_start"] is None or s["shooter_id"] not in c["off"]:
                continue
            catch, i = s["touch_start"] - c["f0"], c["off"].index(s["shooter_id"])
            w = a[(a.chance_id == c["chance_id"]) & (a.t < catch) & (a.t >= catch - 3 * D.FPS)]
            if (w.mover == i).sum() < 2:
                continue
            rows.append(dict(game=g, made=s["made"], pct=w[w.mover == i].pct.mean()))
            others.append(w[w.mover != i].pct.mean())
    d = pd.DataFrame(rows)
    res = dict(games=int(d.game.nunique()), assisted_shots=len(d), shooter_percentile=float(d.pct.mean()),
               teammates_percentile=float(np.nanmean(others)), shooter_percentile_made=float(d[d.made].pct.mean()),
               shooter_percentile_missed=float(d[~d.made].pct.mean()))
    A.record("shooters", **res)
    print(f"shooters: {res['shooter_percentile']:.3f} before the catch vs {res['teammates_percentile']:.3f} for their "
          f"teammates ({res['assisted_shots']} assisted shots, {res['games']} games)")


if __name__ == "__main__":
    main()
