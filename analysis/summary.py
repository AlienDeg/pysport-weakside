"""Headline numbers of the move values, how stable a player's average is, and a check against what happened.

  1. Spread across reachable moves, best - real, and the real move's percentile among the moves he could reach.
  2. Split-half reliability of a player's mean percentile, raw and role-adjusted (minus the mean of his
     ball-distance x rim-distance cell: far from the ball the surface is flat and a high percentile is easy).
  3. Per chance: the offense's mean percentile vs points scored and vs the shot's shotQuality.

    python -m analysis.summary     ->  results.json      (after analysis.score and analysis.when)
"""
import numpy as np
import pandas as pd

from model import data as D

from . import common as A


def slope(x, y, games):
    b = lambda i: np.polyfit(x[i], y[i], 1)[0]  # noqa: E731
    lo, hi = A.game_bootstrap(b, games)
    same = sum(np.sign(b(games == g)) == np.sign(b(slice(None))) for g in np.unique(games))
    return dict(slope=round(float(b(slice(None))), 3), lo=lo, hi=hi, games_same_sign=int(same), chances=len(x))


def main():
    per, chances, n_cand = [], [], 0
    for m in A.moves():
        g = m.game.iloc[0]
        n_cand += len(m)
        m["pct"] = m.groupby(A.KEY).next_pts.rank(pct=True)
        cand, act = m[m.cand != "actual"], m[m.cand == "actual"].set_index(A.KEY)
        stop = m[m.cand == "stop"].set_index(A.KEY).next_pts
        grp = cand.groupby(A.KEY).next_pts
        r = pd.DataFrame(dict(pct=act.pct, took=act.next_pts - stop, left=grp.max() - act.next_pts,
                              spread=grp.max() - grp.min(), mover_id=act.mover_id)).reset_index().assign(game=g)
        per.append(r)
        sq = pd.DataFrame(D.SOURCE.shots(g)).groupby("chance_id").quality.max()
        for c in D.chances(g):
            rc = r[r.chance_id == c["chance_id"]]
            if len(rc):
                chances.append(dict(game=g, chance_id=c["chance_id"], period=c["period"], pts=c["pts"],
                                    sq=sq.get(c["chance_id"], np.nan)))
    d = pd.concat(per, ignore_index=True)
    w = pd.read_parquet(A.OUT / "when_rows.parquet", columns=["game"] + A.KEY + ["ball_dist", "rim_dist"])
    d = d.merge(w, on=["game"] + A.KEY, how="left")
    cell = (pd.cut(d.ball_dist, [0, 10, 15, 20, 25, 30, 40, 100]).astype(str) + "|"
            + pd.cut(d.rim_dist, [0, 8, 16, 22, 26, 100]).astype(str))
    d["pct_adj"] = d.pct - d.groupby(cell).pct.transform("mean") + d.pct.mean()
    ch = pd.DataFrame(chances).merge(d.groupby("chance_id")[["pct", "pct_adj"]].mean().reset_index(), on="chance_id")
    games = d.game.to_numpy()
    res = dict(games=int(d.game.nunique()), reads=int(d.groupby(["game", "chance_id", "t"]).ngroups),
               player_reads=len(d), moves_per_player_read=n_cand / len(d),
               spread_median=float(d.spread.median()), best_minus_real_median=float(d.left.median()),
               best_minus_real_median_ci=A.game_bootstrap(lambda i: np.median(d.left.to_numpy()[i]), games),
               best_minus_real_mean=float(d.left.mean()), real_percentile_mean=float(d.pct.mean()),
               real_percentile_mean_ci=A.game_bootstrap(lambda i: d.pct.to_numpy()[i].mean(), games),
               real_percentile_by_game={g: round(float(v), 3) for g, v in d.groupby("game").pct.mean().items()},
               real_in_top_decile=float(np.mean(d.pct >= 0.9)), real_beats_stop=float(np.mean(d.took > 0)))
    # split-half reliability: periods 1-2 vs 3+
    d["half"] = (d.chance_id.map(ch.set_index("chance_id").period) > 2).astype(int)
    for col in ("pct", "pct_adj"):
        hh = d.groupby(["mover_id", "half"])[col].agg(["mean", "size"]).unstack()
        hh = hh[(hh["size"] >= 60).all(axis=1)]["mean"]
        res[f"split_half_r_{col}"] = float(hh[0].corr(hh[1]))
        res["split_half_players"] = len(hh)
    for y in ("pts", "sq"):
        cc = ch.dropna(subset=[y, "pct"])
        res[f"chance_{y}_on_percentile"] = slope(cc.pct.to_numpy(), cc[y].to_numpy(float), cc.game.to_numpy())
    A.record("summary", **res)
    print(f"summary: {res['reads']} reads, {res['player_reads']} player-reads, {res['moves_per_player_read']:.0f} moves "
          f"each; real move at percentile {res['real_percentile_mean']:.3f} {res['real_percentile_mean_ci']}; best - real "
          f"median {res['best_minus_real_median']:.3f}; spread median {res['spread_median']:.3f}; split-half r "
          f"{res['split_half_r_pct_adj']:.2f} ({res['games']} games)")


if __name__ == "__main__":
    main()
