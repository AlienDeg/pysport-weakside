"""Do players' individual best moves collide, and does choosing the four moves together fix it?

Each player's best move is scored with his teammates replaying the recording, so two players can be sent to the
same spot. Three plans for the four off-ball players at a read, each with the ghost defense reacting to all of it:
    all at once    everyone takes his individual best move
    together       greedy: the player with the most to gain picks first, the others are re-scored around him, and
                   no move may end within R_END of a planned end point or pass within R_PATH of a planned path
    real           what they did
Collisions (two players ending within R_END) are counted on every read from analysis.score; the plans are scored
on every 5th read.

    python -m analysis.coordination [--jobs 8]     ->  outputs/coord_{game}.parquet, results.json
                                                       (about as long as analysis.score)
"""
import argparse
import itertools
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from model import data as D  # noqa: E402
from tool import moves as M  # noqa: E402

from . import common as A  # noqa: E402

R_END, R_PATH = 5.0, 3.5          # ft; R_PATH is the 5th percentile of real players' closest approach to a teammate
EVERY = 5


def with_paths(c, t, plan):
    """Copy of chance c where the planned players follow their 1.2 s path from t, then stay at its end."""
    O = c["O"].copy()
    for j, path in plan.items():
        O[t:t + len(path), j] = path
        O[t + len(path):, j] = path[-1]
    return {**c, "O": O}


def _closest_pair(ends):
    return min(np.linalg.norm(a - b) for a, b in itertools.combinations(ends, 2))


def plans(g, c, t, a):
    """The three plans at one read: their pass values, and how close two planned end points get."""
    movers = [i for i in range(5) if i != a]
    solo = {i: M.score(g, c, t, a, i) for i in movers}                  # names, paths, value, look; last = real move
    real = float(next(iter(solo.values()))[2][-1])
    best = {i: int(np.argmax(v[:-1])) for i, (_, _, v, _) in solo.items()}
    gain = {i: float(solo[i][2][best[i]] - solo[i][2][-1]) for i in movers}
    # all at once: three on their best paths, then the last one's best move in that world
    last = movers[-1]
    cc = with_paths(c, t, {i: solo[i][1][best[i]] for i in movers if i != last})
    at_once = float(M.score(g, cc, t, a, last)[2][best[last]])
    # together
    plan, cc, remaining, scored, value, first = {}, c, list(movers), solo, real, None
    while remaining:
        pick = None
        for i in remaining:
            _, paths, v, _ = scored[i]
            ok = np.ones(len(v), bool)
            for pj in plan.values():
                ok &= np.linalg.norm(paths[:, -1] - pj[-1], axis=1) >= R_END
                ok &= np.linalg.norm(paths[:, D.STEP::D.STEP] - pj[None, D.STEP::D.STEP], axis=-1).min(1) >= R_PATH
            if not ok.any():
                ok[-1] = True                                           # nothing fits: he does what he did
            k = int(np.argmax(np.where(ok, v, -np.inf)))
            if pick is None or v[k] - v[-1] > pick[1]:
                pick = (i, float(v[k] - v[-1]), paths[k], float(v[k]))
        plan[pick[0]], value = pick[2], pick[3]
        first = pick[1] if first is None else first
        remaining.remove(pick[0])
        cc = with_paths(c, t, plan)
        scored = {i: M.score(g, cc, t, a, i) for i in remaining}
    return dict(chance_id=c["chance_id"], t=t, real=real, at_once=at_once, together=value, best_single=first,
                solo_sum=sum(gain.values()), at_once_closest=_closest_pair([solo[i][1][best[i], -1] for i in movers]),
                together_closest=_closest_pair([p[-1] for p in plan.values()]))


def _chance(g, ci):
    c = D.chances(g)[ci]
    return [plans(g, c, t, a) for n, (t, a) in enumerate(M.reads(c)) if n % EVERY == 0]


def collisions():
    """Share of reads where two off-ball players end within R_END of each other: real moves vs individual bests."""
    real, best, games = [], [], []
    for m in A.moves():
        act = m[m.cand == "actual"]
        cand = m[m.cand != "actual"]
        top = cand.loc[cand.groupby(A.KEY).next_pts.idxmax()]
        for out, d in ((real, act), (best, top)):
            out += [_closest_pair(x[["dest_x", "dest_y"]].to_numpy()) < R_END
                    for _, x in d.groupby(["chance_id", "t"], sort=True)]
        games += [m.game.iloc[0]] * act.groupby(["chance_id", "t"]).ngroups
    return np.array(real), np.array(best), np.array(games)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    for g in D.GAMES:
        out = A.OUT / f"coord_{g}.parquet"
        if out.exists():
            continue
        t0 = time.time()
        res = Parallel(n_jobs=a.jobs, batch_size=1)(delayed(_chance)(g, ci) for ci in range(len(D.chances(g))))
        pd.DataFrame([r for rr in res for r in rr]).assign(game=g).to_parquet(out, index=False)
        print(f"{g}: {time.time() - t0:.0f} s", flush=True)
    d = pd.concat([pd.read_parquet(f) for f in sorted(A.OUT.glob("coord_*.parquet"))], ignore_index=True)
    real, best, games = collisions()
    gain = {k: d[k] - d.real for k in ("at_once", "together")}
    per_game = (d.together - d.at_once).groupby(d.game).mean()
    res = dict(games=int(d.game.nunique()), reads_for_collisions=len(real),
               reads_with_collision_real=float(real.mean()), reads_with_collision_individual_bests=float(best.mean()),
               reads_with_collision_individual_bests_ci=A.game_bootstrap(lambda i: best[i].mean(), games),
               reads_for_plans=len(d), all_at_once_mean=float(gain["at_once"].mean()),
               solo_gains_sum_mean=float(d.solo_sum.mean()), best_single_mover_mean=float(d.best_single.mean()),
               together_mean=float(gain["together"].mean()),
               together_mean_ci=A.game_bootstrap(lambda i: gain["together"].to_numpy()[i].mean(), d.game.to_numpy()),
               together_beats_all_at_once=float((d.together > d.at_once).mean()),
               games_together_beats_all_at_once=int((per_game > 0).sum()),
               all_at_once_below_best_single=float((gain["at_once"] < d.best_single).mean()),
               together_reads_with_collision=float((d.together_closest < R_END).mean()))
    A.record("coordination", **res)
    print(f"coordination: collisions {res['reads_with_collision_individual_bests']:.1%} for individual bests vs "
          f"{res['reads_with_collision_real']:.1%} real; all at once {res['all_at_once_mean']:+.2f}, solo gains "
          f"{res['solo_gains_sum_mean']:+.2f}, together {res['together_mean']:+.2f}, better in "
          f"{res['together_beats_all_at_once']:.0%} of reads and {res['games_together_beats_all_at_once']} of "
          f"{res['games']} games ({res['reads_for_plans']} reads)")


if __name__ == "__main__":
    main()
