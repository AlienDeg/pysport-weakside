"""Does averaging a receiver's look over where he would catch the ball beat his look where he stands?

For every completed frontcourt pass, with the defense frozen at the moment the pass leaves and models that never
saw the game:
    spot       the receiver's look where he stands
    ev         his look averaged over the catch-location density
    realized   the look he really had: mean over the first five frames after the catch, real defense

    python -m analysis.pass_check     ->  results.json
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from model import data as D
from model import features as F
from model import look_value, pass_value

from . import common as A


def state(g, fr, c):
    """Everyone at one frame in the attack frame: O, Df dicts of xy, v, speed, accel. None if not a tracked 5 v 5."""
    K = D.kinematics(g)
    if len(c["off"]) != 5 or len(c["dfn"]) != 5 or any(p not in K for p in c["off"] + c["dfn"]):
        return None
    if not 2 * D.VEL <= fr < len(K[c["off"][0]]["xy"]):
        return None
    O, Df = (dict(xy=np.stack([K[p]["xy"][fr] for p in ids]) * c["sign"],
                  v=np.stack([K[p]["v"][fr] for p in ids]) * c["sign"],
                  speed=np.array([K[p]["speed"][fr] for p in ids]),
                  accel=np.array([K[p]["accel"][fr] for p in ids])) for ids in (c["off"], c["dfn"]))
    return None if any(np.isnan(P[k]).any() for P in (O, Df) for k in ("xy", "v", "accel")) else (O, Df)


def look_at(g, S, k, spots, fr):
    """P(make) if attacker k held the ball at each of spots (n, 2), everyone else where they are."""
    (O, Df), n = S, len(spots)
    period, shot_clock = D.clocks(g)
    rest = [j for j in range(5) if j != k]
    rep = lambda P, idx: {q: np.broadcast_to(v[idx], (n, *v[idx].shape)) for q, v in P.items()}  # noqa: E731
    car = dict(xy=np.asarray(spots, float), v=np.broadcast_to(O["v"][k], (n, 2)), speed=np.full(n, O["speed"][k]),
               accel=np.full(n, O["accel"][k]))
    return look_value.make_prob(g, car, rep(O, rest), rep(Df, list(range(5))), shot_clock[fr], min(period[fr], 5))


def _game(g):
    chance, pm, rows = D.chance_index(g), pass_value.load(g), []
    for p in D.SOURCE.passes(g):
        c = chance.get(p["chance_id"])
        if c is None or p["receiver_id"] == p["passer_id"]:
            continue
        t0, t1 = int(p["start"]), int(p["end"])
        S, S1 = state(g, t0, c), state(g, t1, c)
        if S is None or S1 is None or p["passer_id"] not in c["off"] or p["receiver_id"] not in c["off"]:
            continue
        a, r = c["off"].index(p["passer_id"]), c["off"].index(p["receiver_id"])
        catch = S1[0]["xy"][r]
        if S[0]["xy"][a][0] <= 0 or catch[0] <= 0:                       # frontcourt only
            continue
        opts = pd.DataFrame(pass_value.option_rows({q: S[0][q] for q in ("xy", "v", "speed")}, S[1]["xy"], a))
        h = pm.catch_grids(opts[opts.k == r])[0].ravel()
        real = [look_at(g, Sf, r, Sf[0]["xy"][r][None], f)[0]
                for f in range(t1, t1 + 5) if (Sf := state(g, f, c)) is not None]
        if h.sum() < 0.5 or not real:
            continue
        rows.append(dict(game=g, pass_id=p["id"], ev=float(h @ look_at(g, S, r, pass_value.CELLS, t0)),
                         spot=float(look_at(g, S, r, S[0]["xy"][r][None], t0)[0]),
                         at_catch=float(look_at(g, S, r, catch[None], t0)[0]), realized=float(np.mean(real))))
    return rows


def example(g="184439", frame=69347):
    """The pass in the write-up: every option's pass probability and expected look when the pass leaves."""
    names, c0 = D.rosters(g)[0], D.chance_index(g)
    p = next(p for p in D.SOURCE.passes(g) if int(p["start"]) == frame)
    c = c0[p["chance_id"]]
    S, a = state(g, frame, c), c["off"].index(p["passer_id"])
    opts = pd.DataFrame(pass_value.option_rows({q: S[0][q] for q in ("xy", "v", "speed")}, S[1]["xy"], a))
    pm = pass_value.load(g)
    pi, H = pm.probs(opts)[0], pm.catch_grids(opts).reshape(4, -1)
    value = np.where(F.is_three(pass_value.CELLS[:, 0], pass_value.CELLS[:, 1]), 3, 2)
    look = np.array([H[j] @ (look_at(g, S, k, pass_value.CELLS, frame) * value) for j, k in enumerate(opts.k)])
    out = {names.get(c["off"][k], str(c["off"][k])): dict(
        pass_probability=round(float(pi[j]), 2), look_points=round(float(look[j]), 2),
        rim_distance_ft=round(float(opts.rim_dist[j]), 1), received=bool(c["off"][k] == p["receiver_id"]))
        for j, k in enumerate(opts.k)}
    A.record("pass_example", game=g, frame=frame, options=out, pass_value=round(float(pi @ look), 2))
    return out


def main():
    d = pd.DataFrame([r for rr in Parallel(n_jobs=3)(delayed(_game)(g) for g in D.GAMES) for r in rr])
    d.to_parquet(A.OUT / "pass_check.parquet", index=False)
    games, y = d.game.to_numpy(), d.realized.to_numpy()
    res = dict(games=int(d.game.nunique()), passes=len(d))
    for k in ("spot", "ev", "at_catch"):
        x = d[k].to_numpy()
        res[f"corr_{k}_realized"] = float(np.corrcoef(x, y)[0, 1])
        res[f"corr_{k}_realized_ci"] = A.game_bootstrap(lambda i: np.corrcoef(x[i], y[i])[0, 1], games)
    delta = (d.ev - d.realized) ** 2 - (d.spot - d.realized) ** 2
    res["games_ev_closer_than_spot"] = int((delta.groupby(d.game).mean() < 0).sum())
    A.record("pass_check", **res)
    print(f"pass check: look over the catch spots vs the look he really had r = {res['corr_ev_realized']:.2f} "
          f"{res['corr_ev_realized_ci']} (where he stood: {res['corr_spot_realized']:.2f}); closer in "
          f"{res['games_ev_closer_than_spot']} of {res['games']} games ({res['passes']} passes)")
    example()


if __name__ == "__main__":
    main()
