"""Build (1) pass rows for the receiver-choice test and (2) per-pick timelines + resolution features.

Pass rows: every completed non-inbound frontcourt 5v5 pass, state at the pass start. Per off-ball
option: base features, CDD, G (plain), G_null(c) for c in C_GRID, and lateness / arrival terms:
  T_open   = min_j T[j, k]        time until anyone reaches k's guarding point
  T_assign = T[j*, k]             time for k's primary (argmax) defender to get there
Pick timelines: every non-handoff 5v5 pick, frames -1.0 s .. +3.0 s around the pick (every 2 frames,
cut at the chance end). Per frame: team entropy (mean defender H), G, G_null, T, holder.

    ../../.venv/bin/python build.py
"""
import numpy as np
import pandas as pd
from common import C_GRID, GAMES, OUT, arrival, assign, ball, entropy, events, holder, hoop_of, option_feats, players, state
from scipy.optimize import linear_sum_assignment

PRE, POST, STEP = 25, 75, 2


def pass_rows():
    out = []
    for g in GAMES:
        ev, PL, B = events(g), players(g), ball(g)
        ch = {c["id"]: c for c in ev["chances"]}
        for p in ev["passes"]:
            c = ch.get(p["chanceId"])
            if p["inbounds"] or p["backcourt"] or not p["complete"] or c is None or c.get("frontcourtFrame") is None:
                continue
            off, dfn, f = c["offPlayerIds"], c["defPlayerIds"], p["startFrame"]
            if len(off) != 5 or len(dfn) != 5 or f < c["frontcourtFrame"] or p["passerId"] not in off \
                    or p["receiverId"] not in off or p["receiverId"] == p["passerId"]:
                continue
            st = state(g, off, dfn, f, PL, B)
            if st is None:
                continue
            O, D, V, Bxy = st
            H = hoop_of(g, p["possessionId"])
            P, mu = assign(g, O, D, Bxy, H)
            T = arrival(D, V, mu)
            Gn = {c_: assign(g, O, D, Bxy, H, c_)[0].sum(0) for c_ in C_GRID}
            for r in option_feats(O, D, off.index(p["passerId"]), H):
                k = r.pop("k")
                j = P[:, k].argmax()
                out.append(dict(key=p["id"], game_id=g, chosen=int(off[k] == p["receiverId"]), **r,
                                G=P[:, k].sum(), T_open=T[:, k].min(), T_assign=T[j, k],
                                Hprim=entropy(P[j]), **{f"Gn{c_}": Gn[c_][k] for c_ in C_GRID}))
    d = pd.DataFrame(out)
    return d[d.groupby("key").key.transform("size") == 4].sort_values(["key"]).reset_index(drop=True)


def pick_timelines():
    rows = []
    for g in GAMES:
        ev, PL, B = events(g), players(g), ball(g)
        ch = {c["id"]: c for c in ev["chances"]}
        shots = {}
        for s in ev["shots"]:
            shots.setdefault(s["chanceId"], []).append(s)
        passes = {}
        for p in ev["passes"]:
            passes.setdefault(p["chanceId"], []).append(p)
        for k in ev["picks"]:
            c = ch.get(k["chanceId"])
            if c is None or k["handoffPick"] or len(c["offPlayerIds"]) != 5 or len(c["defPlayerIds"]) != 5 \
                    or c.get("frontcourtFrame") is None or k["frame"] < c["frontcourtFrame"]:
                continue
            off, dfn, f0 = c["offPlayerIds"], c["defPlayerIds"], k["frame"]
            if k["ballhandlerId"] not in off or k["screenerId"] not in off:
                continue
            H = hoop_of(g, c["possessionId"])
            tl, h = [], None
            for f in range(max(f0 - PRE, c["frontcourtFrame"]), min(f0 + POST, c["endFrame"]) + 1, STEP):
                st = state(g, off, dfn, f, PL, B)
                if st is None:
                    continue
                O, D, V, Bxy = st
                h = holder(O, Bxy, h)
                P, mu = assign(g, O, D, Bxy, H)
                dist = np.linalg.norm(D[:, None] - mu[None], axis=-1)
                ri, ci = linear_sum_assignment(dist)
                tl.append(dict(t=(f - f0) / 25, frame=f, holder=h, P=P, G=P.sum(0), Hteam=entropy(P).mean(),
                               Hdef=entropy(P), T=arrival(D, V, mu), dist=dist, match=ci[np.argsort(ri)],
                               Gn={c_: assign(g, O, D, Bxy, H, c_)[0].sum(0) for c_ in C_GRID}, O=O, D=D, H=H))
            if len(tl) < 20 or tl[0]["t"] > -0.4 or tl[-1]["t"] < 0.8:
                continue
            sh = [s for s in shots.get(c["id"], []) if s["startFrame"] >= f0]
            s0 = min(sh, key=lambda s: s["startFrame"]) if sh else None
            nxt = [p for p in passes.get(c["id"], []) if p["startFrame"] >= f0 and p["complete"]]
            rows.append(dict(game_id=g, pick_id=k["id"], chance_id=c["id"], f0=f0, off=off, dfn=dfn,
                             bh=off.index(k["ballhandlerId"]), scr=off.index(k["screenerId"]),
                             bhd=dfn.index(k["ballhandlerDefId"]) if k["ballhandlerDefId"] in dfn else -1,
                             scd=dfn.index(k["screenerDefId"]) if k["screenerDefId"] in dfn else -1,
                             cov=k["scrDefType"], bhr_cov=k["bhrDefType"], pts=c["ptsScored"],
                             chance_end=c["endFrame"], outcome=c["outcome"],
                             shot_frame=s0["startFrame"] if s0 else None, shooter=off.index(s0["shooterId"]) if s0 and s0["shooterId"] in off else -1,
                             shot_q=s0["shotQuality"] if s0 else None, shot_three=s0["three"] if s0 else None,
                             passes=[(p["startFrame"], off.index(p["receiverId"]) if p["receiverId"] in off else -1) for p in nxt],
                             tl=tl))
        print(g, len(rows))
    return rows


if __name__ == "__main__":
    d = pass_rows()
    print("pass sets", d.key.nunique())
    d.to_parquet(OUT / "pass_rows.parquet")
    pd.to_pickle(pick_timelines(), OUT / "pick_timelines.pkl")
