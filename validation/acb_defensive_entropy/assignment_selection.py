"""Shot selection at the catch: does the catcher's guard mass / primary-defender entropy predict
'this touch ends in a shot' beyond location + CDD? (touches that start with a completed frontcourt pass)

Also a 'quick shot' label: shot within 1.0 s of the catch (catch-and-shoot decision).
LOGO logistic, game-bootstrap CI on per-touch log-loss gain.
"""
import warnings

import numpy as np
import pandas as pd
from assignment_tests import att_feats, frame_at
from common import GAMES, OUT, events, hoop_of, players
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

warnings.filterwarnings("ignore")
SHOT = {"FGX", "FGM", "FGX3", "FGM3", "FOU_S", "BLK"}

rows = []
for g in GAMES:
    ev = events(g)
    PL = players(g)
    passes = {(p["receiverId"], p["endFrame"]) for p in ev["passes"] if p["complete"] and not p["inbounds"]}
    shots = {}
    for s in ev["shots"]:
        shots.setdefault(s.get("touchId"), s)
    for t in ev["touches"]:
        if (t["playerId"], t["startFrame"]) not in passes:
            continue
        r = frame_at(g, t["startFrame"] + 2, tol=6)
        if r is None or t["playerId"] not in r.off or r.chance_id != t["chanceId"]:
            continue
        f = att_feats(r, r.off.index(t["playerId"]), PL)
        H = hoop_of(g, t["possessionId"])
        rd = np.linalg.norm(f["xy"] - H)
        if rd > 30:
            continue
        s = shots.get(t["id"])
        rows.append(dict(game_id=g, touch=t["id"], shot=int(bool(SHOT & set(t["outcomes"])) or s is not None),
                         quick=int(s is not None and (s["startFrame"] - t["startFrame"]) <= 25),
                         rim_dist=rd, three=int(rd >= 22.15 or abs(f["xy"][1]) >= 21.65),
                         cdd=min(f["cdd"], 20), G=min(f["G"], 2.5), Hprim=f["Hprim"]))
d = pd.DataFrame(rows)
print(f"n={len(d)} catches; shot rate {d.shot.mean():.3f}, quick shot {d.quick.mean():.3f}")
print(d[["cdd", "G", "Hprim"]].corr().round(2))


def model(cols):
    spl = [c for c in cols if c != "three"]
    ct = ColumnTransformer([("s", SplineTransformer(n_knots=4, degree=3), spl)] +
                           ([("p", "passthrough", ["three"])] if "three" in cols else []))
    return make_pipeline(ct, StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))


SETS = {"loc": ["rim_dist", "three"], "+CDD": ["rim_dist", "three", "cdd"], "+G,H": ["rim_dist", "three", "G", "Hprim"],
        "+CDD+G,H": ["rim_dist", "three", "cdd", "G", "Hprim"]}
rng = np.random.default_rng(0)
gid = d.game_id.to_numpy()
for lab in ("shot", "quick"):
    y = d[lab].to_numpy()
    oof = {}
    for name, cols in SETS.items():
        p = np.zeros(len(d))
        for g in GAMES:
            tr, te = gid != g, gid == g
            p[te] = model(cols).fit(d.loc[tr, cols], y[tr]).predict_proba(d.loc[te, cols])[:, 1]
        oof[name] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    print(f"\n{lab}: " + "  ".join(f"{k} {v.mean():.4f}" for k, v in oof.items()))
    for a, b in [("loc", "+CDD"), ("loc", "+G,H"), ("+CDD", "+CDD+G,H"), ("+G,H", "+CDD+G,H")]:
        gain = oof[a] - oof[b]
        bs = [np.concatenate([gain[gid == x] for x in rng.choice(GAMES, 10)]).mean() for _ in range(2000)]
        print(f"   {a:>5s} -> {b:<9s} gain {gain.mean():+.4f} [{np.percentile(bs, 2.5):+.4f},{np.percentile(bs, 97.5):+.4f}] "
              f"games better {sum(gain[gid == x].mean() > 0 for x in GAMES)}/10")
d.to_parquet(OUT / "selection_catch.parquet")
