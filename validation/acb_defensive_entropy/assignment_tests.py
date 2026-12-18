"""Does soft assignment (guard mass G, defender entropy) add over closest-defender distance (CDD)?

Receiver choice: conditional logit over the 4 teammates at SkillCorner pass starts (lags 0 / 0.2 /
0.5 s): base (pass dist, rim dist, three, lane gap) -> +CDD, +G, +both. LOGO OOF with game bootstrap.
"""
import warnings

import numpy as np
import pandas as pd
from common import GAMES, OUT, events, hoop_of, players
from patsy import dmatrix
from scipy import optimize, stats

warnings.filterwarnings("ignore")
A = pd.read_pickle(OUT / "assignment_frames.pkl")
AF = {(r.game_id, r.frame): r for r in A.itertuples()}
AFR = {g: np.sort(A.loc[A.game_id == g, "frame"].to_numpy()) for g in GAMES}


def frame_at(g, f, tol=10):
    fr = AFR[g]
    i = np.searchsorted(fr, f, side="right") - 1
    if i < 0 or f - fr[i] > tol:
        return None
    return AF[(g, fr[i])]


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def att_feats(r, k, PL):
    """Guard mass, primary-defender entropy and CDD for attacker index k in assignment row r."""
    P = np.array(r.P).reshape(5, 5)
    j = P[:, k].argmax()
    O = PL[r.off[k]][r.frame]
    D = np.stack([PL[d][r.frame] for d in r.dfn])
    return dict(G=P[:, k].sum(), Hprim=r.Hdef[j], pmax=P[:, k].max(),
                cdd=np.linalg.norm(D - O, axis=1).min(), xy=O, D=D)


# ---------------------------------------------------------------- receiver choice
def receiver_rows():
    out = []
    for g in GAMES:
        ev = events(g)
        PL = players(g)
        ch = {c["id"]: c for c in ev["chances"]}
        for p in ev["passes"]:
            if p["inbounds"] or p["backcourt"] or p["chanceId"] not in ch:
                continue
            for lag in (0, 5, 12):
                r = frame_at(g, p["startFrame"] - lag)
                if r is None or r.chance_id != p["chanceId"] or p["passerId"] not in r.off \
                        or p["receiverId"] not in r.off or p["receiverId"] == p["passerId"]:
                    continue
                H = hoop_of(g, p["possessionId"])
                c = PL[p["passerId"]][r.frame]
                for k, m in enumerate(r.off):
                    if m == p["passerId"]:
                        continue
                    f = att_feats(r, k, PL)
                    rd = np.linalg.norm(f["xy"] - H)
                    out.append(dict(key=f"{p['id']}_{lag}", game_id=g, lag=lag, mate=m,
                                    chosen=int(m == p["receiverId"]), pass_dist=np.linalg.norm(f["xy"] - c),
                                    rim_dist=rd, three=int(rd >= 22.15 or abs(f["xy"][1]) >= 21.65),
                                    lane=seg_dist(f["D"], c, f["xy"]).min(), cdd=f["cdd"], G=f["G"],
                                    Hprim=f["Hprim"]))
    d = pd.DataFrame(out)
    return d[d.groupby("key").key.transform("size") == 4].sort_values(["key", "mate"]).reset_index(drop=True)


def clogit_nll(b, X, y):
    u = X @ b
    u = u - u.max(1, keepdims=True)
    return -((u - np.log(np.exp(u).sum(1, keepdims=True))) * y).sum(1)


def clogit_fit(X, y):
    return optimize.minimize(lambda b: clogit_nll(b, X, y).sum(), np.zeros(X.shape[2]), method="BFGS").x


def design(d, terms):
    parts = []
    for t in terms:
        parts.append(dmatrix({
            "base": "cr(pass_dist, df=3) + cr(rim_dist, df=3) + three + cr(lane, df=3) - 1",
            "cdd": "cr(np.minimum(cdd, 20), df=3) - 1",
            "G": "cr(np.minimum(G, 2), df=3) - 1",
            "H": "cr(Hprim, df=3) - 1"}[t], d))
    X = np.column_stack(parts)
    X = X - X.reshape(-1, 4, X.shape[1]).mean(1).repeat(4, 0)
    return X[:, X.std(0) > 1e-9]


def boot(v, games, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(games)
    idx = {g: np.where(games == g)[0] for g in ug}
    b = [np.concatenate([idx[g] for g in rng.choice(ug, len(ug))]) for _ in range(n)]
    return np.percentile([v[i].mean() for i in b], [2.5, 97.5])


def receiver_choice():
    d = receiver_rows()
    print(f"\n=== receiver choice: {d.key.nunique()} pass-lag sets")
    MODELS = {"base": ["base"], "+CDD": ["base", "cdd"], "+G": ["base", "G"], "+CDD+G": ["base", "cdd", "G"],
              "+CDD+G+H": ["base", "cdd", "G", "H"]}
    for lag in (0, 5, 12):
        s = d[d.lag == lag].reset_index(drop=True)
        y = s.chosen.to_numpy(float).reshape(-1, 4)
        games = s.game_id.to_numpy()[::4]
        oof, llf, k = {}, {}, {}
        for name, terms in MODELS.items():
            X = design(s, terms).reshape(-1, 4, design(s, terms).shape[1])
            b = clogit_fit(X, y)
            llf[name], k[name] = -clogit_nll(b, X, y).sum(), X.shape[2]
            ll = np.empty(len(games))
            for g in GAMES:
                te = games == g
                bb = clogit_fit(X[~te], y[~te])
                ll[te] = clogit_nll(bb, X[te], y[te])
            oof[name] = ll
        print(f"lag {lag / 25:.2f}s  n={len(games)}  OOF log-loss: " +
              "  ".join(f"{n} {v.mean():.4f}" for n, v in oof.items()))
        for a, bname in [("base", "+CDD"), ("base", "+G"), ("+CDD", "+CDD+G"), ("+G", "+CDD+G"), ("+CDD+G", "+CDD+G+H")]:
            gain = oof[a] - oof[bname]
            lo, hi = boot(gain, games)
            lr = 2 * (llf[bname] - llf[a])
            print(f"   {a:>8s} -> {bname:<9s} OOF gain {gain.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  "
                  f"LR {lr:6.1f} p={stats.chi2.sf(lr, k[bname] - k[a]):.1e}  "
                  f"games better {sum(gain[games == g].mean() > 0 for g in GAMES)}/10")
    return d


if __name__ == "__main__":
    rc = receiver_choice()
    rc.to_parquet(OUT / "receiver_options.parquet")
