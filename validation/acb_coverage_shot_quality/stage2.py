"""Stage 2: discount guard mass by how far out of position the guarding defender is.

    G_eff_k = sum_j P[j, k] * q[j, k]           (stage 1 P = who; stage 2 q = how well)

q families (sym, asym, beaten, time, cone) are described in README.md. The variant is picked on the receiver-choice
log-likelihood inside each LOGO training fold; the pick test uses the variant chosen most often, so pick outcomes
never touch the selection.

    ../../.venv/bin/python stage2.py      # after build.py and tests.py
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import GAMES, OUT, arrival, assign, ball, events, hoop_of, option_feats, players, state
from tests import boot, clogit_fit, clogit_nll, design

VARIANTS = ([("sym", s) for s in (4, 6, 8, 12)] + [("asym0", s) for s in (4, 6, 8, 12)] +
            [("asymhalf", s) for s in (4, 6, 8, 12)] + [("beaten", s) for s in (1, 3, 5)] +
            [("time", t) for t in (0.2, 0.4, 0.8)] +
            [(f"{fr}w{w}", L) for fr in ("cone1", "conesym") for w in ("05", "10") for L in (3, 6, 10)])
APEX = 2.0
RECV = {}
VN = [f"{a}_{b}".replace(".", "p") for a, b in VARIANTS]


def disp(O, D, mu, H):
    """behind, ahead, lateral (5 def x 5 off) and depth of defender beyond the attacker on the hoop axis."""
    u = H - O
    u = u / np.linalg.norm(u, axis=1, keepdims=True)                  # (5 off, 2)
    r = D[:, None] - mu[None]                                         # (5 def, 5 off, 2)
    along = (r * u[None]).sum(-1)
    lat = np.abs(r[..., 0] * u[None, :, 1] - r[..., 1] * u[None, :, 0])
    rO = D[:, None] - O[None]
    beyond = -(rO * u[None]).sum(-1)                                  # >0: defender farther from hoop than attacker
    latO = np.abs(rO[..., 0] * u[None, :, 1] - rO[..., 1] * u[None, :, 0])
    return np.maximum(0, -along), np.maximum(0, along), lat, beyond, latO


def qmats(O, D, V, mu, H):
    b, a, l, bey, latO = disp(O, D, mu, H)
    d2 = ((D[:, None] - mu[None]) ** 2).sum(-1)
    d2_mu = d2
    T = arrival(D, V, mu)
    out = {}
    for fam, s in VARIANTS:
        if fam == "sym":
            q = np.exp(-d2 / (2 * s * s))
        elif fam.startswith("asym"):
            w = 0.0 if fam == "asym0" else 0.5
            q = np.exp(-(b ** 2 + l ** 2 + w * a ** 2) / (2 * s * s))
        elif fam == "beaten":
            q = (bey < s).astype(float)
        elif fam.startswith("cone"):
            w = int(fam[-2:]) / 10
            dep = bey + APEX
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                cone = np.minimum(1, (s / np.maximum(dep, 1e-6)) * np.exp(-0.5 * (latO / (w * np.maximum(dep, 1e-6))) ** 2))
            front = 1.0 if fam.startswith("cone1") else np.exp(-d2_mu / 72)
            q = np.where(dep > 0, cone, front)
        else:
            q = np.exp(-np.maximum(0, T - 0.3) / s)
        out[f"{fam}_{s}".replace(".", "p")] = q
    return out, np.sqrt(d2)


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
            Q, _ = qmats(O, D, V, mu, H)
            for r in option_feats(O, D, off.index(p["passerId"]), H):
                k = r.pop("k")
                out.append(dict(key=p["id"], game_id=g, chosen=int(off[k] == p["receiverId"]), **r, G=P[:, k].sum(),
                                **{f"Ge_{n}": (P[:, k] * Q[n][:, k]).sum() for n in VN}))
    d = pd.DataFrame(out)
    return d[d.groupby("key").key.transform("size") == 4].sort_values("key").reset_index(drop=True)


def receiver(d):
    games = d.game_id.to_numpy()[::4]
    y = d.chosen.to_numpy(float).reshape(-1, 4)
    print(f"=== receiver choice, {len(games)} passes (sanity: same sample as tests.py A)")
    X0 = design(d, ["base", "cdd", "G"])
    Xs = {n: design(d, ["base", "cdd", "G"], f"Ge_{n}") for n in VN}
    Xboth = {n: np.concatenate([X0, design(d, ["G"], f"Ge_{n}")], 2) for n in VN}
    ll0, lle, llb, picks = np.empty(len(games)), np.empty(len(games)), np.empty(len(games)), []
    insample = {n: 0.0 for n in VN}
    for g in GAMES:
        te = games == g
        ll0[te] = clogit_nll(clogit_fit(X0[~te], y[~te]), X0[te], y[te])
        fit_ll = {n: clogit_nll(clogit_fit(Xs[n][~te], y[~te]), Xs[n][~te], y[~te]).sum() for n in VN}
        best = min(fit_ll, key=fit_ll.get)
        picks.append(best)
        for n in VN:
            insample[n] += fit_ll[n] / 10
        lle[te] = clogit_nll(clogit_fit(Xs[best][~te], y[~te]), Xs[best][te], y[te])
        llb[te] = clogit_nll(clogit_fit(Xboth[best][~te], y[~te]), Xboth[best][te], y[te])
    print("variant chosen per fold:", picks)
    print("mean train-fold NLL per pass by variant (lower better):")
    print("   " + "  ".join(f"{n} {v / (len(games) * 0.9):.4f}" for n, v in sorted(insample.items(), key=lambda x: x[1])[:10]))
    best_cone = min((n for n in VN if n.startswith("cone")), key=insample.get)
    llc = np.empty(len(games))
    for g in GAMES:
        te = games == g
        cands = [n for n in VN if n.startswith("cone")]
        b_ = min(cands, key=lambda n: clogit_nll(clogit_fit(Xs[n][~te], y[~te]), Xs[n][~te], y[~te]).sum())
        llc[te] = clogit_nll(clogit_fit(Xs[b_][~te], y[~te]), Xs[b_][te], y[te])
    print(f"  cone family only (selected in-fold; most common {best_cone}): +CDD+G_cone {llc.mean():.4f}")
    for lab, gain in (("G -> G_cone", ll0 - llc), ("G_eff(best) -> G_cone", None)):
        if gain is None:
            continue
        lo, hi = boot(gain, games)
        print(f"  {lab:15s} gain {gain.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  games better "
              f"{sum(gain[games == g].mean() > 0 for g in GAMES)}/10")
    RECV["cone"], RECV["best_cone"] = llc, best_cone
    print(f"  +CDD+G      {ll0.mean():.4f}\n  +CDD+G_eff  {lle.mean():.4f}\n  +CDD+G+G_eff {llb.mean():.4f}")
    for lab, gain in (("G -> G_eff", ll0 - lle), ("G -> G + G_eff", ll0 - llb)):
        lo, hi = boot(gain, games)
        print(f"  {lab:15s} gain {gain.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  games better "
              f"{sum(gain[games == g].mean() > 0 for g in GAMES)}/10")
    gain = lle - RECV["cone"]
    lo, hi = boot(gain, games)
    print(f"  G_eff(all variants) -> G_cone gain {gain.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  games better "
          f"{sum(gain[games == g].mean() > 0 for g in GAMES)}/10")
    return max(set(picks), key=picks.count), RECV["best_cone"]


def picks(best, cone):
    R = {r["pick_id"]: r for r in pd.read_pickle(OUT / "pick_timelines.pkl")}
    F = pd.read_parquet(OUT / "pick_features.parquet")
    rows = []
    for x in F.itertuples():
        r = R[x.pick_id]
        g = r["game_id"]
        PL, B = players(g), ball(g)
        H = hoop_of(g, events(g) and next(c for c in events(g)["chances"] if c["id"] == r["chance_id"])["possessionId"])
        for tag, tt in (("res", x.t_res), ("1s", 1.0)):
            e = min(r["tl"], key=lambda y: abs(y["t"] - tt))
            st = state(g, r["off"], r["dfn"], e["frame"], PL, B)
            if st is None:
                break
            O, D, V, Bxy = st
            P, mu = assign(g, O, D, Bxy, H)
            Q, dist = qmats(O, D, V, mu, H)
            Ge = (P * Q[best]).sum(0)
            Gc = (P * Q[cone]).sum(0)
            ob = [k for k in range(5) if k != e["holder"]]
            rows.append(dict(pick_id=x.pick_id, tag=tag, hole_eff=np.maximum(0, 1 - Ge)[ob].sum(),
                             hole_cone=np.maximum(0, 1 - Gc)[ob].sum(),
                             hole2=np.maximum(0, 1 - P.sum(0))[ob].sum(),
                             displace=float((P * np.maximum(0, dist - 4)).sum()),
                             Hres=float(-(P * np.log(np.clip(P, 1e-12, 1))).sum(1).mean())))
    S = pd.DataFrame(rows).pivot(index="pick_id", columns="tag")
    S.columns = [f"{a}_{b}" for a, b in S.columns]
    d = F.merge(S, left_on="pick_id", right_index=True)
    d.to_parquet(OUT / "pick_stage2.parquet")
    print(f"\n=== picks, n={len(d)}, stage-2 variant {best}, cone variant {cone} (chosen on passes only)")
    print(d[["hole", "hole_eff_res", "displace_res", "hole_eff_1s", "displace_1s"]].describe().round(3).T[["mean", "25%", "50%", "75%"]].to_string())
    print("spearman:", d[["hole", "hole_eff_res", "displace_res", "H_res", "late", "rec_team"]].corr("spearman").round(2).to_string(), sep="\n")
    games = d.game_id.to_numpy()

    def run(y, feats):
        f1 = f"{y} ~ C(cov)" + "".join(f" + {f}" for f in feats)
        m = smf.ols(f1, d).fit(cov_type="cluster", cov_kwds={"groups": d.game_id})
        e0, e1 = np.empty(len(d)), np.empty(len(d))
        for g in GAMES:
            te = games == g
            e0[te] = (d[y][te] - smf.ols(f"{y} ~ C(cov)", d[~te]).fit().predict(d[te])) ** 2
            e1[te] = (d[y][te] - smf.ols(f1, d[~te]).fit().predict(d[te])) ** 2
        gain = e0 - e1
        lo, hi = boot(gain, games)
        co = ", ".join(f"{f} {m.params[f]:+.3f} (t {m.tvalues[f]:+.1f})" for f in feats)
        print(f"   {'+'.join(feats):34s} OOF x1000 {1000 * gain.mean():+.2f} [{1000 * lo:+.2f},{1000 * hi:+.2f}] "
              f"{sum(gain[games == g].mean() > 0 for g in GAMES)}/10 | {co}")

    for y in ("pts", "xpts"):
        print(f"\n  outcome {y} (cluster-by-game t; OOF MSE gain vs coverage-only)")
        for feats in (["hole"], ["hole_eff_res"], ["hole_cone_res"], ["hole_cone_res", "rec_team"], ["displace_res"], ["hole", "displace_res"], ["hole_eff_res", "H_res"],
                      ["hole_eff_1s"], ["displace_1s"], ["rec_team"], ["hole_eff_res", "rec_team"]):
            run(y, feats)
    lowH = d.H_res <= d.H_res.median()
    out_ = d.displace_res >= d.displace_res.median()
    print("\n  2x2 entropy at resolution x displacement (pts | xPts | n):")
    for fl, fm in (("committed (low H)", lowH), ("confused (high H)", ~lowH)):
        print(f"   {fl:18s} " + "  ".join(f"{hl}: {d[fm & hm].pts.mean():.3f} | {d[fm & hm].xpts.mean():.3f} | {(fm & hm).sum()}"
                                          for hl, hm in (("in position", ~out_), ("out of position", out_))))
    return d


def leak_check(d):
    """For a censored pick the resolution frame is the last frame of the window, which can be the shot itself. The
    same coefficients on picks that resolve on their own at least 0.5 s before any shot."""
    R = {r["pick_id"]: r for r in pd.read_pickle(OUT / "pick_timelines.pkl")}
    t_shot = d.pick_id.map(lambda i: np.inf if R[i]["shot_frame"] is None else (R[i]["shot_frame"] - R[i]["f0"]) / 25)
    s = d[~d.censored.astype(bool) & (t_shot - d.t_res >= 0.5)]
    print(f"\n=== leak check: uncensored picks that resolve >= 0.5 s before any shot, n={len(s)}")
    for f in ("hole", "hole_eff_res", "rec_team"):
        m = smf.ols(f"pts ~ C(cov) + {f}", s).fit(cov_type="cluster", cov_kwds={"groups": s.game_id})
        print(f"   pts ~ {f:13s} {m.params[f]:+.3f} (t {m.tvalues[f]:+.1f})")
    low, out_ = s.H_res <= s.H_res.median(), s.displace_res >= s.displace_res.median()
    print(f"   committed (low H): in position {s[low & ~out_].pts.mean():.3f}, out of position {s[low & out_].pts.mean():.3f}")


if __name__ == "__main__":
    dp = pass_rows()
    dp.to_parquet(OUT / "pass_rows_stage2.parquet")
    leak_check(picks(*receiver(dp)))
