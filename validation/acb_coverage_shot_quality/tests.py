"""Coverage tests. All held-out by game (LOGO), game-bootstrap CIs. Definitions are in README.md.

A. Receiver choice at the pass: does G_null (guarding-nobody softmax, c chosen inside each training fold) beat
   plain G on top of base + CDD? Do arrival terms (T_open, T_assign) add?
B. Pick resolution: hole, double commit, lateness and recovery at the resolution frame -> points in the chance and
   xPts of the first shot. OLS on each feature (+ coverage type), OOF MSE gain vs the coverage-only baseline.
C. Exploitation: after resolution, does the next completed pass go to the least-covered attacker?
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import C_GRID, GAMES, OUT, option_feats
from patsy import build_design_matrices, dmatrix
from scipy import optimize

rng = np.random.default_rng(0)


def boot(v, games, n=2000):
    ug = np.unique(games)
    idx = {g: np.where(games == g)[0] for g in ug}
    b = [np.concatenate([idx[g] for g in rng.choice(ug, len(ug))]) for _ in range(n)]
    return np.percentile([v[i].mean() for i in b], [2.5, 97.5])


# ------------------------------------------------------------------ conditional logit
def clogit_nll(b, X, y):
    u = X @ b
    u = u - u.max(1, keepdims=True)
    return -((u - np.log(np.exp(u).sum(1, keepdims=True))) * y).sum(1)


def clogit_fit(X, y):
    return optimize.minimize(lambda b: clogit_nll(b, X, y).sum(), np.zeros(X.shape[2]), method="BFGS").x


SPEC = {"base": "cr(pass_dist, df=3) + cr(rim_dist, df=3) + three + cr(lane, df=3) - 1",
        "cdd": "cr(np.minimum(cdd, 20), df=3) - 1",
        "G": "cr(np.minimum(G, 2), df=3) - 1",
        "T_open": "cr(np.minimum(T_open, 1.5), df=3) - 1",
        "T_assign": "cr(np.minimum(T_assign, 1.5), df=3) - 1"}


def design(d, terms, gcol="G"):
    parts = [dmatrix(SPEC[t].replace("G,", f"{gcol},") if t == "G" else SPEC[t], d) for t in terms]
    X = np.column_stack(parts)
    X = X - X.reshape(-1, 4, X.shape[1]).mean(1).repeat(4, 0)
    X = X[:, X.std(0) > 1e-9]
    return X.reshape(-1, 4, X.shape[1])


def oof(d, terms, gcol="G"):
    X, y = design(d, terms, gcol), d.chosen.to_numpy(float).reshape(-1, 4)
    games = d.game_id.to_numpy()[::4]
    ll = np.empty(len(games))
    for g in GAMES:
        te = games == g
        ll[te] = clogit_nll(clogit_fit(X[~te], y[~te]), X[te], y[te])
    return ll


def receiver():
    d = pd.read_parquet(OUT / "pass_rows.parquet")
    games = d.game_id.to_numpy()[::4]
    y = d.chosen.to_numpy(float).reshape(-1, 4)
    print(f"\n=== A. receiver choice at the pass: {len(games)} passes")
    res = {n: oof(d, t) for n, t in {"base": ["base"], "+CDD": ["base", "cdd"], "+CDD+G": ["base", "cdd", "G"],
                                      "+CDD+T_open": ["base", "cdd", "T_open"],
                                      "+CDD+G+T_assign": ["base", "cdd", "G", "T_assign"]}.items()}
    # G_null: c picked on the training games only (in-sample log-lik), then scored on the held-out game
    Xs = {c: design(d, ["base", "cdd", "G"], f"Gn{c}") for c in C_GRID}
    ll, picks = np.empty(len(games)), []
    for g in GAMES:
        te = games == g
        best = min(C_GRID, key=lambda c: clogit_nll(clogit_fit(Xs[c][~te], y[~te]), Xs[c][~te], y[~te]).sum())
        picks.append(best)
        ll[te] = clogit_nll(clogit_fit(Xs[best][~te], y[~te]), Xs[best][te], y[te])
    res["+CDD+G_null"] = ll
    for c in C_GRID:
        res[f"  (c={c} all folds)"] = oof(d, ["base", "cdd", "G"], f"Gn{c}")
    print("c chosen per fold:", picks)
    for n, v in res.items():
        print(f"  {n:22s} OOF log-loss {v.mean():.4f}")
    for a, b in [("+CDD", "+CDD+G"), ("+CDD", "+CDD+G_null"), ("+CDD+G", "+CDD+G_null"), ("+CDD", "+CDD+T_open"),
                 ("+CDD+G", "+CDD+G+T_assign")]:
        gain = res[a] - res[b]
        lo, hi = boot(gain, games)
        print(f"  {a:>8s} -> {b:<16s} gain {gain.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  "
              f"games better {sum(gain[games == g].mean() > 0 for g in GAMES)}/10")
    return d, int(np.bincount(picks).argmax())


# ------------------------------------------------------------------ B. picks
def pick_features(c_star, d_pass):
    R = pd.read_pickle(OUT / "pick_timelines.pkl")
    pre = [x["dist"][np.arange(5), x["match"]].max() for r in R for x in r["tl"] if x["t"] <= -0.4]
    RAD = float(np.percentile(pre, 75))
    # base receiver model (threat weights), fitted per held-out game on passes from the other games
    dm = dmatrix(SPEC["base"], d_pass)
    info = dm.design_info
    Xb = np.asarray(dm)
    Xb = (Xb - Xb.reshape(-1, 4, Xb.shape[1]).mean(1).repeat(4, 0)).reshape(-1, 4, Xb.shape[1])
    yb = d_pass.chosen.to_numpy(float).reshape(-1, 4)
    gp = d_pass.game_id.to_numpy()[::4]
    beta = {g: clogit_fit(Xb[gp != g], yb[gp != g]) for g in GAMES}
    out, timelines = [], {}
    for r in R:
        tl = r["tl"]
        t = np.array([x["t"] for x in tl]); H = np.array([x["Hteam"] for x in tl])
        pre_m = t <= -0.4
        if pre_m.sum() < 3:
            continue
        h_pre = H[pre_m].mean()
        win = (t >= 0) & (t <= 1.5)
        ip = np.where(win)[0][H[win].argmax()]
        peak = H[ip]
        thr = h_pre + 0.5 * (peak - h_pre)
        after = np.where((np.arange(len(t)) > ip) & (H <= thr))[0]
        cens = len(after) == 0
        ir = after[0] if not cens else len(t) - 1
        x = tl[ir]
        P, G, hidx = x["P"], x["G"], x["holder"]
        ob = [k for k in range(5) if k != hidx]
        gap = np.maximum(0, 1 - G)
        gapn = np.maximum(0, 1 - x["Gn"][c_star])
        # threat weights from the base receiver model at the resolution frame
        of = pd.DataFrame(option_feats(x["O"], x["D"], hidx, x["H"]))
        of = of.assign(pass_dist=of.pass_dist.clip(d_pass.pass_dist.min(), d_pass.pass_dist.max()),
                       rim_dist=of.rim_dist.clip(d_pass.rim_dist.min(), d_pass.rim_dist.max()),
                       lane=of.lane.clip(d_pass.lane.min(), d_pass.lane.max()))
        u = np.asarray(build_design_matrices([info], of)[0]) @ beta[r["game_id"]]
        w = np.exp(u - u.max()); w /= w.sum()
        prim = P.argmax(0)
        late = max(x["T"][prim[k], k] for k in ob)
        com = P.max(1) > 0.6
        tgt = P.argmax(1)
        double = any((com & (tgt == k)).sum() >= 2 for k in range(5))
        # realized recovery (worst paired distance) for the team and the two screen attackers
        md = np.array([y["dist"][np.arange(5), y["match"]].max() for y in tl])
        def att_d(y, k):
            j = int(np.where(y["match"] == k)[0][0])
            return y["dist"][j, k]
        ms = np.array([max(att_d(y, r["bh"]), att_d(y, r["scr"])) for y in tl])
        def rec(m):
            post = t >= 0
            out_ = np.where(post & (m > RAD))[0]
            if len(out_) == 0:
                return 0.0, False
            ok = np.where((np.arange(len(t)) > out_[0]) & (m <= RAD))[0]
            ok = [i for i in ok if i + 1 < len(t) and m[i + 1] <= RAD]
            return (t[ok[0]], False) if ok else (t[-1], True)
        rt, rtc = rec(md)
        rs, rsc = rec(ms)
        nxt = [k for fr, k in r["passes"] if fr >= x["frame"] and k >= 0]
        xp = (r["shot_q"] / 100 * (3 if r["shot_three"] else 2)) if r["shot_q"] is not None else 0.0
        out.append(dict(game_id=r["game_id"], pick_id=r["pick_id"], cov=r["cov"], pts=r["pts"], xpts=xp,
                        h_pre=h_pre, peak=peak, rise=peak - h_pre, t_peak=t[ip], t_res=t[ir],
                        half_life=t[ir] - t[ip], censored=cens, H_res=H[ir], hole=gap[ob].sum(),
                        hole_w=float((w * gap[ob]).sum()), hole_n=gapn[ob].sum(), double=int(double),
                        min_G=G[ob].min(), scr_G=G[r["scr"]], late=late,
                        T_team=float(np.max(x["T"][np.arange(5), x["match"]])),
                        rec_team=rt, rec_team_cens=rtc, rec_screen=rs, rec_screen_cens=rsc,
                        next_to=nxt[0] if nxt else -1, least=ob[int(np.argmin(G[ob]))],
                        next_hole=float(gap[nxt[0]]) if nxt else np.nan, mean_hole_ob=float(gap[ob].mean())))
        timelines[r["pick_id"]] = (t, H, md, ms)
    return pd.DataFrame(out), RAD, timelines


def ols_oof(d, y, feats):
    base = "C(cov)"
    f1 = f"{y} ~ {base}" + "".join(f" + {f}" for f in feats)
    games = d.game_id.to_numpy()
    e0, e1 = np.empty(len(d)), np.empty(len(d))
    for g in GAMES:
        te = games == g
        m0 = smf.ols(f"{y} ~ {base}", d[~te]).fit(); m1 = smf.ols(f1, d[~te]).fit()
        e0[te] = (d[y][te] - m0.predict(d[te])) ** 2
        e1[te] = (d[y][te] - m1.predict(d[te])) ** 2
    gain = e0 - e1
    lo, hi = boot(gain, games)
    full = smf.ols(f1, d).fit()
    return gain.mean(), lo, hi, sum(gain[games == g].mean() > 0 for g in GAMES), full


def picks(c_star, d_pass):
    d, RAD, tls = pick_features(c_star, d_pass)
    d.to_parquet(OUT / "pick_features.parquet")
    pd.to_pickle(tls, OUT / "pick_curves.pkl")
    print(f"\n=== B. pick resolution: {len(d)} picks, in-shape radius R = {RAD:.2f} ft, c* = {c_star}")
    print(d[["rise", "half_life", "H_res", "hole", "hole_w", "hole_n", "double", "late", "T_team", "rec_team",
             "rec_screen", "pts", "xpts"]].describe().round(3).T[["mean", "25%", "50%", "75%"]].to_string())
    print(f"censored: half-life {d.censored.mean():.2f}, rec_team {d.rec_team_cens.mean():.2f}, "
          f"rec_screen {d.rec_screen_cens.mean():.2f}")
    print("\ncorrelations:")
    print(d[["half_life", "H_res", "hole", "hole_w", "hole_n", "late", "rec_team", "rec_screen"]].corr(method="spearman").round(2).to_string())
    for y in ("xpts", "pts"):
        print(f"\n  outcome {y}: OOF MSE gain vs coverage-type baseline (x1000), game bootstrap")
        for feats in (["half_life"], ["H_res"], ["hole"], ["hole_w"], ["hole_n"], ["double"], ["late"], ["T_team"],
                      ["rec_team"], ["rec_screen"], ["half_life", "hole_w"], ["hole_w", "late"],
                      ["half_life", "H_res", "hole_w", "late", "rec_screen"]):
            g, lo, hi, nb, m = ols_oof(d, y, feats)
            co = ", ".join(f"{f} {m.params[f]:+.3f} (t {m.tvalues[f]:+.1f})" for f in feats)
            print(f"   {'+'.join(feats):40s} {1000 * g:+.2f} [{1000 * lo:+.2f},{1000 * hi:+.2f}] {nb}/10 | {co}")
    fast = d.half_life <= d.half_life.median()
    holey = d.hole_w >= d.hole_w.median()
    print("\n  2x2 fast/slow x hole (xPts | pts | n):")
    for fl, fm in (("fast", fast), ("slow", ~fast)):
        print("   " + fl + "  " + "  ".join(f"{hl}: {d[fm & hm].xpts.mean():.3f} | {d[fm & hm].pts.mean():.3f} | {(fm & hm).sum()}"
                                          for hl, hm in (("covered", ~holey), ("hole", holey))))
    lowH = d.H_res <= d.H_res.median()
    lt = d.late >= d.late.median()
    print("  2x2 committed/confused x on-time/late (xPts | pts | n):")
    for fl, fm in (("committed", lowH), ("confused", ~lowH)):
        print("   " + fl + "  " + "  ".join(f"{hl}: {d[fm & hm].xpts.mean():.3f} | {d[fm & hm].pts.mean():.3f} | {(fm & hm).sum()}"
                                          for hl, hm in (("on time", ~lt), ("late", lt))))
    print("  recovery quartiles (rec_screen) -> xPts / pts:")
    q = pd.qcut(d.rec_screen.rank(method="first"), 4, labels=["Q1 fast", "Q2", "Q3", "Q4 slow"])
    print(d.groupby(q, observed=True).agg(rec=("rec_screen", "median"), xpts=("xpts", "mean"), pts=("pts", "mean"),
                                          n=("pts", "size")).round(3).to_string())
    print("  by coverage type:")
    print(d.groupby("cov").agg(n=("pts", "size"), half_life=("half_life", "median"), hole_w=("hole_w", "mean"),
                               double=("double", "mean"), rec_screen=("rec_screen", "median"), xpts=("xpts", "mean"),
                               pts=("pts", "mean")).round(3).to_string())
    # C. exploitation
    e = d[d.next_to >= 0]
    print(f"\n=== C. next pass after resolution: n={len(e)}; to least-covered attacker {np.mean(e.next_to == e.least):.3f} "
          f"(chance 0.25); mean (1-G) of receiver {e.next_hole.mean():.3f} vs off-ball mean {e.mean_hole_ob.mean():.3f}")
    return d


if __name__ == "__main__":
    dp, c_star = receiver()
    picks(c_star, dp)
