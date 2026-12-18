"""Does the coverage model reach shot quality?

A. Shooter-specific coverage before the shot -> SkillCorner shotQuality (non-fouled shots).
   Frames: pass start (shooter still off the ball), catch (+2 frames), 1.0 s and 0.5 s before release,
   and release (reference only: SC's label surely uses contest at release, so that row is circular).
   Features of the eventual shooter k at that frame: CDD, guard mass G, stage-2 G_eff (sym 6 ft),
   entropy of his primary defender (Hprim), team entropy (Hteam), hole on the other off-ball attackers.
   Controls: none / the shot's own location / + CDD at the same frame.
B. Where do the hole -> points come from? Chance points after each pick split into additive parts
   (first-shot xPts, first-shot make over expectation, later field goals, free throws, rest);
   each part regressed on the same terms, so the coefficients add up to the total.

    ../../.venv/bin/python shooter_check.py > outputs/shooter_check.log
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import GAMES, OUT, assign, ball, entropy, events, holder, hoop_of, players, state

warnings.filterwarnings("ignore")
S2 = 6.0
FEATS = ["cdd", "G", "Ge", "Hprim", "Hteam", "hole_rest"]


def feats(g, off, dfn, f, k, PL, B, H):
    st = state(g, off, dfn, f, PL, B)
    if st is None:
        return None
    O, D, V, Bxy = st
    P, mu = assign(g, O, D, Bxy, H)
    q = np.exp(-((D[:, None] - mu[None]) ** 2).sum(-1) / (2 * S2 * S2))
    Ge = (P * q).sum(0)
    Hd = entropy(P)
    h = holder(O, Bxy, k)
    rest = [i for i in range(5) if i not in (k, h)]
    rd = np.linalg.norm(O[k] - H)
    return dict(cdd=min(np.linalg.norm(D - O[k], axis=1).min(), 20), G=P[:, k].sum(), Ge=Ge[k],
                Hprim=Hd[P[:, k].argmax()], Hteam=Hd.mean(), hole_rest=np.maximum(0, 1 - Ge)[rest].sum(),
                rim_t=rd, three_t=int(rd >= 22.15 or abs(O[k][1]) >= 21.65), on_ball=int(h == k))


def shot_rows():
    rows = []
    for g in GAMES:
        ev, PL, B = events(g), players(g), ball(g)
        ch = {c["id"]: c for c in ev["chances"]}
        tch = {t["id"]: t for t in ev["touches"]}
        pin = {(p["receiverId"], p["endFrame"]): p for p in ev["passes"] if p["complete"] and not p["inbounds"]}
        for s in ev["shots"]:
            c = ch.get(s["chanceId"])
            if c is None or s["fouled"] or s.get("shotQuality") is None or c.get("frontcourtFrame") is None:
                continue
            off, dfn = c["offPlayerIds"], c["defPlayerIds"]
            if len(off) != 5 or len(dfn) != 5 or s["shooterId"] not in off or s["shotType"] == "heave":
                continue
            k, H, fr = off.index(s["shooterId"]), hoop_of(g, s["possessionId"]), s["startFrame"]
            t = tch.get(s.get("touchId"))
            p = None
            if t is not None:
                p = next((pin[(s["shooterId"], t["startFrame"] + d)] for d in (0, -1, 1, -2, 2, -3, 3)
                          if (s["shooterId"], t["startFrame"] + d) in pin), None)
            when = {"rel-1.0": fr - 25, "rel-0.5": fr - 12, "release": fr}
            if p is not None:
                when["pass"] = p["startFrame"]
                when["catch"] = t["startFrame"] + 2
            base = dict(game_id=g, shot_id=s["id"], sq=s["shotQuality"], made=int(s["outcome"]),
                        val=3 if s["three"] else 2, dist=min(s["distance"], 40), three=int(s["three"]),
                        stype=s["shotType"], cs=int(bool(s["catchAndShoot"])),
                        hold=(fr - t["startFrame"]) / 25 if t is not None else np.nan)
            for tag, f in when.items():
                if f < c["frontcourtFrame"] or f > fr:
                    continue
                x = feats(g, off, dfn, f, k, PL, B, H)
                if x is not None:
                    rows.append(dict(**base, tag=tag, lead=(fr - f) / 25, **x))
    return pd.DataFrame(rows)


def part_a(d):
    print("=== A. shooter coverage before the shot -> SkillCorner shotQuality (0-100), non-fouled, no heaves")
    print("coef = shotQuality points per +1 SD of the feature; t clustered by game; OOF = LOGO R2 gain x100 (games better)")
    ctrl = {"raw": "1", "+shot loc": "bs(dist, df=4, lower_bound=0, upper_bound=40) + three", "+shot loc+CDD": "bs(dist, df=4, lower_bound=0, upper_bound=40) + three + bs(cdd, df=3, lower_bound=0, upper_bound=20)"}
    for tag in ("pass", "catch", "rel-1.0", "rel-0.5", "release"):
        for sub, m in (("all", slice(None)), ("catch&shoot", "cs == 1"), ("off the dribble / held", "cs == 0")):
            x = d[d.tag == tag]
            x = x if isinstance(m, slice) else x.query(m)
            x = x.reset_index(drop=True)
            if len(x) < 150:
                continue
            games = x.game_id.to_numpy()
            print(f"\n[{tag}] {sub}: n={len(x)}, median lead {x.lead.median():.2f} s, shooter on ball {x.on_ball.mean():.0%}, "
                  f"sd sq {x.sq.std():.1f}")
            z = x.copy()
            for f in FEATS:
                z[f"z_{f}"] = (z[f] - z[f].mean()) / z[f].std()
            for cl, cf in ctrl.items():
                out = []
                for f in FEATS:
                    if f == "cdd" and "CDD" in cl:
                        continue
                    f0, f1 = f"sq ~ {cf}", f"sq ~ {cf} + z_{f}"
                    fit = smf.ols(f1, z).fit(cov_type="cluster", cov_kwds={"groups": z.game_id})
                    e0, e1 = np.empty(len(z)), np.empty(len(z))
                    for g in GAMES:
                        te = games == g
                        e0[te] = (z.sq[te] - smf.ols(f0, z[~te]).fit().predict(z[te])) ** 2
                        e1[te] = (z.sq[te] - smf.ols(f1, z[~te]).fit().predict(z[te])) ** 2
                    gain = 100 * (e0.mean() - e1.mean()) / z.sq.var()
                    nb = sum((e0 - e1)[games == g].mean() > 0 for g in GAMES)
                    out.append(f"{f} {fit.params[f'z_{f}']:+.2f} (t {fit.tvalues[f'z_{f}']:+.1f}; {gain:+.1f}, {nb}/10)")
                print(f"  {cl:14s} " + " | ".join(out))


def part_b():
    print("\n\n=== B. where do hole -> points come from? (picks; each part ~ C(cov) + x; parts add up to pts)")
    R = {r["pick_id"]: r for r in pd.read_pickle(OUT / "pick_timelines.pkl")}
    d = pd.read_parquet(OUT / "pick_stage2.parquet")
    rows = []
    for x in d.itertuples():
        r = R[x.pick_id]
        ev = events(r["game_id"])
        sh = sorted((s for s in ev["shots"] if s["chanceId"] == r["chance_id"] and s["startFrame"] >= r["f0"]),
                    key=lambda s: s["startFrame"])
        fg = [(3 if s["three"] else 2) * int(s["outcome"]) for s in sh]
        ft = sum(int(f["outcome"]) for f in ev["free_throws"] if f["chanceId"] == r["chance_id"])
        s0 = sh[0] if sh else None
        xp = (s0["shotQuality"] or 0) / 100 * (3 if s0["three"] else 2) if s0 else 0.0
        rows.append(dict(pick_id=x.pick_id, has_shot=int(s0 is not None), xpts_first=xp,
                         over_first=(fg[0] - xp) if s0 else 0.0, later_fg=sum(fg[1:]), ft=ft,
                         rest=r["pts"] - sum(fg) - ft, to=int(r["outcome"] == "TO"), foul=int(r["outcome"] == "FOU"),
                         sq_first=s0["shotQuality"] / 100 if s0 and s0["shotQuality"] is not None else np.nan,
                         three_first=int(s0["three"]) if s0 else np.nan,
                         made_first=int(s0["outcome"]) if s0 else np.nan,
                         fouled_first=int(s0["fouled"]) if s0 else np.nan))
    d = d.merge(pd.DataFrame(rows), on="pick_id")
    parts = ["pts", "xpts_first", "over_first", "later_fg", "ft", "rest"]
    print(f"n={len(d)} picks; mean per pick: " + "  ".join(f"{p} {d[p].mean():.3f}" for p in parts))
    print(f"shot after pick {d.has_shot.mean():.2f}, turnover {d.to.mean():.2f}, foul ends chance {d.foul.mean():.2f}")
    for x in ("hole_eff_res", "hole", "rec_team", "H_res"):
        print(f"\n  x = {x} (sd {d[x].std():.2f})")
        for y in parts + ["has_shot", "to", "foul"]:
            m = smf.ols(f"{y} ~ C(cov) + {x}", d).fit(cov_type="cluster", cov_kwds={"groups": d.game_id})
            print(f"     {y:11s} {m.params[x]:+.3f} (t {m.tvalues[x]:+.1f})")
        s = d[d.has_shot == 1]
        for y in ("sq_first", "three_first", "made_first", "fouled_first"):
            m = smf.ols(f"{y} ~ C(cov) + {x}", s.dropna(subset=[y])).fit(cov_type="cluster", cov_kwds={"groups": s.dropna(subset=[y]).game_id})
            print(f"     {y:11s} {m.params[x]:+.3f} (t {m.tvalues[x]:+.1f})   [first shots, n={s[y].notna().sum()}]")
    s = d[(d.has_shot == 1) & (d.fouled_first == 0)].dropna(subset=["sq_first"])
    m = smf.ols("made_first ~ sq_first + hole_eff_res", s).fit(cov_type="cluster", cov_kwds={"groups": s.game_id})
    print(f"\n  non-fouled first shots (n={len(s)}): made ~ sq + hole_eff: sq {m.params['sq_first']:+.2f} (t {m.tvalues['sq_first']:+.1f}), "
          f"hole_eff {m.params['hole_eff_res']:+.3f} (t {m.tvalues['hole_eff_res']:+.1f})")


if __name__ == "__main__":
    d = shot_rows()
    d.to_parquet(OUT / "shooter_check.parquet")
    part_a(d)
    part_b()
