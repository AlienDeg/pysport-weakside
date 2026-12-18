"""Candidate showcase plays for "coverage sees it before distance does".

Shots (non-fouled, from shooter_check.parquet) where, at the start of the pass to the eventual shooter:
  open by coverage, covered by distance   G in the bottom 35%, closest defender <= 8 ft, shotQuality above what
                                          location + CDD predict (and open at release, CDD >= 4 ft)
  covered by coverage, open by distance   G in the top 35%, closest defender >= 9 ft, shotQuality below prediction
For each: who the closest defender was really guarding (his P row), the shooter's top guard, and a 2-panel still
(pass start, release) with P lines. -> outputs/showcase/*.png, outputs/showcase/candidates.csv

    ../../.venv/bin/python showcase_candidates.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from animate_late import BALL_C, DEF_C, INK, OFF_C, draw_court, names  # noqa: E402
from common import OUT, assign, ball, events, hoop_of, players, state  # noqa: E402

SC = OUT / "showcase"
SC.mkdir(exist_ok=True)


def table():
    d = pd.read_parquet(OUT / "shooter_check.parquet")
    p = d[d.tag == "pass"].copy()
    r = d[d.tag == "release"][["shot_id", "cdd", "G"]].rename(columns={"cdd": "cdd_rel", "G": "G_rel"})
    p = p.merge(r, on="shot_id")
    f0 = "sq ~ bs(dist, df=4, lower_bound=0, upper_bound=40) + three + bs(cdd, df=3, lower_bound=0, upper_bound=20)"
    m0, m1 = smf.ols(f0, p).fit(), smf.ols(f0 + " + G", p).fit()
    p["pred_dist"], p["pred_cov"] = m0.fittedvalues, m1.fittedvalues
    p["e0"] = p.sq - p.pred_dist
    p["gain"] = p.e0 ** 2 - (p.sq - p.pred_cov) ** 2
    p["G_pct"] = p.G.rank(pct=True)
    a = p[(p.cdd <= 8) & (p.G_pct <= 0.35) & (p.e0 > 0) & (p.cdd_rel >= 4)].assign(kind="open by coverage")
    b = p[(p.cdd >= 9) & (p.G_pct >= 0.65) & (p.e0 < 0)].assign(kind="covered by coverage")
    return pd.concat([a.nlargest(10, "gain"), b.nlargest(6, "gain")])


def frame_info(g, s, ch, f):
    off, dfn = ch["offPlayerIds"], ch["defPlayerIds"]
    PL, B = players(g), ball(g)
    H = hoop_of(g, s["possessionId"])
    st = state(g, off, dfn, f, PL, B)
    O, D, V, Bxy = st
    P, mu = assign(g, O, D, Bxy, H)
    return O, D, Bxy, P, H


def draw(ax, O, D, Bxy, P, H, k, title):
    fl = -1.0 if H[0] < 0 else 1.0
    O, D, Bxy = O * fl, D * fl, Bxy * fl
    draw_court(ax)
    for j in range(5):
        for i in range(5):
            if P[j, i] > 0.08:
                ax.plot([D[j, 0], O[i, 0]], [D[j, 1], O[i, 1]], color=DEF_C, lw=3 * P[j, i], alpha=0.6, zorder=2)
    ax.scatter(D[:, 0], D[:, 1], s=110, c=DEF_C, ec="white", zorder=3)
    ax.scatter(O[:, 0], O[:, 1], s=110, c=OFF_C, ec="white", zorder=3)
    ax.scatter(O[k, 0], O[k, 1], s=320, facecolors="none", ec=INK, lw=2, zorder=4)
    ax.scatter(Bxy[0], Bxy[1], s=40, c=BALL_C, ec=INK, zorder=5)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")


def main():
    T = table()
    out = []
    for x in T.itertuples():
        g = str(x.game_id)
        ev = events(g)
        s = next(z for z in ev["shots"] if z["id"] == x.shot_id)
        ch = next(c for c in ev["chances"] if c["id"] == s["chanceId"])
        off, dfn = ch["offPlayerIds"], ch["defPlayerIds"]
        k = off.index(s["shooterId"])
        fp = s["startFrame"] - round(x.lead * 25)
        nm = names(g)
        O, D, Bxy, P, H = frame_info(g, s, ch, fp)
        dist = np.linalg.norm(D - O[k], axis=1)
        j = int(dist.argmin())
        jt = int(P[j].argmax())
        top = int(P[:, k].argmax())
        sh, cd, td = nm.get(off[k], ("?", "?")), nm.get(dfn[j], ("?", "?")), nm.get(dfn[top], ("?", "?"))
        story = (f"closest def #{cd[0]} {cd[1]} {dist[j]:.1f} ft away, P(on shooter) {P[j, k]:.2f}, mostly on "
                 f"#{nm.get(off[jt], ('?', '?'))[0]} ({P[j, jt]:.2f}); shooter's top guard #{td[0]} {td[1]} "
                 f"at {dist[top]:.1f} ft (P {P[top, k]:.2f})")
        out.append(dict(kind=x.kind, game=g, shot_id=x.shot_id, chance=ch["id"], shooter=f"#{sh[0]} {sh[1]}",
                        stype=x.stype, cs=x.cs, dist=round(x.dist, 1), three=x.three, made=x.made, sq=round(x.sq, 1),
                        pred_dist=round(x.pred_dist, 1), pred_cov=round(x.pred_cov, 1), cdd_pass=round(x.cdd, 1),
                        G_pass=round(x.G, 2), cdd_rel=round(x.cdd_rel, 1), lead=x.lead, period=s.get("period"),
                        story=story))
        fig, axs = plt.subplots(1, 2, figsize=(11, 5.4))
        draw(axs[0], O, D, Bxy, P, H, k, f"Pass starts ({x.lead:.1f} s before release): closest def {x.cdd:.1f} ft, "
                                         f"coverage G {x.G:.2f}")
        O2, D2, B2, P2, _ = frame_info(g, s, ch, s["startFrame"])
        draw(axs[1], O2, D2, B2, P2, H, k, f"Release: closest def {x.cdd_rel:.1f} ft | {x.stype}, "
                                           f"{'made' if x.made else 'missed'}, shotQuality {x.sq:.0f}")
        fig.suptitle(f"{x.kind}: {x.shot_id}  shooter {sh[0]} {sh[1]}  (distance model predicts {x.pred_dist:.0f}, "
                     f"+coverage {x.pred_cov:.0f})", fontsize=10.5, x=0.02, ha="left")
        fig.tight_layout()
        fig.savefig(SC / f"{x.shot_id}.png", dpi=110)
        plt.close(fig)
    df = pd.DataFrame(out)
    df.to_csv(SC / "candidates.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 200)
    for r in df.itertuples():
        print(f"\n[{r.kind}] {r.shot_id} {r.shooter} {r.stype} {r.dist} ft made {r.made} sq {r.sq} "
              f"(dist-model {r.pred_dist}, +cov {r.pred_cov}) | pass {r.lead:.2f}s before: cdd {r.cdd_pass} G {r.G_pass} "
              f"| release cdd {r.cdd_rel}\n   {r.story}")


if __name__ == "__main__":
    main()
