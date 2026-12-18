"""When is a cut worth the most? Move values against the defense's state at the read.

Per off-ball player at a read (from analysis.score):
    cut_value   best rim cut - stop: moves that end within 12 ft of the rim and at least 6 ft closer than now
    took        his real move - stop
Defense at the read, from who guards whom (model/matchups.py, weights fitted without the game):
    angle       mover - his defender - ball, at the defender (180 = the defender sits on the line to the ball)
    def_H       his defender's split attention (entropy of his attention, nats)
    def_gap     his defender's distance from the mover's guarding point (ft)

    python -m analysis.when     ->  outputs/when_rows.parquet, outputs/figures/when_cut.png, results.json
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from model import data as D  # noqa: E402
from model.matchups import params  # noqa: E402

from . import common as A  # noqa: E402

S_PEN = 6.0
STATE = ["def_gap", "angle", "def_H", "G_eff", "rim_dist", "ball_dist", "speed"]


def state_rows(g, m):
    ch = {c["chance_id"]: c for c in D.chances(g)}
    w, s = params(g)
    out = []
    for (cid, t), d in m.groupby(["chance_id", "t"]):
        c = ch[cid]
        O, Df, B = c["O"][t].astype(float), c["D"][t].astype(float), c["B"][t, :2].astype(float)
        mu = w[0] * O + w[1] * B + w[2] * D.HOOP
        d2 = ((Df[:, None] - mu[None]) ** 2).sum(-1)                    # (def, off)
        P = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * s * s))
        P /= P.sum(1, keepdims=True)
        G, Geff = P.sum(0), (P * np.exp(-d2 / (2 * S_PEN ** 2))).sum(0)
        Hd = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)
        v = (c["O"][t] - c["O"][t - D.VEL]) * D.FPS / D.VEL
        for i in d.mover.unique():
            j = int(P[:, i].argmax())
            a, b = O[i] - Df[j], B - Df[j]
            ang = np.degrees(np.arccos(np.clip(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9), -1, 1)))
            out.append(dict(chance_id=cid, t=t, mover=int(i), G=G[i], G_eff=Geff[i], def_gap=np.sqrt(d2[j, i]),
                            def_H=Hd[j], angle=ang, rim_dist=np.linalg.norm(O[i] - D.HOOP),
                            ball_dist=np.linalg.norm(O[i] - B), speed=np.linalg.norm(v[i])))
    return pd.DataFrame(out)


def rows():
    out = []
    for m in A.moves():
        g = m.game.iloc[0]
        cand = m[m.cand != "actual"]
        stop = m[m.cand == "stop"].set_index(A.KEY).next_pts
        act = m[m.cand == "actual"].set_index(A.KEY).next_pts
        best = cand.groupby(A.KEY).next_pts.max()
        r = pd.DataFrame(dict(opportunity=best - stop, left=best - act, took=act - stop, stop=stop))
        st = state_rows(g, m).set_index(A.KEY)
        r = r.join(st, how="inner")
        cut = cand.assign(rim_end=np.hypot(D.HOOP[0] - cand.dest_x, cand.dest_y))
        cut = cut.merge(st[["rim_dist"]].reset_index(), on=A.KEY)
        cut = cut[(cut.rim_end <= 12) & (cut.rim_dist - cut.rim_end >= 6)]
        r["cut_value"] = cut.groupby(A.KEY).next_pts.max() - r.stop
        out.append(r.reset_index().assign(game=g))
    return pd.concat(out, ignore_index=True)


def regression(d, y):
    """Standardized coefficients of y on the state, with a game bootstrap and the games that share the sign."""
    dd = d.dropna(subset=[y] + STATE)
    Z = (dd[STATE] - dd[STATE].mean()) / dd[STATE].std()
    X, yy, games = np.column_stack([np.ones(len(Z)), Z]), dd[y].to_numpy(), dd.game.to_numpy()
    fit = lambda i: np.linalg.lstsq(X[i], yy[i], rcond=None)[0][1:]  # noqa: E731
    beta = fit(slice(None))
    same = sum(np.sign(fit(games == g)) == np.sign(beta) for g in np.unique(games))
    out = {}
    for q, k in enumerate(STATE):
        lo, hi = A.game_bootstrap(lambda i: fit(i)[q], games, n=500)
        out[k] = dict(coef=round(float(beta[q]), 4), lo=lo, hi=hi, games_same_sign=int(same[q]))
    return out


def figure(w):
    panels = [("angle", [0, 60, 90, 120, 150, 180],
               ["0–60°\nbeaten", "60–90°", "90–120°", "120–150°", "150–180°\nball–man line"],
               "His defender's angle to him and the ball"),
              ("def_H", [0, 0.2, 0.5, 0.8, 1.7], ["< 0.2\non him", "0.2–0.5", "0.5–0.8", "> 0.8\nsplit"],
               "His defender's split attention (entropy, nats)")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.0), facecolor="white", sharey=True)
    for ax, (col, edges, labels, title) in zip(axs, panels):
        t = w.groupby(pd.cut(w[col], edges, labels=labels), observed=True).agg(cut=("cut_value", "mean"),
                                                                               took=("took", "mean"))
        x, bw = np.arange(len(t)), 0.36
        ax.bar(x - bw / 2 - 0.01, t.cut, bw, color=A.SERIES[0], label="Best rim cut available")
        ax.bar(x + bw / 2 + 0.01, t.took, bw, color=A.SERIES[1], label="What players gained (their real move)")
        for xi, v in zip(x, t.cut):
            ax.text(xi - bw / 2 - 0.01, v + 0.004, f"{v:.2f}", ha="center", fontsize=8, color=A.INK)
        ax.set_xticks(x, labels, fontsize=8.5, color=A.INK)
        ax.set_title(title, fontsize=10, color=A.INK, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(A.LINE)
        ax.tick_params(colors=A.MUTED, labelsize=8.5)
        ax.grid(axis="y", color=A.LINE, lw=0.6)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("expected points vs stopping", fontsize=9, color=A.INK)
    axs[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("The cut is worth the most when the defender is out of the line or watching two men, "
                 "and players rarely take it", fontsize=10.5, color=A.INK, x=0.01, ha="left")
    fig.text(0.01, 0.01, f"{len(w):,} off-ball moments, {w.game.nunique()} games. Rim cut: best move ending ≤ 12 ft "
             "from the rim and ≥ 6 ft closer.", fontsize=8, color=A.MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(A.FIGURES / "when_cut.png", dpi=130)


def main():
    d = rows()
    d.to_parquet(A.OUT / "when_rows.parquet", index=False)

    def by(col, lo, hi, y="cut_value"):
        return float(d.loc[(d[col] > lo) & (d[col] <= hi), y].mean())
    reg = regression(d, "cut_value")
    res = dict(games=int(d.game.nunique()), player_reads=len(d), rim_cut_reachable=float(d.cut_value.notna().mean()),
               cut_value_angle_under_60=by("angle", 0, 60), cut_value_angle_over_150=by("angle", 150, 180),
               cut_value_split_attention_over_0_8=by("def_H", 0.8, 1.7),
               cut_value_split_attention_under_0_2=by("def_H", 0, 0.2),
               took_angle_under_60=by("angle", 0, 60, "took"),
               gap_vs_angle_coef_ratio=reg["def_gap"]["coef"] / reg["angle"]["coef"], cut_value_per_sd=reg)
    A.record("when", **res)
    figure(d)
    print(f"when: rim cut worth {res['cut_value_angle_under_60']:.2f} at angles under 60 deg vs "
          f"{res['cut_value_angle_over_150']:.2f} over 150; {res['cut_value_split_attention_over_0_8']:.2f} when the "
          f"defender is split vs {res['cut_value_split_attention_under_0_2']:.2f} locked on "
          f"({res['games']} games, {res['player_reads']} player-reads)")


if __name__ == "__main__":
    main()
