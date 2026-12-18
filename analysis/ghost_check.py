"""Does the ghost defense react to real off-ball moves like the real defense did?

For every off-ball player at every read, roll the ghosts out against the move he really made and compare the
closest defender to him at t + 1.2 s (ghost vs recorded), by how far he moved toward the rim.

    python -m analysis.ghost_check [--jobs 4]     ->  outputs/reaction.parquet, outputs/figures/ghost_check.png,
                                                      results.json
"""
import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from model import data as D  # noqa: E402
from tool import moves as M  # noqa: E402

from . import common as A  # noqa: E402

EDGES = [-30, -4, 0, 4, 8, 12, 30]                 # ft closer to the rim after 1.2 s
LABELS = ["away\n(> 4 ft)", "away\n0–4", "toward\n0–4", "toward\n4–8", "toward\n8–12", "toward\n> 12 ft"]


def _game(g):
    rows = []
    for c in D.chances(g):
        for t, a in M.reads(c):
            for i in range(5):
                if i == a:
                    continue
                path = c["O"][t:t + M.H + 1, i][None].astype(float)
                ghost, p = M._ghosts(g, c, t, i, path)[0, -1], path[0, -1]
                rows.append(dict(game=g, chance_id=c["chance_id"], t=t, mover=i, rim_end=np.linalg.norm(p - D.HOOP),
                                 toward_rim=np.linalg.norm(path[0, 0] - D.HOOP) - np.linalg.norm(p - D.HOOP),
                                 cdd_ghost=np.linalg.norm(ghost - p, axis=1).min(),
                                 cdd_real=np.linalg.norm(c["D"][t + M.H] - p, axis=1).min()))
    return pd.DataFrame(rows)


def figure(d, tab):
    fig, ax = plt.subplots(figsize=(7.2, 3.8), facecolor="white")
    x = np.arange(len(tab))
    for col, colour, lab, off in (("real", A.SERIES[1], "Real defense", -0.08), ("ghost", A.SERIES[0], "Ghost defense", 0.08)):
        ax.plot(x + off, tab[col], "-o", color=colour, lw=2, ms=8, mec="white", mew=1.5, zorder=3)
        ax.text(x[-1] + off + 0.15, tab[col].iloc[-1], lab, color=A.INK, fontsize=9, va="center")
    ax.set_xticks(x, LABELS, fontsize=8.5, color=A.INK)
    ax.set_xlim(-0.4, len(tab) + 0.6)
    ax.set_ylabel("closest defender after 1.2 s (ft)", fontsize=9, color=A.INK)
    ax.set_xlabel("how far the player moved toward the rim in 1.2 s", fontsize=9, color=A.INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(A.LINE)
    ax.tick_params(colors=A.MUTED, labelsize=8.5)
    ax.grid(axis="y", color=A.LINE, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("The ghost defense reacts to real moves like the real defense did", fontsize=11, color=A.INK, loc="left")
    fig.text(0.01, 0.01, f"{len(d):,} off-ball moves, {d.game.nunique()} games; each game's ghosts trained on the "
             "other nine.", fontsize=8, color=A.MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(A.FIGURES / "ghost_check.png", dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    d = pd.concat(Parallel(n_jobs=ap.parse_args().jobs)(delayed(_game)(g) for g in D.GAMES), ignore_index=True)
    d.to_parquet(A.OUT / "reaction.parquet", index=False)
    d["bin"], d["diff"] = pd.cut(d.toward_rim, EDGES, labels=LABELS), d.cdd_ghost - d.cdd_real
    tab = d.groupby("bin", observed=True).agg(n=("t", "size"), real=("cdd_real", "mean"), ghost=("cdd_ghost", "mean"),
                                              diff=("diff", "mean"))
    games, diff = d.game.to_numpy(), d["diff"].to_numpy()
    res = dict(games=int(d.game.nunique()), player_reads=len(d), ghost_minus_real_mean=float(diff.mean()),
               ghost_minus_real_mean_ci=A.game_bootstrap(lambda i: diff[i].mean(), games),
               correlation=float(d.cdd_ghost.corr(d.cdd_real)), mean_abs_error=float(np.abs(diff).mean()),
               ghost_minus_real_by_move={k.replace("\n", " "): round(float(v), 2) for k, v in tab["diff"].items()},
               ghost_minus_real_ending_within_10ft_of_rim=float(diff[d.rim_end < 10].mean()))
    A.record("ghost_check", **res)
    figure(d, tab)
    print(f"ghost check: ghost - real closest defender {res['ghost_minus_real_mean']:+.2f} ft "
          f"{res['ghost_minus_real_mean_ci']}, correlation {res['correlation']:.2f} "
          f"({res['games']} games, {res['player_reads']} player-reads)")


if __name__ == "__main__":
    main()
