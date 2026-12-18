"""Where the looks are: the look value of every attacker's spot, as if he caught and shot there.

Every 0.4 s of every half-court chance, each of the five attackers is scored where he stands against the real
defense, with the model that never saw the game.

    python -m analysis.look_map     ->  outputs/look_map.parquet, outputs/figures/look_map.png, results.json
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from model import data as D  # noqa: E402
from model import features as F  # noqa: E402

from . import common as A  # noqa: E402
from .pass_check import look_at, state  # noqa: E402

ZONES = ["rim (within 5 ft)", "paint and short (5-10 ft)", "midrange (2s beyond 10 ft)", "corner three",
         "above-the-break three (within 27 ft)"]


def _game(g):
    chance, rows = D.chance_index(g), []
    for c in D.chances(g):
        cc = chance[c["chance_id"]]
        for fr in range(c["fc"], c["f0"] + len(c["B"]), D.STEP):
            S = state(g, fr, cc)
            if S is None:
                continue
            for k in range(5):
                x, y = S[0]["xy"][k]
                rows.append((g, x, y, look_at(g, S, k, S[0]["xy"][k][None], fr)[0]))
    return rows


def zone(x, y):
    rim, three = np.hypot(x - D.HOOP[0], y), F.is_three(x, y)
    return np.select([rim <= 5, rim <= 10, ~three, three & (np.abs(y) > F.CORNER_Y), three & (rim <= 27)], ZONES,
                     "deep (beyond 27 ft)")


def figure(d):
    fig, ax = plt.subplots(figsize=(6.2, 6.4), facecolor="white")
    hb = ax.hexbin(d.y, d.x, C=d.pts, reduce_C_function=np.mean, gridsize=(26, 22), extent=(-25, 25, 0, 47), mincnt=40,
                   cmap="Blues", vmin=0.4, vmax=1.5, lw=0.4, edgecolors="white")
    ax.add_patch(plt.Circle((0, D.HOOP[0]), 0.75, fill=False, color=A.INK, lw=1))
    ax.add_patch(plt.Rectangle((-25, 0), 50, 47, fill=False, color=A.INK, lw=1))
    ax.set_xlim(-25.5, 25.5); ax.set_ylim(-0.5, 47.5); ax.set_aspect("equal"); ax.axis("off")
    cb = fig.colorbar(hb, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02)
    cb.set_label("Mean look value (points)", color=A.INK)
    cb.outline.set_visible(False)
    ax.set_title("Where the looks are", fontsize=11, color=A.INK, loc="left")
    fig.text(0.01, 0.01, f"{len(d):,} attacker spots, {d.game.nunique()} games; spots with 40+ frames.", fontsize=8,
             color=A.MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(A.FIGURES / "look_map.png", dpi=130)


def main():
    rows = [r for rr in Parallel(n_jobs=2)(delayed(_game)(g) for g in D.GAMES) for r in rr]
    d = pd.DataFrame(rows, columns=["game", "x", "y", "look"])
    d["pts"] = d.look * np.where(F.is_three(d.x, d.y), 3, 2)
    d["zone"] = zone(d.x.to_numpy(), d.y.to_numpy())
    d.to_parquet(A.OUT / "look_map.parquet", index=False)
    by = d.groupby("zone").pts.agg(["mean", "size"])
    A.record("look_map", games=int(d.game.nunique()), attacker_spots=len(d),
             points_by_zone={z: round(float(by.loc[z, "mean"]), 2) for z in ZONES if z in by.index},
             spots_by_zone={z: int(by.loc[z, "size"]) for z in ZONES if z in by.index})
    figure(d)
    print("look map: " + ", ".join(f"{z} {by.loc[z, 'mean']:.2f}" for z in ZONES if z in by.index)
          + f" ({d.game.nunique()} games, {len(d)} attacker spots)")


if __name__ == "__main__":
    main()
