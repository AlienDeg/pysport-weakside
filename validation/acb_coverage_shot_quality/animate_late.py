"""Animate a "known but late" pick-and-roll: low entropy (defense committed) but defenders out of position,
so plain guard mass G says covered while the penalized guard mass G_eff (stage 2) says open.

    G_eff_k = sum_j P[j,k] * q[j,k],   q = exp(-|D_j - mu_k|^2 / 2 * 6^2)      (stage2.py, sym_6)
    penalized hole = sum over off-ball attackers of max(0, 1 - G_eff_k)

Court: lines = P (who), dashed defender -> guarding point = displacement, coloured by q (how well).
Halo per attacker: outline = plain G, fill = G_eff. Right: G vs G_eff bars; team entropy and penalized
hole over time with the screen / resolution / shot marked.

    ../../.venv/bin/python animate_late.py [pick_id ...] [--still]
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import OUT, REPO, assign, ball, entropy, events, hoop_of, players, state  # noqa: E402
from matplotlib import animation, colors, patches  # noqa: E402

ANIM = OUT / "animations"
ANIM.mkdir(exist_ok=True)
S_POS = 6.0
HOOP = np.array([40.75, 0.0])
HALF_L, HALF_W, THREE_R, CORNER_Y, PAINT_L, PAINT_HW = 45.93, 24.61, 22.15, 21.65, 19.03, 8.04
OFF_C, DEF_C, BALL_C, INK, MUTED, BAD = "#2b6cb0", "#c53030", "#dd6b20", "#1a202c", "#718096", "#d69e2e"
ENT_CMAP = colors.LinearSegmentedColormap.from_list("ent", ["#fff5f5", "#e53e3e", "#63171b"])
ENT_NORM = colors.Normalize(0, np.log(3))
Q_CMAP = colors.LinearSegmentedColormap.from_list("q", ["#d69e2e", "#a0aec0", "#2f855a"])
STEP = 2


def draw_court(ax):
    lw, c = 1.2, "#a0aec0"
    ax.add_patch(patches.Rectangle((0, -HALF_W), HALF_L, 2 * HALF_W, fill=False, lw=lw, ec=c))
    ax.add_patch(patches.Rectangle((HALF_L - PAINT_L, -PAINT_HW), PAINT_L, 2 * PAINT_HW, fc="#f7fafc", lw=lw, ec=c))
    ax.add_patch(patches.Circle((HALF_L - PAINT_L, 0), 5.9, fill=False, lw=lw, ec=c))
    a = np.degrees(np.arcsin(CORNER_Y / THREE_R))
    ax.add_patch(patches.Arc(HOOP, 2 * THREE_R, 2 * THREE_R, theta1=180 - a, theta2=180 + a, lw=lw, ec=c))
    xa = HOOP[0] - THREE_R * np.cos(np.radians(a))
    for s in (-1, 1):
        ax.plot([xa, HALF_L], [s * CORNER_Y] * 2, color=c, lw=lw)
    ax.add_patch(patches.Circle(HOOP, 0.75, fill=False, lw=1.6, ec=BALL_C))
    ax.plot([HALF_L - 4, HALF_L - 4], [-3, 3], color=c, lw=2.5)
    ax.set_xlim(-1, HALF_L + 1); ax.set_ylim(-HALF_W - 1, HALF_W + 1)
    ax.set_aspect("equal"); ax.axis("off")


def names(g):
    gd = json.load(open(REPO.parent / "data" / "matches" / g / f"{g}_game_data.json"))
    return {p["playerId"]: (p["jersey"], p["lastName"]) for t in ("homeTeam", "awayTeam") for p in gd[t]["players"]}


def animate(pick_id, still=False):
    R = {r["pick_id"]: r for r in pd.read_pickle(OUT / "pick_timelines.pkl")}
    F = pd.read_parquet(OUT / "pick_stage2.parquet").set_index("pick_id")
    r, x = R[pick_id], F.loc[pick_id]
    g = r["game_id"]
    ev, PL, B = events(g), players(g), ball(g)
    nm = names(g)
    ch = next(c for c in ev["chances"] if c["id"] == r["chance_id"])
    pk = next(k for k in ev["picks"] if k["id"] == pick_id)
    H = hoop_of(g, ch["possessionId"])
    flip = -1.0 if H[0] < 0 else 1.0
    off, dfn, f0 = r["off"], r["dfn"], r["f0"]
    f_shot = r["shot_frame"]
    shot = next(s for s in ev["shots"] if s["chanceId"] == ch["id"] and s["startFrame"] == f_shot)
    start = max(ch["frontcourtFrame"], f0 - 38)
    end = min(ch["endFrame"], f_shot + 25)
    S = []
    for f in range(start, end + 1, STEP):
        st = state(g, off, dfn, f, PL, B)
        if st is None:
            continue
        O, D, V, Bxy = st
        P, mu = assign(g, O, D, Bxy, H)
        q = np.exp(-((D[:, None] - mu[None]) ** 2).sum(-1) / (2 * S_POS ** 2))
        dO = np.linalg.norm(O - Bxy, axis=1)
        h = int(dO.argmin()) if dO.min() < 4 else (S[-1]["h"] if S else r["bh"])
        G, Ge = P.sum(0), (P * q).sum(0)
        ob = [k for k in range(5) if k != h]
        S.append(dict(f=f, O=O * flip, D=D * flip, B=Bxy * flip, z=B[f, 2], mu=mu * flip, P=P, q=q, G=G, Ge=Ge, h=h,
                      Hd=entropy(P), Ht=entropy(P).mean(), hole=np.maximum(0, 1 - Ge)[ob].sum(),
                      hole0=np.maximum(0, 1 - G)[ob].sum()))
    t = np.array([(s["f"] - f0) / 25 for s in S])
    off_j = [nm.get(p, ("?", ""))[0] for p in off]
    def_j = [nm.get(p, ("?", ""))[0] for p in dfn]
    bh, sc, k_sh = r["bh"], r["scr"], r["shooter"]
    title = (f"Known but late: #{off_j[bh]} {nm[off[bh]][1]} → #{off_j[sc]} {nm[off[sc]][1]} pick-and-roll "
             f"({pk['scrDefType']} coverage), #{off_j[k_sh]} scores")

    fig = plt.figure(figsize=(13.5, 7.0), facecolor="white")
    gs = fig.add_gridspec(3, 2, width_ratios=[1.5, 1], height_ratios=[1.3, 0.8, 0.8], wspace=0.2, hspace=0.62,
                          top=0.83, bottom=0.07, left=0.03, right=0.97)
    ax = fig.add_subplot(gs[:, 0]); draw_court(ax)
    axb, axh, axo = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[2, 1])
    fig.suptitle(title, x=0.03, ha="left", fontsize=13.5, color=INK, fontweight="bold")
    fig.text(0.03, 0.895, f"game {g} · period {ch['period']} · solid lines = who each defender is guarding (P) · "
             f"dashed = how far he is from his guarding spot × (green on spot, gold ≥ 6 ft off)\n"
             "halo outline = guard mass G (who) · filled halo = penalized G (who × how well)",
             fontsize=9.3, color=MUTED, va="top")

    links = [[ax.plot([], [], color=INK, solid_capstyle="round", zorder=3)[0] for _ in range(5)] for _ in range(5)]
    disp = [ax.plot([], [], ls=(0, (2, 1.5)), lw=2, zorder=3)[0] for _ in range(5)]
    halo0 = [ax.add_patch(patches.Circle((0, 0), 1, fill=False, ec=OFF_C, lw=1.2, ls="--", zorder=2)) for _ in range(5)]
    halo = [ax.add_patch(patches.Circle((0, 0), 1, fc=OFF_C, alpha=0.18, ec="none", zorder=2)) for _ in range(5)]
    mus = ax.scatter(np.zeros(5), np.zeros(5), marker="x", s=40, c=OFF_C, lw=1.6, zorder=4)
    att = ax.scatter(np.zeros(5), np.zeros(5), s=300, c=OFF_C, edgecolors="white", lw=1.5, zorder=6)
    dsc = ax.scatter(np.zeros(5), np.zeros(5), s=300, c=np.zeros(5), cmap=ENT_CMAP, norm=ENT_NORM, edgecolors=DEF_C,
                     lw=2, zorder=6)
    bl = ax.scatter([0], [0], s=60, c=BALL_C, edgecolors="white", zorder=8)
    olab = [ax.text(0, 0, j, color="white", ha="center", va="center", fontsize=8, fontweight="bold", zorder=7) for j in off_j]
    dlab = [ax.text(0, 0, j, color=INK, ha="center", va="center", fontsize=8, fontweight="bold", zorder=7) for j in def_j]
    glab = [ax.text(0, 0, "", fontsize=8, zorder=7, color=OFF_C) for _ in range(5)]
    hring = ax.add_patch(patches.Circle((0, 0), 1.35, fill=False, ec=BALL_C, lw=2, zorder=7))
    ev_txt = ax.text(0.5, 25.6, "", fontsize=12, color=BALL_C, fontweight="bold", va="bottom")
    clk = ax.text(HALF_L, 25.6, "", fontsize=9.5, color=MUTED, ha="right", va="bottom")
    call = ax.text(0.5, -25.4, "", fontsize=10, color=INK, va="top", fontweight="bold", linespacing=1.4)
    shring = ax.add_patch(patches.Circle((0, 0), 1.9, fill=False, ec=BAD, lw=2.2, ls=(0, (3, 2)), zorder=7))
    shlab = ax.text(0, 0, "shooter", fontsize=8, color=BAD, fontweight="bold", ha="center", va="top", zorder=7)

    w = 0.36
    b0 = axb.bar(np.arange(5) - w / 2, np.zeros(5), w, color="white", ec=OFF_C, lw=1.3, label="G (who)")
    b1 = axb.bar(np.arange(5) + w / 2, np.zeros(5), w, color=OFF_C, label="penalized G (who × how well)")
    axb.axhline(1, color=MUTED, lw=0.8, ls="--")
    axb.set_ylim(0, 2.1); axb.set_xticks(range(5), [f"#{j}" for j in off_j], color=OFF_C)
    axb.set_title("Coverage on each attacker", loc="left", fontsize=10.5, color=INK)
    axb.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    btxt = [axb.text(k + w / 2, 0, "", ha="center", va="bottom", fontsize=8, color=INK) for k in range(5)]

    def timeline(a, y, lab, col, ylim):
        a.plot(t, y, color="#e2e8f0", lw=1.5)
        ln, = a.plot([], [], color=col, lw=2)
        dot = a.scatter([], [], color=col, s=18, zorder=5)
        a.set_xlim(t[0], t[-1]); a.set_ylim(*ylim)
        a.set_title(lab, loc="left", fontsize=10, color=INK)
        for tt, txt in ((0, "screen"), (x.t_res, "settled"), ((f_shot - f0) / 25, "shot")):
            a.axvline(tt, color=MUTED, lw=0.8, ls=":")
            a.text(tt, ylim[1], txt, fontsize=7.5, color=MUTED, ha="center", va="bottom")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(labelsize=8)
        return ln, dot

    Ht = np.array([s["Ht"] for s in S]); hole = np.array([s["hole"] for s in S]); hole0 = np.array([s["hole0"] for s in S])
    lh, dh = timeline(axh, Ht, "Split attention (team entropy): low = defense has committed", DEF_C, (0, max(0.9, Ht.max() * 1.1)))
    axo.plot(t, hole0, color=OFF_C, lw=1, ls="--", alpha=0.6)
    axo.text(t[-1], hole0[-1], " plain hole", fontsize=7.5, color=OFF_C, va="center", ha="right")
    lo, do = timeline(axo, hole, "Penalized hole: open attention left on off-ball men", BAD, (0, max(1.8, hole.max() * 1.1)))
    axo.set_xlabel("seconds from the screen", fontsize=8.5, color=MUTED)

    def label(f):
        if abs(f - f0) <= 12:
            return f"SCREEN  #{off_j[sc]} for #{off_j[bh]}"
        if f_shot <= f <= f_shot + 25:
            return f"SHOT  #{off_j[k_sh]} {nm[off[k_sh]][1]} — {'made' if shot['outcome'] else 'missed'}"
        for p in ev["passes"]:
            if p["chanceId"] == ch["id"] and p["startFrame"] <= f <= p["endFrame"]:
                return f"PASS  → #{nm.get(p['receiverId'], ('?', ''))[0]}"
        return ""

    def upd(i):
        s = S[i]
        O, D, mu, P, q, G, Ge = s["O"], s["D"], s["mu"], s["P"], s["q"], s["G"], s["Ge"]
        for j in range(5):
            for k in range(5):
                ln = links[j][k]
                if P[j, k] > 0.06:
                    ln.set_data([D[j, 0], O[k, 0]], [D[j, 1], O[k, 1]]); ln.set_linewidth(0.4 + 4 * P[j, k])
                    ln.set_alpha(min(0.85, 0.12 + P[j, k]))
                else:
                    ln.set_data([], [])
            k = int(P[j].argmax())
            disp[j].set_data([D[j, 0], mu[k, 0]], [D[j, 1], mu[k, 1]]); disp[j].set_color(Q_CMAP(q[j, k]))
        for k in range(5):
            halo0[k].center = O[k]; halo0[k].set_radius(2.6 * np.sqrt(max(G[k], 1e-3)))
            halo[k].center = O[k]; halo[k].set_radius(2.6 * np.sqrt(max(Ge[k], 1e-3)))
            olab[k].set_position(O[k]); dlab[k].set_position(D[k]); dlab[k].set_color("white" if s["Hd"][k] > 0.6 else INK)
            glab[k].set_position(O[k] + [1.4, 1.4]); glab[k].set_text(f"{G[k]:.2f}→{Ge[k]:.2f}")
            glab[k].set_color(BAD if (G[k] - Ge[k] > 0.35 and k != s["h"]) else OFF_C)
            b0[k].set_height(G[k]); b1[k].set_height(Ge[k])
            b1[k].set_color(BAD if (Ge[k] < 0.6 and k != s["h"]) else OFF_C)
            btxt[k].set_position((k + w / 2, Ge[k] + 0.03)); btxt[k].set_text(f"{Ge[k]:.2f}")
        mus.set_offsets(mu); att.set_offsets(O); dsc.set_offsets(D); dsc.set_array(s["Hd"])
        bl.set_offsets(s["B"][None]); bl.set_sizes([40 + 6 * max(s["z"], 0)])
        hring.center = O[s["h"]]
        shring.center = O[k_sh]; shlab.set_position(O[k_sh] - [0, 2.1])
        lh.set_data(t[:i + 1], Ht[:i + 1]); dh.set_offsets([[t[i], Ht[i]]])
        lo.set_data(t[:i + 1], hole[:i + 1]); do.set_offsets([[t[i], hole[i]]])
        ev_txt.set_text(label(s["f"]))
        clk.set_text(f"{t[i]:+.1f} s from screen")
        if t[i] >= x.t_res:
            ks = k_sh
            call.set_text(f"Defense has committed (split attention {Ht[i]:.2f}), but #{off_j[ks]} is covered {G[ks]:.2f} on G\n"
                          f"and only {Ge[ks]:.2f} once you count how far out of position his defenders are.")
        else:
            call.set_text("")
        return []

    stem = f"late_{pick_id}"
    if still:
        k = int(np.argmin(np.abs(t - x.t_res - 0.3)))
        upd(k); fig.savefig(ANIM / f"{stem}.png", dpi=110)
    anim = animation.FuncAnimation(fig, upd, frames=list(range(len(S))) + [len(S) - 1] * 12, blit=False)
    anim.save(ANIM / f"{stem}.gif", writer=animation.PillowWriter(fps=25 // STEP), dpi=85)
    plt.close(fig)
    print("wrote", ANIM / f"{stem}.gif", len(S), "frames")


if __name__ == "__main__":
    ids = [a for a in sys.argv[1:] if not a.startswith("--")] or ["pick-191313-3-78"]
    for p in ids:
        animate(p, "--still" in sys.argv)
