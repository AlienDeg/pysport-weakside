"""Animations of the soft defensive assignment (fitted in assignment.py).

    ../../.venv/bin/python animate_assignment.py [--n 2] [--still]      # also --pnr, --coach

explainer.gif (synthetic drive), open_<game>_<frame>.gif (passes to the least-guarded teammate),
help_<game>_<frame>.gif (highest defender entropy). Parameters = mean of the LOGO fits.
Writes outputs/animations/*.gif (and a .png still per play with --still).
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import DATA, GAMES, OUT, ball, events, hoop_of, players  # noqa: E402
from matplotlib import animation, colors, patches  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

ANIM = OUT / "animations"
ANIM.mkdir(exist_ok=True)
fit = pd.read_csv(OUT / "assignment_fit.csv")
W = fit[["g_off", "g_ball", "g_hoop"]].mean().to_numpy()
SIG = fit.sigma.mean()
HOOP = np.array([40.75, 0.0])

HALF_L, HALF_W, THREE_R, CORNER_Y, PAINT_L, PAINT_HW = 45.93, 24.61, 22.15, 21.65, 19.03, 8.04
OFF_C, DEF_C, BALL_C, INK, MUTED = "#2b6cb0", "#c53030", "#dd6b20", "#1a202c", "#718096"
ENT_CMAP = colors.LinearSegmentedColormap.from_list("ent", ["#fff5f5", "#e53e3e", "#63171b"])
ENT_NORM = colors.Normalize(0, np.log(3))
P_CMAP = colors.LinearSegmentedColormap.from_list("p", ["#ffffff", "#4a5568", "#1a202c"])
STEP = 2  # draw every 2nd frame -> 12.5 fps


def assign(O, D, B, H):
    """P[j, k] = P(defender j guards attacker k), plus the guarding points mu_k."""
    mu = W[0] * O + W[1] * B + W[2] * H
    d2 = ((D[:, None] - mu[None]) ** 2).sum(-1)
    u = -d2 / (2 * SIG ** 2)
    e = np.exp(u - u.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True), mu


def entropy(P):
    return -(P * np.log(np.clip(P, 1e-12, 1))).sum(-1)


def draw_court(ax):
    lw, c = 1.2, "#a0aec0"
    ax.add_patch(patches.Rectangle((0, -HALF_W), HALF_L, 2 * HALF_W, fill=False, lw=lw, ec=c))
    ax.add_patch(patches.Rectangle((HALF_L - PAINT_L, -PAINT_HW), PAINT_L, 2 * PAINT_HW, fill=True, fc="#f7fafc",
                                   lw=lw, ec=c))
    ax.add_patch(patches.Circle((HALF_L - PAINT_L, 0), 5.9, fill=False, lw=lw, ec=c))
    a = np.degrees(np.arcsin(CORNER_Y / THREE_R))
    ax.add_patch(patches.Arc(HOOP, 2 * THREE_R, 2 * THREE_R, theta1=180 - a, theta2=180 + a, lw=lw, ec=c))
    xa = HOOP[0] - THREE_R * np.cos(np.radians(a))
    for s in (-1, 1):
        ax.plot([xa, HALF_L], [s * CORNER_Y] * 2, color=c, lw=lw)
    ax.add_patch(patches.Circle(HOOP, 0.75, fill=False, lw=1.6, ec=BALL_C))
    ax.plot([HALF_L - 4, HALF_L - 4], [-3, 3], color=c, lw=2.5)
    ax.add_patch(patches.Circle((0, 0), 5.9, fill=False, lw=lw, ec=c))
    ax.set_xlim(-1, HALF_L + 1); ax.set_ylim(-HALF_W - 1, HALF_W + 1)
    ax.set_aspect("equal"); ax.axis("off")


# --------------------------------------------------------------------------------------------- explainer
def explainer(still=False, coach=False):
    n = 90
    t = np.linspace(0, 1, n)
    s = np.clip((t - 0.15) / 0.55, 0, 1); s = s * s * (3 - 2 * s)   # drive, smooth step
    B = np.stack([22 + 13 * s, 12 - 9 * s], 1)                        # ball handler drives from the wing
    A = np.tile([44.0, -21.5], (n, 1))                                 # corner shooter stays put
    h = np.clip((t - 0.25) / 0.5, 0, 1); h = h * h * (3 - 2 * h)
    X = np.stack([41.0 - 4.5 * h, -16.5 + 12.5 * h], 1)               # his defender sags into the lane
    O = np.stack([A, B], 1)
    PX = np.zeros((n, 2)); MU = np.zeros((n, 2, 2))
    for i in range(n):
        P, MU[i] = assign(O[i], X[i][None], B[i], HOOP)
        PX[i] = P[0]
    Hx = entropy(PX)

    fig = plt.figure(figsize=(12, 6.2), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], height_ratios=[1, 1], wspace=0.15, hspace=0.45, top=0.76, bottom=0.08)
    ax = fig.add_subplot(gs[:, 0]); draw_court(ax); ax.set_xlim(12, HALF_L + 1)
    axb = fig.add_subplot(gs[0, 1]); axe = fig.add_subplot(gs[1, 1])
    fig.suptitle("Who is this defender really guarding?" if coach else
                 "How soft assignment works: who is this defender guarding?", x=0.06, ha="left", fontsize=14,
                 color=INK, fontweight="bold")
    fig.text(0.06, 0.905, "Each × is where a defender of that player normally stands: on his man, sagged toward the "
             "rim, shaded to the ball.\nThe closer X is to a ×, the more he is guarding that man." if coach else
             f"guarding point  μ = {W[0]:.2f}·attacker + {W[1]:.2f}·ball + {W[2]:.2f}·hoop     "
             f"P(X guards k) ∝ exp(−|X − μₖ|² / 2σ²),  σ = {SIG:.1f} ft", fontsize=10.5, color=MUTED,
             va="top" if coach else "baseline")

    tri = [ax.plot([], [], color=c, lw=0.8, ls=":", alpha=0.8)[0] for c in (OFF_C, OFF_C)]
    circ = [ax.add_patch(patches.Circle((0, 0), SIG, fill=True, fc=OFF_C, alpha=0.07, ec=OFF_C, lw=0.8, ls="--"))
            for _ in range(2)]
    mus = ax.scatter([0, 0], [0, 0], marker="X", s=90, c=OFF_C, edgecolors="white", zorder=5)
    links = [ax.plot([], [], color=INK, solid_capstyle="round", zorder=3)[0] for _ in range(2)]
    att = ax.scatter([0, 0], [0, 0], s=330, c=OFF_C, edgecolors="white", lw=1.5, zorder=6)
    dfn = ax.scatter([0], [0], s=330, c=[0.0], edgecolors=DEF_C, lw=2, zorder=6, cmap=ENT_CMAP, norm=ENT_NORM)
    bl = ax.scatter([0], [0], s=70, c=BALL_C, edgecolors="white", zorder=7)
    lab = [ax.text(0, 0, k, color="white", ha="center", va="center", fontsize=9, fontweight="bold", zorder=8)
           for k in ("A", "B", "X")]
    mlab = [ax.text(0, 0, f"{k}'s spot" if coach else f"μ{k}", color=OFF_C, fontsize=9, zorder=8) for k in ("A", "B")]
    cap = fig.text(0.06, 0.835 if coach else 0.86, "", fontsize=10.5, color=INK, va="top")

    bars = axb.barh([1, 0], [0, 0], color=[OFF_C, OFF_C], height=0.55)
    axb.set_yticks([1, 0], ["staying home\non A (corner)", "helping\non B (driver)"] if coach else
                   ["X → A (corner)", "X → B (driver)"]); axb.set_xlim(0, 1)
    if coach:
        axb.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    axb.set_title("Where is X's attention?" if coach else "P(defender X guards …)", loc="left", fontsize=11,
                  color=INK)
    btxt = [axb.text(0, y, "", va="center", fontsize=10, color=INK) for y in (1, 0)]
    for sp in ("top", "right"):
        axb.spines[sp].set_visible(False); axe.spines[sp].set_visible(False)
    axe.set_xlim(0, t[-1] * 4); axe.set_ylim(0, np.log(2) * 1.15)
    axe.axhline(np.log(2), color=MUTED, lw=0.8, ls="--")
    axe.text(0.05, np.log(2) * 1.02, "fully split: 50/50 between two men" if coach else
             "ln 2 = split evenly between two men", fontsize=9, color=MUTED, va="bottom")
    axe.set_title("Defender's split attention" if coach else "X's entropy (0 = locked on one man)", loc="left",
                  fontsize=11, color=INK)
    if coach:
        axe.set_yticks([0, np.log(2) / 2, np.log(2)], ["locked on\nhis man", "", "split"])
    axe.set_xlabel("seconds", color=MUTED)
    eline, = axe.plot([], [], color=DEF_C, lw=2)

    def phase(i):
        if coach:
            if t[i] < 0.2:
                return "X is home on A in the corner: attention 100% on his man."
            if t[i] < 0.75:
                return "B drives. X sags into the lane to help, now between A and B: his attention is split."
            return "X has committed to the drive: he's guarding B now. Nobody is on A — kick it to the corner."
        if t[i] < 0.2:
            return "X sits near his man A in the corner:\nhis distance to μA is small → P(X→A) ≈ 1."
        if t[i] < 0.75:
            return "B drives. X sags into the lane to help.\nNow he is between μA and μB: P splits, entropy rises."
        return "X is closer to μB than to μA:\nthe model says he has left A. A's guard mass drops → A is open."

    def upd(i):
        P = PX[i]
        for k in range(2):
            tri[k].set_data([O[i, k, 0], MU[i, k, 0]], [O[i, k, 1], MU[i, k, 1]])
            circ[k].center = MU[i, k]
            links[k].set_data([X[i, 0], O[i, k, 0]], [X[i, 1], O[i, k, 1]])
            links[k].set_linewidth(0.3 + 5 * P[k]); links[k].set_alpha(max(P[k], 0.05))
            mlab[k].set_position(MU[i, k] + [0.8, -1.8])
            bars[k].set_width(P[k]); btxt[k].set_position((min(P[k], 0.82) + 0.02, 1 - k))
            btxt[k].set_text(f"{100 * P[k]:.0f}%" if coach else f"{P[k]:.2f}")
        mus.set_offsets(MU[i]); att.set_offsets(O[i]); dfn.set_offsets(X[i][None]); dfn.set_array(np.array([Hx[i]]))
        bl.set_offsets(B[i] + [0.9, 0.9])
        for k, xy in enumerate([A[i], B[i], X[i]]):
            lab[k].set_position(xy)
        cap.set_text(phase(i))
        eline.set_data(t[:i + 1] * 4, Hx[:i + 1])
        return []

    path = ANIM / ("explainer_coaches.gif" if coach else "explainer.gif")
    if still:
        upd(int(0.6 * n)); fig.savefig(path.with_suffix(".png"), dpi=110)
    anim = animation.FuncAnimation(fig, upd, frames=list(range(n)) + [n - 1] * 15, blit=False)
    anim.save(path, writer=animation.PillowWriter(fps=20), dpi=90)
    plt.close(fig)
    print("wrote", path)


# --------------------------------------------------------------------------------------------- real plays
def names(g):
    gd = pd.read_json(DATA / g / f"{g}_game_data.json", typ="series")
    out = {}
    for team in ("homeTeam", "awayTeam"):
        for p in gd[team]["players"]:
            out[p["playerId"]] = (p["jersey"], p["lastName"])
    return out


def state(g, c, f, PL, Bl):
    O = np.stack([PL[p][f] for p in c["offPlayerIds"]]); D = np.stack([PL[p][f] for p in c["defPlayerIds"]])
    if np.isnan(O).any() or np.isnan(D).any() or np.isnan(Bl[f]).any():
        return None
    H = hoop_of(g, c["possessionId"])
    flip = -1.0 if H[0] < 0 else 1.0   # rotate 180 deg so the hoop is always on the right
    return O * flip, D * flip, Bl[f, :2] * flip, Bl[f, 2]


def pick_open_passes(g, n):
    """Passes (led to a shot) to the least-guarded teammate who was NOT the one farthest from a defender."""
    ev, PL, Bl = events(g), players(g), ball(g)
    ch = {c["id"]: c for c in ev["chances"]}
    out = []
    for p in ev["passes"]:
        c = ch.get(p["chanceId"])
        if (not p["complete"] or p["inbounds"] or not p["ledToShot"] or c is None or c.get("frontcourtFrame") is None
                or p["startFrame"] < c["frontcourtFrame"] or len(c["offPlayerIds"]) != 5 or len(c["defPlayerIds"]) != 5
                or p["receiverId"] not in c["offPlayerIds"] or p["passerId"] not in c["offPlayerIds"]):
            continue
        st = state(g, c, p["startFrame"], PL, Bl)
        if st is None:
            continue
        O, D, B, _ = st
        P, _ = assign(O, D, B, HOOP)
        G = P.sum(0)
        cdd = np.linalg.norm(O[:, None] - D[None], axis=-1).min(1)
        mates = [k for k, q in enumerate(c["offPlayerIds"]) if q != p["passerId"]]
        r = c["offPlayerIds"].index(p["receiverId"])
        gm = sorted(G[mates])
        if G[r] == gm[0] and cdd[r] < max(cdd[mates]) and np.linalg.norm(O[r] - HOOP) < 26:
            shot = next((s for s in ev["shots"] if s["chanceId"] == c["id"] and s["startFrame"] >= p["endFrame"]), None)
            if shot is None or shot["startFrame"] - p["endFrame"] > 75:
                continue
            out.append(dict(game=g, chance=c, frame=p["startFrame"], score=gm[1] - gm[0],
                            start=max(c["frontcourtFrame"], p["startFrame"] - 90), end=shot["startFrame"] + 20,
                            title=f"Pass to the least-guarded man (G={G[r]:.2f}; next lowest {gm[1]:.2f})"))
    return sorted(out, key=lambda d: -d["score"])[:n]


def pick_help(n):
    """Highest sustained defender entropy in chances that end in a shot (from assignment_frames.pkl)."""
    fr = pd.read_pickle(OUT / "assignment_frames.pkl")
    fr["hmax"] = fr.Hdef.map(max)
    fr["hroll"] = fr.groupby(["game_id", "chance_id"]).hmax.transform(lambda s: s.rolling(5, center=True).mean())
    best = fr.sort_values("hroll", ascending=False).drop_duplicates("game_id").head(n)
    out = []
    for _, r in best.iterrows():
        ev = events(r.game_id)
        c = next(c for c in ev["chances"] if c["id"] == r.chance_id)
        out.append(dict(game=r.game_id, chance=c, frame=int(r.frame), score=r.hroll,
                        start=max(c["frontcourtFrame"], int(r.frame) - 100), end=min(c["endFrame"], int(r.frame) + 75),
                        title=f"Help defense: a defender split between two men (entropy {r.hroll:.2f})"))
    return out


def animate_play(play, tag, still=False):
    g, c = play["game"], play["chance"]
    ev, PL, Bl, nm = events(g), players(g), ball(g), names(g)
    off, dfn = c["offPlayerIds"], c["defPlayerIds"]
    frames = [f for f in range(play["start"], play["end"] + 1, STEP) if state(g, c, f, PL, Bl) is not None]
    S = [state(g, c, f, PL, Bl) for f in frames]
    PP = [assign(O, D, B, HOOP) for O, D, B, _ in S]
    # order defenders so the first frame's assignment sits on the diagonal
    _, perm = linear_sum_assignment(-PP[0][0])
    drow = np.argsort(perm)                       # drow[k] = defender shown in row k
    touches = sorted((t for t in ev["touches"] if t["chanceId"] == c["id"]), key=lambda t: t["startFrame"])
    passes = [p for p in ev["passes"] if p["chanceId"] == c["id"]]
    shots = [s for s in ev["shots"] if s["chanceId"] == c["id"]]
    mtch = [m for m in ev["matchups"] if m["chanceId"] == c["id"]]

    picks = [k for k in ev["picks"] if k["chanceId"] == c["id"]]

    def label(f):
        for k in picks:
            if abs(f - k["frame"]) <= 12:
                return f"SCREEN  #{nm[k['screenerId']][0]} for #{nm[k['ballhandlerId']][0]}"
        for s in shots:
            if s["startFrame"] <= f <= s["startFrame"] + 25:
                return f"SHOT  #{nm[s['shooterId']][0]} {nm[s['shooterId']][1]}"
        for p in passes:
            if p["startFrame"] <= f <= p["endFrame"]:
                return f"PASS  → #{nm.get(p['receiverId'], ('?', ''))[0]} {nm.get(p['receiverId'], ('', ''))[1]}"
        return ""

    def holder(f):
        h = [t["playerId"] for t in touches if t["startFrame"] <= f <= t["endFrame"]]
        return h[0] if h else None

    def sc_match(f):
        return {m["defPlayerId"]: m["offPlayerId"] for m in mtch if m["startFrame"] <= f <= m["endFrame"]}

    fig = plt.figure(figsize=(13, 6.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[1.25, 1], wspace=0.22, hspace=0.42, top=0.84, bottom=0.07)
    ax = fig.add_subplot(gs[:, 0]); draw_court(ax); ax.set_xlim(-1, HALF_L + 1)
    axp = fig.add_subplot(gs[0, 1]); axg = fig.add_subplot(gs[1, 1])
    fig.suptitle(play["title"], x=0.04, ha="left", fontsize=13.5, color=INK, fontweight="bold")
    fig.text(0.04, 0.905, f"game {g} · period {c['period']} · lines = P(defender → attacker), dark defenders = split "
             "attention, × = guarding point μ, halo = guard mass G", fontsize=9.5, color=MUTED)

    off_j = [nm.get(p, ("?", ""))[0] for p in off]
    def_j = [nm.get(p, ("?", ""))[0] for p in dfn]
    links = [[ax.plot([], [], color=INK, solid_capstyle="round", zorder=3)[0] for _ in range(5)] for _ in range(5)]
    halos = [ax.add_patch(patches.Circle((0, 0), 1, fc=OFF_C, alpha=0.13, ec="none", zorder=2)) for _ in range(5)]
    mus = ax.scatter(np.zeros(5), np.zeros(5), marker="x", s=40, c=OFF_C, lw=1.6, zorder=4)
    mu_ln = [ax.plot([], [], color=OFF_C, lw=0.7, ls=":", zorder=3)[0] for _ in range(5)]
    att = ax.scatter(np.zeros(5), np.zeros(5), s=300, c=OFF_C, edgecolors="white", lw=1.5, zorder=6)
    dsc = ax.scatter(np.zeros(5), np.zeros(5), s=300, c=np.zeros(5), cmap=ENT_CMAP, norm=ENT_NORM,
                     edgecolors=DEF_C, lw=2, zorder=6)
    bl = ax.scatter([0], [0], s=60, c=BALL_C, edgecolors="white", zorder=8)
    olab = [ax.text(0, 0, j, color="white", ha="center", va="center", fontsize=8, fontweight="bold", zorder=7)
            for j in off_j]
    dlab = [ax.text(0, 0, j, color=INK, ha="center", va="center", fontsize=8, fontweight="bold", zorder=7)
            for j in def_j]
    glab = [ax.text(0, 0, "", color=OFF_C, fontsize=8, zorder=7) for _ in range(5)]
    ev_txt = ax.text(0.5, 25.6, "", fontsize=12, color=BALL_C, fontweight="bold", va="bottom")
    clk = ax.text(HALF_L, 25.6, "", fontsize=9.5, color=MUTED, ha="right", va="bottom")
    hring = ax.add_patch(patches.Circle((0, 0), 1.35, fill=False, ec=BALL_C, lw=2, zorder=7))

    im = axp.imshow(np.zeros((5, 5)), cmap=P_CMAP, vmin=0, vmax=1)
    axp.set_xticks(range(5), [f"#{j}" for j in off_j], color=OFF_C)
    axp.set_yticks(range(5), [f"#{def_j[d]}" for d in drow], color=DEF_C)
    axp.set_title("P(defender row guards attacker column)", loc="left", fontsize=10.5, color=INK)
    axp.tick_params(length=0)
    cell_txt = [[axp.text(k, r, "", ha="center", va="center", fontsize=8) for k in range(5)] for r in range(5)]
    boxes = [axp.add_patch(patches.Rectangle((-0.5, -0.5), 1, 1, fill=False, ec=BALL_C, lw=2)) for _ in range(5)]
    axp.text(0, -0.13, "orange box = SkillCorner matchup", transform=axp.transAxes, fontsize=8.5, color=BALL_C,
             va="top")

    bars = axg.bar(range(5), np.zeros(5), color=OFF_C, width=0.6)
    axg.axhline(1, color=MUTED, lw=0.8, ls="--")
    axg.text(4.45, 1.03, "one defender's worth", fontsize=8.5, color=MUTED, ha="right", va="bottom")
    axg.set_ylim(0, 2.2); axg.set_xticks(range(5), [f"#{j}" for j in off_j], color=OFF_C)
    axg.set_title("Guard mass G = column sum (low = being left)", loc="left", fontsize=10.5, color=INK)
    for sp in ("top", "right"):
        axg.spines[sp].set_visible(False)
    gtxt = [axg.text(k, 0, "", ha="center", va="bottom", fontsize=8.5, color=INK) for k in range(5)]

    def upd(i):
        f = frames[i]
        O, D, B, z = S[i]
        P, mu = PP[i]
        G, Hd = P.sum(0), entropy(P)
        for j in range(5):
            for k in range(5):
                ln = links[j][k]
                if P[j, k] > 0.06:
                    ln.set_data([D[j, 0], O[k, 0]], [D[j, 1], O[k, 1]]); ln.set_linewidth(0.4 + 4.5 * P[j, k])
                    ln.set_alpha(min(1, 0.15 + P[j, k]))
                else:
                    ln.set_data([], [])
        for k in range(5):
            halos[k].center = O[k]; halos[k].set_radius(2.6 * np.sqrt(G[k]))
            mu_ln[k].set_data([O[k, 0], mu[k, 0]], [O[k, 1], mu[k, 1]])
            olab[k].set_position(O[k]); glab[k].set_position(O[k] + [1.2, 1.2]); glab[k].set_text(f"{G[k]:.2f}")
            dlab[k].set_position(D[k]); dlab[k].set_color("white" if Hd[k] > 0.6 else INK)
            bars[k].set_height(G[k]); bars[k].set_color(OFF_C if G[k] >= 0.5 else "#90cdf4")
            gtxt[k].set_position((k, G[k] + 0.03)); gtxt[k].set_text(f"{G[k]:.2f}")
        mus.set_offsets(mu); att.set_offsets(O); dsc.set_offsets(D); dsc.set_array(Hd)
        bl.set_offsets(B[None]); bl.set_sizes([40 + 6 * max(z, 0)])
        h = holder(f)
        if h in off:
            hring.center = O[off.index(h)]; hring.set_visible(True)
        else:
            hring.set_visible(False)
        im.set_data(P[drow])
        for r in range(5):
            for k in range(5):
                v = P[drow[r], k]
                cell_txt[r][k].set_text(f"{v:.2f}" if v >= 0.05 else "")
                cell_txt[r][k].set_color("white" if v > 0.5 else INK)
        scm = sc_match(f)
        for r in range(5):
            o = scm.get(dfn[drow[r]])
            if o in off:
                boxes[r].set_xy((off.index(o) - 0.5, r - 0.5)); boxes[r].set_visible(True)
            else:
                boxes[r].set_visible(False)
        ev_txt.set_text(label(f))
        sec = (f - frames[0]) / 25
        clk.set_text(f"t = {sec:4.1f} s")
        return []

    stem = f"{tag}_{g}_{play['frame']}"
    if still:
        k = int(np.argmin(np.abs(np.array(frames) - play["frame"])))
        upd(k); fig.savefig(ANIM / f"{stem}.png", dpi=110)
    anim = animation.FuncAnimation(fig, upd, frames=list(range(len(frames))) + [len(frames) - 1] * 10, blit=False)
    anim.save(ANIM / f"{stem}.gif", writer=animation.PillowWriter(fps=25 // STEP), dpi=85)
    plt.close(fig)
    print("wrote", ANIM / f"{stem}.gif", f"({len(frames)} frames)")


def pick_pnr(kind, n):
    """Picks where the screener scores off the ball handler's pass. roll: shot <= 10 ft from the rim;
    pop: jumper >= 16 ft. Ranked by the screener's lowest guard mass between the screen and the pass."""
    out = []
    for g in GAMES:
        ev, PL, Bl, nm = events(g), players(g), ball(g), names(g)
        ch = {c["id"]: c for c in ev["chances"]}
        for k in ev["picks"]:
            c = ch.get(k["chanceId"])
            if c is None or len(c["offPlayerIds"]) != 5 or len(c["defPlayerIds"]) != 5 or k["handoffPick"]:
                continue
            ps = [p for p in ev["passes"] if p["chanceId"] == c["id"] and p["passerId"] == k["ballhandlerId"]
                  and p["receiverId"] == k["screenerId"] and p["complete"] and 0 <= p["startFrame"] - k["frame"] <= 100]
            if not ps:
                continue
            p = ps[0]
            sh = [s for s in ev["shots"] if s["chanceId"] == c["id"] and s["shooterId"] == k["screenerId"]
                  and 0 <= s["startFrame"] - p["endFrame"] <= 50 and s["outcome"] is True]
            if not sh:
                continue
            s = sh[0]
            st = state(g, c, s["startFrame"], PL, Bl)
            if st is None:
                continue
            r = c["offPlayerIds"].index(k["screenerId"])
            dist = np.linalg.norm(st[0][r] - HOOP)
            if (kind == "roll" and dist > 10) or (kind == "pop" and dist < 16):
                continue
            Gs = []
            for f in range(k["frame"], p["startFrame"] + 1, 2):
                st2 = state(g, c, f, PL, Bl)
                if st2 is not None:
                    Gs.append(assign(*st2[:3], HOOP)[0].sum(0)[r])
            if not Gs:
                continue
            out.append(dict(game=g, chance=c, frame=p["startFrame"], score=-min(Gs),
                            start=max(c.get("frontcourtFrame") or c["startFrame"], k["frame"] - 60),
                            end=s["startFrame"] + 25,
                            title=f"Pick-and-{kind}: #{nm[k['ballhandlerId']][0]} {nm[k['ballhandlerId']][1]} → screener "
                                  f"#{nm[k['screenerId']][0]} {nm[k['screenerId']][1]} scores "
                                  f"(screener G min {min(Gs):.2f}; {k['scrDefType']} coverage)"))
    print(kind, "candidates:", len(out))
    return sorted(out, key=lambda d: -d["score"])[:n]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--still", action="store_true")
    ap.add_argument("--coach", action="store_true", help="only the coach-language explainer")
    ap.add_argument("--pnr", action="store_true", help="only the pick-and-roll / pick-and-pop plays")
    a = ap.parse_args()
    if a.coach:
        explainer(a.still, coach=True)
        raise SystemExit
    if a.pnr:
        for kind in ("roll", "pop"):
            for p in pick_pnr(kind, a.n):
                animate_play(p, kind, a.still)
        raise SystemExit
    explainer(a.still)
    opens = sorted((p for g in GAMES for p in pick_open_passes(g, 1)), key=lambda d: -d["score"])[:a.n]
    for p in opens:
        animate_play(p, "open", a.still)
    for p in pick_help(a.n):
        animate_play(p, "help", a.still)
