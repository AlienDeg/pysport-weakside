"""Soft defensive assignment.

Franks et al. (2015) guarding point
mu_k = g_o * O_k + g_b * Ball + g_h * Hoop, P(j guards k) = softmax_k(-|D_j - mu_k|^2 / 2 s^2),
fitted on SkillCorner matchup intervals (supervised, leave-one-game-out).

Outputs per sampled live frontcourt frame: 5x5 P matrix -> attacker guard mass G_k = sum_j P_jk,
defender entropy H_j. Saved for the downstream tests.
"""
import numpy as np
import pandas as pd
from common import GAMES, OUT, ball, events, hoop_of, players
from scipy import optimize

STEP = 5


def frames_for_game(g):
    """Rows: frame, off ids (5), def ids (5), positions, ball, hoop, matchup target per defender."""
    ev = events(g)
    PL, B = players(g), ball(g)
    M = {}
    for m in ev["matchups"]:
        M.setdefault(m["chanceId"], []).append(m)
    out = []
    for c in ev["chances"]:
        f0 = c.get("frontcourtFrame")
        if f0 is None or c["id"] not in M:
            continue
        H = hoop_of(g, c["possessionId"])
        off, dfn = c["offPlayerIds"], c["defPlayerIds"]
        if len(off) != 5 or len(dfn) != 5:
            continue
        for f in range(f0, c["endFrame"] + 1, STEP):
            try:
                O = np.stack([PL[p][f] for p in off]); D = np.stack([PL[p][f] for p in dfn])
            except (KeyError, IndexError):
                continue
            if np.isnan(O).any() or np.isnan(D).any() or f >= len(B) or np.isnan(B[f]).any():
                continue
            tgt = np.full(5, -1)
            for m in M[c["id"]]:
                if m["startFrame"] <= f <= m["endFrame"] and m["defPlayerId"] in dfn and m["offPlayerId"] in off:
                    tgt[dfn.index(m["defPlayerId"])] = off.index(m["offPlayerId"])
            out.append(dict(game_id=g, chance_id=c["id"], frame=f, off=off, dfn=dfn, O=O, D=D,
                            Bxy=B[f, :2], H=H, tgt=tgt))
    return out


def probs(theta, O, D, Bxy, H):
    """theta = (logit-ish raw weights for o, b, h; log sigma). Returns P[j, k] (defender rows)."""
    w = np.exp(theta[:3]); w = w / w.sum()
    mu = w[0] * O + w[1] * Bxy[..., None, :] + w[2] * H[..., None, :]          # (..., 5, 2)
    d2 = ((D[..., :, None, :] - mu[..., None, :, :]) ** 2).sum(-1)             # (..., 5 def, 5 off)
    s2 = np.exp(2 * theta[3])
    u = -d2 / (2 * s2)
    u -= u.max(-1, keepdims=True)
    e = np.exp(u)
    return e / e.sum(-1, keepdims=True)


def stack(rows):
    return (np.stack([r["O"] for r in rows]), np.stack([r["D"] for r in rows]),
            np.stack([r["Bxy"] for r in rows]), np.stack([r["H"] for r in rows]),
            np.stack([r["tgt"] for r in rows]))


def nll(theta, O, D, Bxy, H, T):
    P = probs(theta, O, D, Bxy, H)
    m = T >= 0
    p = np.take_along_axis(P, np.where(m, T, 0)[..., None], -1)[..., 0]
    return -np.log(np.clip(p[m], 1e-12, 1)).mean()


def fit(rows):
    args = stack(rows)
    x0 = np.array([np.log(0.6), np.log(0.1), np.log(0.3), np.log(3.0)])
    return optimize.minimize(nll, x0, args=args, method="Nelder-Mead", options=dict(maxiter=2000)).x


if __name__ == "__main__":
    rows = {g: frames_for_game(g) for g in GAMES}
    print({g: len(v) for g, v in rows.items()})
    res, thetas = [], {}
    for g in GAMES:
        tr = [r for h in GAMES if h != g for r in rows[h]]
        th = fit(tr)
        thetas[g] = th
        O, D, Bxy, H, T = stack(rows[g])
        P = probs(th, O, D, Bxy, H)
        m = T >= 0
        acc = (P.argmax(-1) == T)[m].mean()
        near = (((D[:, :, None] - O[:, None]) ** 2).sum(-1).argmin(-1) == T)[m].mean()
        w = np.exp(th[:3]); w /= w.sum()
        res.append(dict(game=g, n=int(m.sum()), top1=acc, nearest_top1=near, nll=nll(th, O, D, Bxy, H, T),
                        g_off=w[0], g_ball=w[1], g_hoop=w[2], sigma=np.exp(th[3])))
    res = pd.DataFrame(res)
    print(res.round(3).to_string(index=False))
    print("mean top1", res.top1.mean().round(3), "vs nearest attacker", res.nearest_top1.mean().round(3))

    out = []
    for g in GAMES:
        O, D, Bxy, H, T = stack(rows[g])
        P = probs(thetas[g], O, D, Bxy, H)
        G = P.sum(1)                                           # guard mass per attacker
        Hj = -(P * np.log(np.clip(P, 1e-12, 1))).sum(-1)       # defender entropy
        for i, r in enumerate(rows[g]):
            out.append(dict(game_id=g, chance_id=r["chance_id"], frame=r["frame"], off=r["off"], dfn=r["dfn"],
                            P=P[i].ravel().tolist(), G=G[i].tolist(), Hdef=Hj[i].tolist()))
    pd.DataFrame(out).to_pickle(OUT / "assignment_frames.pkl")
    res.to_csv(OUT / "assignment_fit.csv", index=False)
