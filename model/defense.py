"""Component 3b. The defense model ("ghosts"): where does every defender go next?

One small neural network, shared by the five defenders, predicts each one's displacement over the next 0.4 s.
Rolled forward step by step it gives the defense's reaction to an offense that moves differently. It imitates how
ACB defenses react; it is not an optimal defense.

Input per defender: his position and recent velocity, the ball, the attackers and the other defenders (sorted by
distance), his attention over the attackers and how covered each one is (matchups.py), and a vector with his team's
tendencies. The tool sets that vector to zero: a league-average defense.

Trained per held-out game: one-step predictions first, then free rollouts of growing length (up to 4 s) so that errors
don't pile up.
  * trained/tendency_units.parquet (how each team guards, per possession and per pick) is built by tendencies.py.
  * The attention weights of a training game were fitted on the other nine games, so they include the held-out
    game. They are four numbers that barely change from game to game.

    python -m model.defense [--folds 0 1 ...]      ->  trained/defense_{game}.pt     (about 5 min per fold)
    python -m model.defense --all                  ->  trained/defense_all.pt
"""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import data as D
from .matchups import params

torch.set_num_threads(1)
DT = D.STEP / D.FPS
NHIST = D.NHIST
K = 10                                        # training horizon, steps (4 s)
TAU, VMAX, S_PEN = 0.3, 18.0, 6.0             # arrival time (reaction s, ft/s) and how fast coverage fades (ft)
TENDENCIES = ["sag", "lean", "entropy", "pressure", "switch", "show", "double", "recovery"]
NBASE, NATT = 54, 25                         # positions and velocities; who guards whom, coverage, entropy
NFEAT = NBASE + NATT + len(TENDENCIES)
_H = torch.tensor(D.HOOP, dtype=torch.float32)


# ------------------------------------------------------------------ features
def features(Dh, O, Op, B, hold, ctx):
    """Dh (N, NHIST+1, 5, 2) defender history (last = now); O, Op (N, 5, 2) attackers now and 0.4 s ago; B (N, 3);
    hold (N, 5) one-hot holder; ctx: w (N, 3) and s (N,) attention parameters, tend (N, 8). Returns (N, 5, NFEAT)."""
    N, Dn = Dh.shape[0], Dh[:, -1]
    vel = ((Dh[:, 1:] - Dh[:, :-1]) / DT).flip(1).permute(0, 2, 1, 3).reshape(N, 5, -1)          # newest first
    V = (Dn - Dh[:, -2]) / DT
    own = torch.cat([Dn / 10, vel / 10, (_H - Dn) / 10, (B[:, None, :2] - Dn) / 10,
                     B[:, None, 2:3].expand(N, 5, 1) / 10], -1)
    # attackers, closest first: position, velocity, has the ball
    rel = O[:, None] - Dn[:, :, None]                                                            # (N, def, off, 2)
    order = rel.norm(dim=-1).argsort(-1)
    att = torch.cat([rel, ((O - Op) / DT)[:, None].expand(N, 5, 5, 2), hold[:, None, :, None].expand(N, 5, 5, 1)], -1)
    att = torch.gather(att, 2, order[..., None].expand(N, 5, 5, 5)) / torch.tensor([10, 10, 10, 10, 1.0])
    # the other four defenders, closest first: position, velocity
    reld = Dn[:, None] - Dn[:, :, None]
    near = (reld.norm(dim=-1) + torch.eye(5) * 1e6).argsort(-1)[..., :4]
    oth = torch.cat([reld, V[:, None].expand(N, 5, 5, 2)], -1)
    oth = torch.gather(oth, 2, near[..., None].expand(N, 5, 4, 4)) / 10
    # attention: P (who he guards), G (coverage), G discounted by distance, arrival time, entropy, where he should be
    w, s = ctx["w"], ctx["s"]
    mu = w[:, 0, None, None] * O + w[:, 1, None, None] * B[:, None, :2] + w[:, 2, None, None] * _H
    diff = mu[:, None] - Dn[:, :, None]
    d2 = (diff ** 2).sum(-1)
    P = torch.softmax(-d2 / (2 * s[:, None, None] ** 2), -1)
    entropy = -(P * torch.log(P.clamp_min(1e-12))).sum(-1, keepdim=True)
    G = P.sum(1, keepdim=True).expand(N, 5, 5)
    Geff = (P * torch.exp(-d2 / (2 * S_PEN ** 2))).sum(1, keepdim=True).expand(N, 5, 5)
    arrive = TAU + (mu[:, None] - (Dn + V * TAU)[:, :, None]).norm(dim=-1) / VMAX
    blk = torch.gather(torch.stack([P, G, Geff, arrive / 2], -1), 2, order[..., None].expand(N, 5, 5, 4))
    main = torch.gather(diff, 2, P.argmax(-1)[..., None, None].expand(N, 5, 1, 2))[:, :, 0]
    x = torch.cat([own, att.reshape(N, 5, -1), oth.reshape(N, 5, -1), blk.permute(0, 1, 3, 2).reshape(N, 5, 20),
                   entropy, main / 10, (P[..., None] * diff).sum(2) / 10,
                   ctx["tend"][:, None].expand(N, 5, len(TENDENCIES))], -1)
    if not ctx.get("attention", True):                   # ablation (analysis/ablation.py): hide the attention block
        x = torch.cat([x[..., :NBASE], torch.zeros_like(x[..., NBASE:NBASE + NATT]), x[..., NBASE + NATT:]], -1)
    return x


# ------------------------------------------------------------------ the network and its rollout
class Ghosts(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NFEAT, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 2))

    def forward(self, x):
        return self.net(x) * 4.0


def rollout(model, Dt, O, B, hold, steps, ctx, teacher=False):
    """Tracks on the 0.4 s grid: Dt, O (N, NHIST+1+steps, 5, 2), B (N, L, 3), hold (N, L, 5). The offense and the ball
    follow the input; the defense moves on its own predictions (or on the recording if teacher, for training).
    Returns (N, steps, 5, 2)."""
    Dh, preds = Dt[:, : NHIST + 1], []
    for t in range(NHIST, NHIST + steps):
        Dn = Dh[:, -1] + model(features(Dh, O[:, t], O[:, t - 1], B[:, t], hold[:, t], ctx))
        preds.append(Dn)
        Dh = torch.cat([Dh[:, 1:], (Dt[:, t + 1] if teacher else Dn)[:, None]], 1)
    return torch.stack(preds, 1)


@lru_cache(maxsize=None)
def load(g):
    """The model that never saw game g (see data.fold)."""
    m = Ghosts()
    m.load_state_dict(torch.load(D.TRAINED / f"defense_{D.fold(g)}.pt", map_location="cpu"))
    return m.eval()


def react(g, Dt, O, B, steps):
    """Reaction of a league-average defense in game g. Numpy in and out, shapes as in `rollout`."""
    n, (w, s) = len(O), params(g)
    ctx = dict(w=torch.tensor(np.repeat(w[None], n, 0), dtype=torch.float32),
               s=torch.full((n,), s, dtype=torch.float32), tend=torch.zeros((n, len(TENDENCIES))))
    with torch.no_grad():
        return rollout(load(g), *(torch.tensor(x) for x in (Dt, O, B, D.holder(O, B[..., :2]))), steps, ctx).numpy()


# ------------------------------------------------------------------ training data
def segments(chances, stride):
    """Every fully tracked stretch of NHIST + 1 + K grid points, one start every `stride` frames."""
    L = NHIST + 1 + K
    out = dict(D=[], O=[], B=[], ci=[])
    for ci, c in enumerate(chances):
        ok = ~(np.isnan(c["O"]).any((1, 2)) | np.isnan(c["D"]).any((1, 2)) | np.isnan(c["B"]).any(1))
        for t in range(0, len(c["B"]) - D.PAD - K * D.STEP, stride):
            idx = t + D.STEP * np.arange(L)
            if ok[idx].all():
                for k in "DOB":
                    out[k].append(c[k][idx])
                out["ci"].append(ci)
    s = {k: np.stack(v) for k, v in out.items()}
    s["hold"] = D.holder(s["O"], s["B"][..., :2])
    return s


class Shrinker:
    """Team tendencies, each shrunk toward the league mean by how noisy it is (empirical Bayes), standardized."""

    def __init__(self, U):
        self.c = {}
        for t in TENDENCIES:
            d = U[["team", t]].dropna()
            g = d.groupby("team")[t]
            m, n = g.mean(), g.size()
            vw = (g.var(ddof=1).fillna(0) * (n - 1)).sum() / max((n - 1).sum(), 1)
            tau2 = max(m.var(ddof=1) - (vw / n).mean(), 1e-6 * vw)
            self.c[t] = (d[t].mean(), vw, tau2, np.sqrt(tau2 + (vw / n).mean()))

    def vector(self, U):
        z = []
        for t in TENDENCIES:
            (mu, vw, tau2, scale), x = self.c[t], U[t].dropna()
            z.append(0.0 if not len(x) else (tau2 / (tau2 + vw / len(x)) * (x.mean() - mu)) / scale)
        return np.array(z, np.float32)


def _with_context(s, chances, U, shrinker):
    """Add attention parameters and the defense's tendencies, measured in the other half of the same games."""
    by = {k: d for k, d in U.groupby(["team", "half"])}
    tend = [shrinker.vector(by.get((c["def_team_name"], 1 - (c["period"] > 2)), U.iloc[:0])) for c in chances]
    par = [params(c["game"]) for c in chances]
    s["w"] = np.stack([par[i][0] for i in s["ci"]]).astype(np.float32)
    s["s"] = np.array([par[i][1] for i in s["ci"]], np.float32)
    s["tend"] = np.stack([tend[i] for i in s["ci"]])
    return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in s.items() if k != "ci"}


# ------------------------------------------------------------------ training
# (one-step?, horizon, epochs, learning rate)
SCHEDULE = [(True, K, 48, 1e-3), (False, 2, 12, 3e-4), (False, 4, 12, 3e-4), (False, 7, 12, 3e-4), (False, K, 18, 1e-4)]


def _train(tr, seed, attention=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m, n = Ghosts(), len(tr["D"])
    flip, flip3 = torch.tensor([1.0, -1.0]), torch.tensor([1.0, -1.0, 1.0])
    for teacher, k, epochs, lr in SCHEDULE:
        opt, L = torch.optim.Adam(m.parameters(), lr=lr), NHIST + 1 + k
        for _ in range(epochs):
            perm, tot = rng.permutation(n), 0.0
            for b in range(0, n, 512):
                i = perm[b:b + 512]
                d, o, bb, h = (tr[x][i, :L] for x in ("D", "O", "B", "hold"))
                ctx = dict(w=tr["w"][i], s=tr["s"][i], tend=tr["tend"][i] * (rng.random() >= 0.2), attention=attention)
                if rng.random() < 0.5:                                   # mirror left-right
                    d, o, bb = d * flip, o * flip, bb * flip3
                loss = ((rollout(m, d, o, bb, h, k, ctx, teacher) - d[:, NHIST + 1:]) ** 2).sum(-1).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt.step()
                tot += loss.item() * len(i)
        print(f"  {'one-step' if teacher else 'rollout'} horizon {k * DT:.1f} s: mse {tot / n:.3f}", flush=True)
    return m


def fit(g, attention=True):
    """The network trained without game g, or on every game if g is "all"."""
    U = pd.read_parquet(D.TRAINED / "tendency_units.parquet")
    Utr = U[U.game != g]
    sh = Shrinker(Utr)
    ctr = [c for h in D.GAMES if h != g for c in D.chances(h)]
    tr = _with_context(segments(ctr, 5), ctr, Utr, sh)
    return _train(tr, seed=D.GAMES.index(g) if g in D.GAMES else len(D.GAMES), attention=attention)


def errors(m, g, attention=True):
    """Distance (ft) between m's defenders and the real ones on game g, rolled out 4 s: (segments, K, 5)."""
    te, (w, s) = segments(D.chances(g), 25), params(g)
    n = len(te["O"])
    ctx = dict(w=torch.tensor(np.repeat(w[None], n, 0), dtype=torch.float32), s=torch.full((n,), s, dtype=torch.float32),
               tend=torch.zeros((n, len(TENDENCIES))), attention=attention)
    with torch.no_grad():
        pred = rollout(m.eval(), *(torch.tensor(te[k]) for k in ("D", "O", "B", "hold")), K, ctx).numpy()
    return np.linalg.norm(pred - te["D"][:, NHIST + 1:], axis=-1)


def train_fold(g):
    """Train without game g, or on every game if g is "all" (the model for games outside them)."""
    m = fit(g)
    torch.save(m.state_dict(), D.TRAINED / f"defense_{g}.pt")
    if g not in D.GAMES:
        return print(f"defense: fitted on all {len(D.GAMES)} games", flush=True)
    te = segments(D.chances(g), 25)
    err = np.linalg.norm(react(g, te["D"], te["O"], te["B"], K) - te["D"][:, NHIST + 1:], axis=-1)
    print(f"defense, held-out game {g}: mean error {err[:, :3].mean():.2f} ft over 1.2 s, {err.mean():.2f} ft over 4 s",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(len(D.GAMES))))
    ap.add_argument("--all", action="store_true", help="only the model fitted on all games")
    a = ap.parse_args()
    for g in ["all"] if a.all else [D.GAMES[i] for i in a.folds]:
        train_fold(g)
