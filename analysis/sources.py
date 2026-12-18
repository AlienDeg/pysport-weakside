"""What do SkillCorner's event tags buy? The same games through the tracking-only source, and coverage without labels.

  1. Scoreable time: frames inside a read's 1.2 s window, from SkillCorner's chances vs chances derived from
     positions alone (model/tracking_only.py). The derivation rules were set on the first three games.
  2. Move values: the headline numbers on each source's reads, for games scored with both
     (WEAKSIDE_SOURCE=tracking_only python -m analysis.score ...).
  3. Who guards whom with no matchup labels: the weights Franks et al. (2015) published for the NBA, against the
     weights fitted on SkillCorner's matchups, both scored on those matchups.

    python -m analysis.sources     ->  results.json
"""
import argparse
import os
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from model import data as D
from model import matchups
from tool import moves as M

from . import common as A

SOURCES = ["skillcorner", "tracking_only"]
TUNED_ON = 3                                    # the derivation rules were set looking at the first three games
FRANKS = [0.62, 0.11, 0.27]                     # attacker, ball, hoop


def _readable(g):
    """Frames inside a read's window, and where each chance's arrays start."""
    mask, f0, reads = np.zeros(len(D.ball(g)), bool), {}, 0
    for c in D.chances(g):
        f0[c["chance_id"]] = c["f0"]
        for t, _ in M.reads(c):
            mask[c["f0"] + t:c["f0"] + t + M.H + 1] = True
            reads += 1
    return g, dict(mask=mask, f0=f0, reads=reads)


def _dump():
    out = dict(Parallel(n_jobs=2)(delayed(_readable)(g) for g in D.GAMES))
    pickle.dump(out, open(A.OUT / "readable.pkl", "wb"))


def _headline(m):
    m["pct"] = m.groupby(A.KEY).next_pts.rank(pct=True)
    act, cand = m[m.cand == "actual"].set_index(A.KEY), m[m.cand != "actual"]
    left = cand.groupby(A.KEY).next_pts.max() - act.next_pts
    return dict(player_reads=len(act), real_percentile_mean=round(float(act.pct.mean()), 3),
                best_minus_real_median=round(float(left.median()), 3))


def _matchups(g):
    O, Df, B, hoop, T = matchups.frames(g)
    m, (w, s) = T >= 0, matchups.params(g)
    top1 = lambda th: float((matchups.attention(th, O, Df, B, hoop).argmax(-1) == T)[m].mean())  # noqa: E731
    near = float((((Df[:, :, None] - O[:, None]) ** 2).sum(-1).argmin(-1) == T)[m].mean())
    return top1(np.r_[np.log(w), np.log(s)]), top1(np.log(FRANKS + [1.0])), near


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="store_true", help="internal: write this source's readable frames")
    if ap.parse_args().dump:
        return _dump()
    base = A.HERE / "outputs"
    for src in SOURCES:
        subprocess.run([sys.executable, "-m", "analysis.sources", "--dump"], check=True, cwd=A.HERE.parent,
                       env={**os.environ, "WEAKSIDE_SOURCE": src})
    sc = pickle.load(open(base / "readable.pkl", "rb"))
    to = pickle.load(open(base / "tracking_only" / "readable.pkl", "rb"))
    rec = {g: float((sc[g]["mask"] & to[g]["mask"]).sum() / sc[g]["mask"].sum()) for g in D.GAMES}
    ext = {g: float((to[g]["mask"] & ~sc[g]["mask"]).sum() / to[g]["mask"].sum()) for g in D.GAMES}
    held = D.GAMES[TUNED_ON:]
    res = dict(games=len(D.GAMES), reads_skillcorner=sum(v["reads"] for v in sc.values()),
               reads_tracking_only=sum(v["reads"] for v in to.values()),
               scoreable_time_recovered=float(np.mean(list(rec.values()))),
               scoreable_time_recovered_other_games=float(np.mean([rec[g] for g in held])),
               scoreable_time_recovered_by_game={g: round(v, 3) for g, v in rec.items()},
               tracking_only_time_outside_skillcorner=float(np.mean(list(ext.values()))),
               tracking_only_time_outside_skillcorner_other_games=float(np.mean([ext[g] for g in held])))
    both = [g for g in D.GAMES if all((base / d / f"moves_{g}.parquet").exists() for d in ("", "tracking_only"))]
    if both:
        res["move_values"] = dict(games=both, **{src: _headline(pd.concat(
            [pd.read_parquet(base / d / f"moves_{g}.parquet") for g in both])) for src, d in zip(SOURCES, ("", "tracking_only"))})
    fit, franks, near = np.array(Parallel(n_jobs=2)(delayed(_matchups)(g) for g in D.GAMES)).T
    res["matchups_top1"] = dict(fitted_on_tags=float(fit.mean()), published_weights_no_tags=float(franks.mean()),
                                nearest_attacker=float(near.mean()),
                                games_published_beats_nearest=int((franks > near).sum()))
    A.record("sources", **res)
    print(f"sources: tracking-only recovers {res['scoreable_time_recovered']:.1%} of SkillCorner's scoreable time "
          f"({res['scoreable_time_recovered_other_games']:.1%} on the {len(held)} games its rules were not set on), "
          f"{res['tracking_only_time_outside_skillcorner']:.1%} of its own time is outside it; who guards whom "
          f"without tags {franks.mean():.1%} vs {fit.mean():.1%} fitted on tags ({len(D.GAMES)} games)")


if __name__ == "__main__":
    main()
