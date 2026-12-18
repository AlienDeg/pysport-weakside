"""The sections of the game report. Each one is a function of the scoring table (with the context columns) and the
game id that returns a DataFrame, or None when it has nothing to show.

To add a section: write the function and add it to SECTIONS with a title and a one-line note for the reader.
"""
import numpy as np
import pandas as pd

from analysis import common as A
from model import data as D
from model import matchups

from .context import ROLE

MIN_READS = 20                                # reads a player needs to be listed
TOP = 10                                      # plays listed


def _names(g):
    return D.rosters(g)[0]


def players(m, g):
    """Per player: how good his real moves were among the ones he could reach, and what he left on the floor."""
    p = m.groupby("mover_id").agg(team=("off_team", "first"), reads=("gain", "size"), percentile=("pct", "mean"),
                                  gain_per_read=("gain", "mean"), spread=("spread", "mean")).reset_index()
    p = p[p.reads >= MIN_READS].sort_values("percentile", ascending=False)
    p.insert(0, "player", p.pop("mover_id").map(_names(g)))
    return p.round(3) if len(p) else None


def missed(m, g):
    """The moves with the most left on the floor: one row per play and player, at his best read."""
    d = m.loc[m.groupby(["chance_id", "mover_id"]).gain.idxmax()].nlargest(TOP, "gain")
    d = d.assign(player=d.mover_id.map(_names(g)), holder=d.holder_id.map(_names(g)))
    return d[["chance_id", "period", "frame", "player", "holder", "value_real", "value_best", "gain", "best_move",
              "pts"]].round(3)


def by_marking(m, g):
    """Reads inside each SkillCorner action against all the other reads."""
    rows = []
    for col in ROLE:
        if col not in m or not m[col].any():
            continue
        a, b = m[m[col]], m[~m[col]]
        rows.append(dict(action=col, reads=len(a), percentile=a.pct.mean(), percentile_other=b.pct.mean(),
                         gain=a.gain.mean(), gain_other=b.gain.mean(), spread=a.spread.mean(),
                         spread_other=b.spread.mean()))
    return pd.DataFrame(rows).round(3) if rows else None


def teams(m, g):
    """The same numbers per offense."""
    return m.groupby("off_team").agg(reads=("gain", "size"), chances=("chance_id", "nunique"),
                                     percentile=("pct", "mean"), gain_per_read=("gain", "mean")).reset_index().round(3)


def lost_shooters(m, g):
    """Shooters the defense had left before the pass: coverage of the eventual shooter (the defenders' attention on
    him, model.matchups) when the pass to him leaves, lowest first. 1 = one defender's worth, 0 = left alone."""
    if not hasattr(D.SOURCE, "shots"):
        return None
    chance, (w, s) = D.chance_index(g), matchups.params(g)
    K, B = D.kinematics(g), D.ball(g)
    passes = {(p["receiver_id"], int(p["end"])): int(p["start"]) for p in D.SOURCE.passes(g)}
    rows = []
    for sh in D.SOURCE.shots(g):
        c, f = chance.get(sh["chance_id"]), passes.get((sh["shooter_id"], sh["touch_start"]))
        if c is None or f is None or sh["shooter_id"] not in c["off"] or len(c["off"]) != 5 or len(c["dfn"]) != 5:
            continue
        O, Df = (np.stack([K[p]["xy"][f] for p in ids]) for ids in (c["off"], c["dfn"]))
        if np.isnan(O).any() or np.isnan(Df).any() or np.isnan(B[f]).any():
            continue
        P = matchups.attention(np.r_[np.log(w), np.log(s)], O, Df, B[f, :2], D.HOOP * c["sign"])
        k = c["off"].index(sh["shooter_id"])
        rows.append(dict(shooter=_names(g).get(sh["shooter_id"]), period=c["period"], pass_frame=f,
                         coverage=P[:, k].sum(), closest_defender_ft=np.linalg.norm(Df - O[k], axis=1).min(),
                         three=sh["three"], made=sh["made"],
                         shot_quality=None if sh["quality"] is None else round(100 * sh["quality"], 1)))
    return pd.DataFrame(rows).nsmallest(TOP, "coverage").round(2) if rows else None


def cut_timing(m, g):
    """When was a cut to the rim worth the most: the best rim cut and what players took, by the angle of the
    mover's defender to him and the ball. Needs analysis.when."""
    path = A.OUT / "when_rows.parquet"
    if not path.exists():
        return None
    w = pd.read_parquet(path)
    w = w[w.game == g]
    labels = ["under 60 (beaten)", "60-90", "90-120", "120-150", "over 150 (on the line)"]
    t = w.groupby(pd.cut(w.angle, [0, 60, 90, 120, 150, 180], labels=labels), observed=True).agg(
        reads=("t", "size"), best_rim_cut=("cut_value", "mean"), taken=("took", "mean")).reset_index()
    return t.rename(columns=dict(angle="defender_angle")).round(3) if len(t) else None


SECTIONS = [  # (title, note, function)
    ("Teams", "Share of reachable moves the real move matched or beat, and expected points left per read.", teams),
    ("Players", f"Players with at least {MIN_READS} reads, best movers first.", players),
    ("Biggest missed moves", "The best reachable move against the move made. Open the play in tool/index.html.",
     missed),
    ("By action", "Reads during or within 3 s of a SkillCorner-marked action, against every other read.", by_marking),
    ("Lost shooters", "Assisted shots where the defense had left the shooter when the pass went out. Coverage 1 = one "
     "defender's worth of attention, 0 = left alone.", lost_shooters),
    ("Cut timing", "When a cut to the rim was worth the most.", cut_timing),
]
