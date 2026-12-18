"""How each team guards: the evidence behind the defense model's team tendency vector.

One row per chance (from the tracking, every 0.4 s, matchup weights fitted without the game):
    sag       ft the matched defender is closer to the hoop than his off-ball man
    lean      ft the matched defender sits from his off-ball man toward the ball
    entropy   mean split attention of the five defenders
    pressure  ft from the ball holder to the nearest defender
One row per pick (from the source's pick events and the coverage checks):
    switch, show     the coverage the source tagged (show includes blitz)
    double           two defenders committed to one attacker after the pick
    recovery         seconds after the pick until the defense is back in one-to-one shape
defense.Shrinker turns these rows into a team's vector. The pick rows read
validation/acb_coverage_shot_quality/outputs/pick_stage2.parquet, so run that folder's build.py, tests.py and
stage2.py first (validation/README.md).

    python -m model.tendencies        ->  trained/tendency_units.parquet
"""
import numpy as np
import pandas as pd

from . import data as D
from .matchups import params

FRAME_T = ["sag", "lean", "entropy", "pressure"]
STAGE2 = D.HERE.parent / "validation" / "acb_coverage_shot_quality" / "outputs" / "pick_stage2.parquet"


def chance_units(g):
    (w, s), rows = params(g), []
    for c in D.chances(g):
        idx = np.arange(D.PAD, len(c["B"]), D.STEP)
        O, Df, B = c["O"][idx], c["D"][idx], c["B"][idx, :2]
        ok = ~(np.isnan(O).any((1, 2)) | np.isnan(Df).any((1, 2)) | np.isnan(B).any(1))
        O, Df, B = O[ok], Df[ok], B[ok]
        if len(O) == 0:
            continue
        mu = w[0] * O + w[1] * B[:, None] + w[2] * D.HOOP
        u = -((Df[:, :, None] - mu[:, None]) ** 2).sum(-1) / (2 * s * s)
        P = np.exp(u - u.max(-1, keepdims=True)); P /= P.sum(-1, keepdims=True)
        hold = D.holder(O, B)
        has = hold.any(-1)
        hk = np.where(has, hold.argmax(-1), -1)
        k = P.argmax(-1)                                                   # each defender's man
        Om = np.take_along_axis(O, k[..., None].repeat(2, -1), 1)
        offball = k != hk[:, None]
        sag = np.linalg.norm(Om - D.HOOP, axis=-1) - np.linalg.norm(Df - D.HOOP, axis=-1)
        ub = B[:, None] - Om
        lean = ((Df - Om) * ub / np.maximum(np.linalg.norm(ub, axis=-1, keepdims=True), 1e-6)).sum(-1)
        pres = np.array([np.linalg.norm(Df[i] - O[i, hk[i]], axis=-1).min() for i in np.where(has)[0]])
        rows.append(dict(kind="chance", game=g, team=c["def_team_name"], half=int(c["period"] > 2),
                         chance_id=c["chance_id"], sag=sag[offball].mean() if offball.any() else np.nan,
                         lean=lean[offball].mean() if offball.any() else np.nan,
                         entropy=-(P * np.log(np.clip(P, 1e-12, 1))).sum(-1).mean(),
                         pressure=pres.mean() if len(pres) else np.nan))
    return rows


def pick_units(g, stage2):
    team = {c["chance_id"]: (c["def_team_name"], c["period"]) for c in D.chances(g)}
    rows = []
    for p in D.SOURCE.picks(g):
        if p["chance_id"] not in team:
            continue
        t, period = team[p["chance_id"]]
        r = dict(kind="pick", game=g, team=t, half=int(period > 2), chance_id=p["chance_id"],
                 switch=float(p["coverage"] == "switch"), show=float(p["coverage"] in ("show", "blitz")))
        if p["id"] in stage2.index:
            r["double"], r["recovery"] = float(stage2.loc[p["id"], "double"]), float(stage2.loc[p["id"], "rec_team"])
        rows.append(r)
    return rows


def units():
    if not STAGE2.exists():
        raise FileNotFoundError(f"{STAGE2} not found. Run the coverage checks first (validation/README.md).")
    stage2 = pd.read_parquet(STAGE2).set_index("pick_id")
    return pd.concat([pd.DataFrame([r for g in D.GAMES for r in chance_units(g)]),
                      pd.DataFrame([r for g in D.GAMES for r in pick_units(g, stage2)])], ignore_index=True)


if __name__ == "__main__":
    u = units()
    u.to_parquet(D.TRAINED / "tendency_units.parquet", index=False)
    print(f"tendencies: {(u.kind == 'chance').sum()} chances, {(u.kind == 'pick').sum()} picks, {u.team.nunique()} teams")
