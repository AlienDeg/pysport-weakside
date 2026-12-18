"""How fast can an attacker move? The 99th percentile of speed and acceleration of every attacker in the half-court
chances of the 10 games, read on 0.2 s steps.

    python -m model.limits            ->  trained/attacker_limits.json
"""
import json

import numpy as np
from joblib import Parallel, delayed

from . import data as D


def load():
    """(max speed ft/s, max acceleration ft/s^2)."""
    r = json.loads((D.TRAINED / "attacker_limits.json").read_text())
    return r["speed_p99"], r["accel_p99"]


def _game(g):
    sp, ac = [], []
    for c in D.chances(g):
        X = c["O"][(-c["f0"]) % 5::5][D.PAD // 5:]           # the 10 Hz knots sit on frames divisible by 5
        V = np.diff(X, axis=0) / 0.2
        A = np.diff(V, axis=0) / 0.2
        ok = ~np.isnan(A).any(-1)
        sp.append(np.linalg.norm(V[1:], axis=-1)[ok]); ac.append(np.linalg.norm(A, axis=-1)[ok])
    return np.concatenate(sp), np.concatenate(ac)


def main():
    sp, ac = (np.concatenate(x) for x in zip(*Parallel(n_jobs=4)(delayed(_game)(g) for g in D.GAMES)))
    res = dict(n=len(sp), speed_p99=float(np.percentile(sp, 99)), accel_p99=float(np.percentile(ac, 99)))
    (D.TRAINED / "attacker_limits.json").write_text(json.dumps(res, indent=1))
    print(f"attacker limits: {res['speed_p99']:.1f} ft/s, {res['accel_p99']:.1f} ft/s^2")


if __name__ == "__main__":
    main()
