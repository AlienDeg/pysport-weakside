"""Do coverage and split attention help the ghost defense predict real defenders?

For each game, the defense network is trained again without that game and with its attention inputs hidden (who
guards whom, coverage, arrival time, entropy: defense.NATT of its inputs), same seed and schedule as the shipped
one. Both are rolled out 4 s on the held-out game and compared with where the defenders really went. The
retrained models are kept in analysis/outputs/, not in model/trained/.

    python -m analysis.ablation [--jobs 5]     ->  outputs/defense_no_attention_{game}.pt, results.json
                                                   (about 5 min per game; 5 at a time)
"""
import argparse
import subprocess
import sys

import numpy as np
import torch

from model import data as D
from model import defense

from . import common as A


def _game(g):
    """Mean error (ft) per segment over 1.2 s and over 4 s: shipped model, then the one without attention."""
    path = A.OUT / f"defense_no_attention_{g}.pt"
    if path.exists():
        m = defense.Ghosts()
        m.load_state_dict(torch.load(path, map_location="cpu"))
    else:
        m = defense.fit(g, attention=False)
        torch.save(m.state_dict(), path)
    full, bare = defense.errors(defense.load(g), g), defense.errors(m, g, attention=False)
    return np.stack([full[:, :3].mean((1, 2)), full.mean((1, 2)), bare[:, :3].mean((1, 2)), bare.mean((1, 2))], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--game", help="internal: train one game's model")
    a = ap.parse_args()
    if a.game:
        return _game(a.game)
    todo = [g for g in D.GAMES if not (A.OUT / f"defense_no_attention_{g}.pt").exists()]
    for i in range(0, len(todo), a.jobs):                                # one process per game, as in model.train
        procs = [subprocess.Popen([sys.executable, "-m", "analysis.ablation", "--game", g], cwd=A.HERE.parent)
                 for g in todo[i:i + a.jobs]]
        if any(p.wait() for p in procs):
            sys.exit("a training run failed")
    err = {g: _game(g) for g in D.GAMES}
    E, games = np.concatenate(list(err.values())), np.concatenate([[g] * len(e) for g, e in err.items()])
    per_game = np.array([e.mean(0) for e in err.values()])               # (games, 4)
    res = dict(games=len(D.GAMES), segments=len(E))
    for k, (i, j) in {"1_2s": (0, 2), "4s": (1, 3)}.items():
        res[f"error_ft_{k}_with_attention"] = float(E[:, i].mean())
        res[f"error_ft_{k}_without_attention"] = float(E[:, j].mean())
        res[f"error_ft_{k}_difference_ci"] = A.game_bootstrap(lambda r, i=i, j=j: (E[r, j] - E[r, i]).mean(), games)
        res[f"games_better_with_attention_{k}"] = int((per_game[:, i] < per_game[:, j]).sum())
    A.record("ablation", **res)
    print(f"ablation: defender error over 1.2 s {res['error_ft_1_2s_with_attention']:.3f} ft with the attention inputs vs "
          f"{res['error_ft_1_2s_without_attention']:.3f} without, better in {res['games_better_with_attention_1_2s']} of "
          f"{res['games']} games; over 4 s {res['error_ft_4s_with_attention']:.3f} vs "
          f"{res['error_ft_4s_without_attention']:.3f}, {res['games_better_with_attention_4s']} of {res['games']}")


if __name__ == "__main__":
    main()
