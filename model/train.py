"""Train everything from the raw data (about 15 min on a 10-core laptop). Not needed to use the tool: the fitted
models are in model/trained/.

    python -m model.train
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from . import data as D


def _run(*args):
    subprocess.run([sys.executable, "-m", *args], check=True, cwd=D.HERE.parent)


if __name__ == "__main__":
    if len(D.GAMES) != 10:
        sys.exit(f"Expected the 10 match folders in {D.DATA}, found {len(D.GAMES)}.")
    t0 = time.time()
    for step in ("look_value", "pass_value", "matchups", "limits"):     # the first one also parses the tracking
        _run(f"model.{step}")
        print(f"  [{time.time() - t0:.0f} s]", flush=True)
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(lambda i: _run("model.defense", "--folds", str(i)), range(len(D.GAMES))))
    _run("model.defense", "--all")                                      # the model for games outside the ten
    print(f"done [{time.time() - t0:.0f} s]")
