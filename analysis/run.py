"""Run the whole analysis in order (several hours: analysis.score, analysis.coordination and analysis.ablation are the long steps).
Steps that keep a table in analysis/outputs/ skip the games already done.

    python -m analysis.run     ->  analysis/results.json, analysis/outputs/figures/
"""
import subprocess
import sys
import time

from . import common as A

STEPS = ["look_check", "pass_check", "look_map", "ghost_check",         # need only the shipped models
         "score", "when", "summary", "shooters",                         # when, summary, shooters read score's table
         "coordination", "ablation", "sources", "table"]                          # sources also reads tracking-only scores if present

if __name__ == "__main__":
    t0 = time.time()
    for step in STEPS:
        subprocess.run([sys.executable, "-m", f"analysis.{step}"], check=True, cwd=A.HERE.parent)
        print(f"  [{step}: {time.time() - t0:.0f} s]", flush=True)
