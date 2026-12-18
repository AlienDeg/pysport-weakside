# Results

Every number comes from `analysis/results.json`, on the 10 open SkillCorner games (one league, one season). Each model scores a game it was not trained on. Intervals are 95%, from resampling whole games. Rebuild this page with `python -m analysis.table`.

| What | Result | Interval | Sample | Script |
|---|---|---|---|---|
| **The moves** |  |  |  |  |
| Moments scored | 16,261 reads, 65,044 player-moments |  |  | `analysis/score.py`, `analysis/summary.py` |
| Moves scored per player-moment | 73 |  | 65,044 player-moments | `analysis/summary.py` |
| Where the real move ranks among the moves he could reach | 63.7th percentile | 62.8 to 64.7 | 65,044 player-moments | `analysis/summary.py` |
| Best move minus real move, median | 0.062 pts | 0.059 to 0.065 | 65,044 player-moments | `analysis/summary.py` |
| Best move minus worst move, median | 0.293 pts |  | 65,044 player-moments | `analysis/summary.py` |
| **When a cut pays** |  |  |  |  |
| Best rim cut, defender off the line to the ball (under 60°) vs on it (over 150°) | 0.24 vs 0.05 pts |  | 65,044 player-moments | `analysis/when.py` |
| Best rim cut, defender split between two men vs locked on | 0.17 vs 0.04 pts |  | 65,044 player-moments | `analysis/when.py` |
| What players actually gained at angles under 60° | 0.02 pts |  | 65,044 player-moments | `analysis/when.py` |
| **Moving together** |  |  |  |  |
| Moments where two players' best moves end within 5 ft (real moves) | 29.1% (7.5%) | 27.8 to 30.4 | 16,261 reads | `analysis/coordination.py` |
| All four best moves at once / sum of solo gains / chosen together | +0.28 / +0.45 / +0.40 pts | together: 0.38 to 0.42 | 3,814 reads (every 5th) | `analysis/coordination.py` |
| Chosen together beats all at once | 95.9% of moments, 10 of 10 games |  | 3,814 reads | `analysis/coordination.py` |
| **Does it mean anything** |  |  |  |  |
| Chance points per unit of the offense's mean percentile | +1.26, 8 of 10 games | 0.67 to 1.78 | 1,383 chances | `analysis/summary.py` |
| Same against the shot's shotQuality | +0.04 (no link) | -0.06 to 0.11 | 1,028 chances | `analysis/summary.py` |
| Shooters before the catch vs their teammates | 65.7th vs 64.4th percentile |  | 505 assisted shots | `analysis/shooters.py` |
| A player's average, first half vs second half of a game | r = 0.35 |  | 162 players | `analysis/summary.py` |
| **The models** |  |  |  |  |
| Look model trained on shotQuality vs on makes, log-loss on real makes | 0.637 vs 0.659, better in 10 of 10 games |  | 1,264 shots | `analysis/look_check.py` |
| Look averaged over catch spots vs the look he really had (where he stood) | r = 0.95 (0.90) | 0.94 to 0.95 | 3,012 passes | `analysis/pass_check.py` |
| Ghost defense vs real defense, closest defender to the mover after 1.2 s | +0.02 ft, r = 0.90 | -0.04 to +0.07 | 65,044 player-moments | `analysis/ghost_check.py` |
| Ghost error with vs without coverage inputs, 4 s (1.2 s) | 3.17 vs 3.22 ft, 10 of 10 games (8 of 10) | 0.04 to 0.07 ft apart | 9,008 segments | `analysis/ablation.py` |
| **Without SkillCorner's event tags** |  |  |  |  |
| Scoreable time found from positions and the shot clock alone | 85.5% |  | 10 games | `analysis/sources.py` |
| Who guards whom: published weights vs fitted on the tags | 84.3% vs 84.7% |  | 10 games | `analysis/sources.py` |
| Real move's percentile, tracking only vs with tags | 63.4th vs 63.8th |  | 3 games | `analysis/sources.py` |

The best move is the best of about 73 noisy estimates, so the gains above are upper bounds.
