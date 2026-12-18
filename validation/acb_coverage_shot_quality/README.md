# Coverage → shot quality

The parts the submission uses:

| Script | Result |
|---|---|
| `shooter_check.py` (part A) | The eventual shooter's coverage G before the shot (pass start, catch, 1 s / 0.5 s before release) → SkillCorner shotQuality, controlling for the shot's location and closest-defender distance at the same frame. Leave-one-game-out R² gain. |
| `shooter_check.py` (part B) | The hole after picks → chance points, split into first-shot xPts, make over expectation, later field goals and free throws. |
| `stage2.py`, `tests.py` | Stage-2 openness G_eff (sym 6 ft), hole and recovery time → points; next pass goes to the least-covered attacker. |
| `showcase_candidates.py` | Showcase plays where distance and coverage disagree at the pass → `outputs/showcase/`. |
| `animate_late.py` | "Known but late" pick animation. |

---

A follow-up to `acb_defensive_entropy/`, on two weaknesses of entropy alone:

1. Entropy can fall for the wrong reason (two defenders commit to the ball, the roller is left at G ≈ 0).
   Half-life rewards the quick commit even when it's wrong. **Check: the coverage left over when the defense commits.**
2. Low entropy ≠ in position ("known but late"). **Check: arrival time of the committed defender,
   plus a softmax with a "guarding nobody" option so far-away defenders leak guard mass.**

For coaches, **time until recovery** stays a useful defensive metric, so it's measured directly.

Reuses the loader and held-out assignment fit of `acb_defensive_entropy/` (per-game LOGO weights from
`acb_defensive_entropy/outputs/assignment_fit.csv`).

```
../../.venv/bin/python build.py   # pass rows (2,879 passes) + pick timelines (1,314 picks), ~20 s
../../.venv/bin/python tests.py   # A/B/C below -> outputs/tests.log
```

## Definitions
* **Team entropy H(t)**: mean defender entropy, every 2 frames from −1 s to +3 s around each SkillCorner pick
  (non-handoff, 5v5, frontcourt).
* **Resolution frame**: first frame after the post-screen peak (0–1.5 s) where H falls halfway back to the pre-screen
  level. **Half-life** = resolution − peak (41% censored: the defense never settles before the chance ends or 3 s pass).
* **Hole** at resolution = Σ over off-ball attackers of max(0, 1 − G_k). `hole_w` weights it by a base receiver model's
  pass probability (threat); `hole_n` uses G from the guarding-nobody softmax.
* **Double commit**: two defenders with P > 0.6 on the same attacker.
* **Arrival time** T[j,k] = 0.3 s reaction at current velocity + straight line at 18 ft/s (~99th pct speed) to k's
  guarding point. **Late** = worst T for an off-ball attacker's primary defender at resolution.
* **Recovery (coach metric, observed, not modelled)**: each frame, pair defenders one-to-one to guarding points
  (Hungarian). The defense is "in shape" when the worst paired distance ≤ 6.57 ft (75th pct before the screen).
  `rec_team` = seconds after the pick until back in shape (0 if never out of shape); `rec_screen` = same for the
  two screen attackers only. Median 1.9 s and 1.2 s.

## Results (all held out by game, game-bootstrap CIs)

**A. Receiver choice at the pass (2,879 passes).** OOF log-loss, conditional logit over the 4 options.

| model | log-loss | vs previous |
|---|---|---|
| base | 0.947 | |
| + CDD | 0.790 | |
| + CDD + G | 0.764 | +0.026 [0.018, 0.036], 10/10 games |
| + CDD + G_null (c chosen in-fold → 8–10 ft) | 0.765 | vs G: −0.001 [−0.003, 0.001], 5/10 |
| + CDD + T_open (anyone's arrival) | 0.783 | vs CDD: +0.006 [0.002, 0.010], 8/10 |
| + CDD + G + T_assign (primary defender late) | 0.759 | vs G: +0.005 [−0.001, 0.009], 9/10 |

* The **guarding-nobody softmax doesn't help**: the data prefer large c (almost the plain softmax).
* **Lateness carries a little information G misses** (T_assign on top of G: 9/10 games, CI just touching 0).
  So point 2 is real but small at the pass.

**B. Picks (1,293).** Outcomes: points in the chance, and xPts of the first shot after the pick (SC shotQuality × value,
0 if no shot). Pick-level outcomes are noisy, so out-of-fold gains are mostly inside their CIs. Cluster-by-game
coefficients:

| metric | → points | → xPts |
|---|---|---|
| hole at resolution | **+0.28 pts per unit (t 5.0)**; OOF gain CI > 0 | +0.07 (t 1.7) |
| half-life | +0.03 (t 0.5) | +0.08 per s (t 3.8 in-sample) |
| rec_team (recovery) | **+0.07 pts per s (t 3.9)** | +0.04 per s (t 2.9) |
| rec_screen | +0.05 per s (t 1.6) | +0.03 per s (t 3.3) |
| double commit | +0.10 (t 1.3) | ns |
| late | +0.42 (t 2.4) | ns |

Fast / slow resolution × hole (unweighted, median splits), points per pick:

| | covered | hole |
|---|---|---|
| fast | 0.78 | 0.91 |
| slow | 0.73 | **1.03** |

* **The hole predicts points; half-life doesn't** (half-life only shows up in xPts). In other words:
  how much coverage is left decides the outcome, how fast the defense got there doesn't.
* Fast but wrong costs about +0.14 pts per pick vs fast and right. Within fast picks alone the hole coefficient is
  +0.16 (t 1.1), so the direction is there but not significant at this n.
* **Recovery time works as a coach metric**: each extra second until the team is back in shape ≈ +0.07 pts.
  rec_screen quartiles: 0.79 → 0.86 → 0.84 → 0.97 pts.
* By coverage: switch is fastest to recover (0.68 s median rec_screen) and gives up the least (0.69 pts);
  show has the most double commits (33%).

**C. Does the offense exploit the hole?** The next completed pass after resolution goes to the least-covered off-ball
attacker 34% of the time (25% by chance), and receivers carry more uncovered attention (0.148 vs 0.101 average).

## Stage 2: discount G by how far out of position the defender is (`stage2.py`)

    G_eff_k = Σ_j P[j,k] · q[j,k]       stage 1 P = who is guarding k; stage 2 q = how well

q shrinks with the defender's displacement from μ_k. Families tried: symmetric distance
`exp(−|D−μ|²/2s²)`; asymmetric (behind + lateral penalized, sagging toward the hoop free or half-price);
"beaten" (defender ≥ s ft farther from the hoop than his man → q = 0); arrival time beyond reaction; and a
**backward cone** (a punt-return kernel, flipped from a penalty into coverage credit): with d2 = depth
behind the attacker (apex 2 ft toward the hoop) and d1 = lateral offset, q = min(1, (L/d2)·exp(−½(d1/(w·d2))²)), so
trailing close → 1 and far or wide → 0. Defenders in front get 1 or the 6 ft distance penalty (L ∈ {3, 6, 10} ft,
w ∈ {0.5, 1}). 33 variants.
The variant is picked inside each training fold on receiver choice, so the picks never touch the selection.

**At the pass:** every fold picks the **symmetric s = 6 ft** penalty.
* G → G_eff: +0.0079 [0.0008, 0.0155], 8/10 games.
* G + G_eff: +0.0092 [0.0033, 0.0154], 8/10.
* Asymmetric, beaten and time versions all do worse. Being out of position hurts coverage in any direction;
  sagging isn't free.
* **Backward cone** (best: w = 1, L = 6 ft, distance penalty in front): worse than plain G at the pass
  (−0.005, 3/10 games) and worse than the 6 ft distance penalty (−0.013, 1/10). On picks: hole_cone +0.12
  (t 4.2), OOF +3.3 [−0.1, 6.9], 6/10, weaker than hole_eff. Likely reason: a defender trailing close behind is
  already beaten (no contest, no lane). The cone gives them full credit, but the offense treats that man as open.

**On picks** (points in the chance, cluster-by-game t, OOF MSE gain ×1000 vs coverage type only):

| at resolution | coef | t | OOF gain | games |
|---|---|---|---|---|
| hole (plain G) | +0.28 | 5.0 | +11.2 [2.2, 20.2] | 7/10 |
| **hole_eff (stage-2 G)** | +0.19 | **6.9** | +8.6 [3.8, 14.2] | **9/10** |
| displacement (P-weighted ft beyond 4) | +0.017 | 2.3 | +2.1 [−3.6, 7.8] | 6/10 |
| **hole_eff + rec_team** | | | **+9.3 [6.0, 12.4]** | **10/10** |
| hole_eff + entropy | entropy t 0.1 | | | |

* hole_eff is the most stable single measure. With recovery time it's the only model better in all 10 games.
* Entropy adds nothing once the hole is known. Displacement alone is weaker than the hole it feeds.
* Measured at a fixed +1 s instead of the resolution frame, nothing works. The resolution moment matters.

**Entropy × displacement at resolution** (median splits, points per pick):

| | in position | out of position |
|---|---|---|
| committed (low H) | 0.74 | **0.94** ← "known but late" |
| confused (high H) | 0.81 | 0.98 |

Committed but out of position gives up about 0.2 pts more than committed and in position. Entropy alone can't see that cell.

**Leak check** (end of `outputs/stage2.log`): for censored picks the resolution frame is the last frame, which can
be the shot. Restricted to uncensored picks that resolve ≥ 0.5 s before any shot (n = 713), the effects keep their size:
hole +0.32 (t 3.0), hole_eff +0.22 (t 3.3), rec_team +0.074 per s (t 2.7). Committed in vs out of position:
0.74 vs 0.86.

## Caveats
* Points per chance include everything after the pick. Chances can have several picks (all clustered by game).
* 41% of half-lives and 35% of rec_team values are censored at the window end; they are kept at the censor value.
* Many metrics were tried on one outcome. Treat t ≈ 2–3 results as suggestive. The robust ones are the hole → points
  link, recovery → points, and the pass-level tests.
* The arrival model's reaction time and top speed are set by hand, not fitted.

## Files
`common.py` (state, held-out assignment, guarding-nobody softmax, arrival time) · `build.py` · `tests.py` · `stage2.py` · `animate_late.py` (→ `outputs/animations/late_pick-191313-3-78.gif/.png`, a known-but-late pick-and-roll) ·
`outputs/tests.log`, `stage2.log`, `pick_stage2.parquet`, `pick_features.parquet`, `pass_rows.parquet`, `pick_curves.pkl`
