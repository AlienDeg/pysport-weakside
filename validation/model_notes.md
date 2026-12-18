# Defensive entropy: soft defensive assignment, guard mass and split attention

Project folder: `acb_defensive_entropy/` (standalone).

Competition prompt: *"What makes one shot better than another? Use tracking and contextual data to
explore how player positioning, defensive pressure, movement, spacing and game context influence shot
selection and shot quality."*

---

## 1. One-paragraph pitch

At every frame of a live half-court possession we estimate, for each of the 5 defenders, a probability
distribution over the 5 attackers: *who is this defender guarding right now?* From that 5×5 matrix we
read two numbers:

* **Guard mass** of an attacker, `G_k = Σ_j P(j → k)`: how much of the defense is on him. About 1 is
  normal; ~2 means he is drawing two defenders (a trap, a show, a help on the drive); near 0 means
  **nobody is on him: he is open, and the defense chose to leave him.**
* **Split attention** of a defender (the entropy of his row), `H_j = −Σ_k P(j → k) log P(j → k)`:
  0 = locked on one man; ln 2 ≈ 0.69 = split 50/50 between two men (the classic help defender);
  ln 5 ≈ 1.61 = guarding nobody in particular.

Guard mass is the first defensive feature in this repo to **add information beyond closest-defender
distance (CDD)** out of sample: on top of CDD it improves the prediction of **who receives the pass** in
10 of 10 held-out games, and split attention adds further. (On its own, CDD is the stronger single
feature; the two are complements, see §5.1.) It does **not** help for the ball-handler (shoot or not): there CDD
is enough. So the defensive information in assignment is **off-ball: who the defense is leaving.** That
is spacing and shot selection, in the prompt's own words.

---

## 2. Where the idea came from (provenance — read before citing)

Three ingredients, each with a different job:

| Ingredient | Source | Role here |
|---|---|---|
| Guarding-point model | **Franks, Miller, Bornn & Goldsberry (2015)**, *Characterizing the spatial structure of defensive skill in professional basketball*, Annals of Applied Statistics 9(1):94–121. [arXiv 1405.0231](https://arxiv.org/abs/1405.0231) · [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/1405.0231) · DOI 10.1214/14-AOAS799 | The engine: turns positions into P(defender → attacker) |
| Training labels | SkillCorner `matchups` intervals in `*_dynamic_events.json` | Only used to fit the model's 4 numbers |

**Franks et al.** model the mean position of a defender guarding attacker k as a convex combination
μ_k = γ_o·O_k + γ_b·B + γ_h·H (attacker, ball, hoop), observed position ~ Normal(μ_k, σ²), inside a
hidden Markov model whose hidden state is the matchup (sticky transitions, ρ ≈ 0.96–0.99), fitted by EM
**without labels** ("the defensive matchups are unknown"), validated by the "eye test". Their NBA
weights: **Γ̂ = (0.62 ± 0.02, 0.11 ± 0.01, 0.27 ± 0.02)** across 100 games (verified against the paper
on 2026-11-05).

**What is ours and what is not:**

* Not ours: the guarding-point formula (Franks).
* Ours: supervised fit on SkillCorner labels, frame-by-frame (no HMM), the defender-entropy and guard-mass
  reading of the probabilities, the guard-mass column sum as a
  spacing feature, and every validation test below.
* **Prior art to check before claiming novelty of the entropy:** Suraj Keshri's work extends Franks'
  model — *Automatic event detection in basketball using HMM with energy based defensive assignment*
  (Keshri, Oh, Zhang, Iyengar; JQAS 15(2):141–153, 2019) and his Columbia thesis *Essays in Basketball
  Analytics* ([academiccommons](https://academiccommons.columbia.edu/doi/10.7916/d8-1ghx-zy51)). A search
  summary suggested his NESSIS 2017 slides define a per-possession "defensive entropy" (fraction of time
  a defender spends on each attacker). **Unverified** (the slides PDF could not be text-extracted). If
  it holds, the honest framing is: Keshri = per-possession entropy of hard assignments; ours = per-frame
  entropy of soft probabilities + guard mass, tested as a predictor. An unrelated use of entropy in
  basketball: arXiv 2002.04148 (entropy of the defender's belief about the offense's next action).
* Football precedent: per-defender matchup probabilities are common (NFL Next Gen Stats coverage
  responsibility, HMM papers such as arXiv 2602.10784), but no published paper using their entropy as
  the metric was found.

Suggested one-line framing for the submission: *"A supervised, frame-by-frame version of Franks et
al.'s guarding-point model, fitted on SkillCorner matchups, lands on almost exactly their NBA weights
(0.63 / 0.14 / 0.23 vs 0.62 / 0.11 / 0.27); the entropy of each defender's row measures split attention
and the column sums measure guard mass."*

---

## 3. The model

For a frame with attackers O (5×2), defenders D (5×2), ball B, hoop H (attacking basket, raw tracking
coordinates, hoop x = ±40.75 ft):

```
w = softmax(θ_o, θ_b, θ_h)                       # weights sum to 1
μ_k = w_o·O_k + w_b·B + w_h·H                    # guarding point of attacker k
P(j → k) = softmax_k( −|D_j − μ_k|² / 2σ² )      # row-normalised over the 5 attackers
```

4 parameters (3 raw weights + log σ). Fitted by maximum likelihood of the SkillCorner matchup (the
attacker SC says defender j guards at that frame), Nelder–Mead, `assignment.py: fit`.

* **Frames:** every 5th frame (0.2 s) from each chance's `frontcourtFrame` to its `endFrame`, 5v5 only,
  all 10 players and the ball tracked. ~36–41k labelled defender-frames per game, ~390k total.
* **Leave-one-game-out (LOGO):** for each game, θ is fitted on the other 9 and the game is scored with
  its held-out θ. All downstream features (`assignment_frames.pkl`) use held-out parameters.
* **Hoop side:** `possessions[].leftHoop` → hoop at x = −40.75, else +40.75.

### Fit results (`outputs/assignment_fit.csv`)

| | w_attacker | w_ball | w_hoop | σ (ft) | top-1 vs SC | nearest attacker |
|---|---|---|---|---|---|---|
| LOGO mean (10 folds) | **0.633** | **0.140** | **0.227** | **4.57** | **0.847** | 0.738 |
| Franks et al. NBA | 0.62 | 0.11 | 0.27 | n/r | — | — |

Parameters are extremely stable across folds (w_attacker 0.628–0.637, σ 4.54–4.62). Top-1 agreement
with SkillCorner beats the nearest-attacker rule in every game (0.83–0.87 vs 0.71–0.76).

Caveats:
* **SkillCorner's matchups are themselves inferred**, not ground truth. 85% means "agrees with SC".
  In the pick-and-pop animation (game 184439) the model and SC disagree during the screen, and the
  court picture suggests the model is right (the screener's defender is standing next to the ball
  handler).
* **No temporal smoothing.** Franks' sticky HMM is what stops assignments flickering. Ours is
  per-frame, so entropy spikes can be noisier than an HMM version. Adding forward–backward with a
  sticky transition is a small extension.
* A single isotropic σ for all court locations.

---

## 4. Features

From each frame's 5×5 matrix P (rows defenders, columns attackers):

* **Guard mass** `G_k = Σ_j P_jk` (column sum). Σ_k G_k = 5.
* **Defender entropy / split attention** `H_j = −Σ_k P_jk log P_jk`.
* **Primary-defender entropy** of attacker k, `Hprim`: entropy of the defender with the largest P on k.
* `pmax`: that defender's P on k. `cdd`: closest-defender distance (the benchmark).

Helpers: `assignment_tests.py: frame_at(g, f, tol)` (nearest sampled frame), `att_feats(r, k, PL)`.

---

## 5. Tests and results (all out of sample: LOGO + game bootstrap)

### 5.1 Receiver choice — **works** (`assignment_tests.py`)

Question: when a pass is thrown, can we predict which of the 4 teammates gets it?

* Sample: completed, non-inbound frontcourt passes with a usable frame; ~2,850 passes per lag.
* Model: **conditional logit** over the 4 candidate receivers (choice sets), features as patsy cr-spline
  bases (df 3) centred within each choice set. Base = pass distance, rim distance, 3-pt flag, lane gap
  (closest defender to the passer→receiver segment). CDD capped at 20 ft, G at 2. Compared: +CDD, +G,
  +CDD+G, +CDD+G+H (H = primary-defender entropy).
* Evaluated at the pass release and 0.2 s / 0.48 s before (lag 0 / 5 / 12 frames).

| lag | +G over +CDD (OOF log-loss gain per pass) | games better | + entropy H on top |
|---|---|---|---|
| at the pass | **+0.0169 [+0.010, +0.025]** | **10/10** | +0.0095 (10/10) |
| 0.2 s before | +0.0077 | 9/10 | +0.0089 (9/10) |
| 0.48 s before | +0.0024 | 7/10 | +0.0073 (7/10) |

OOF log-loss per pass at the release (lower is better): base 0.971, +G 0.844, +CDD 0.819,
**+CDD+G 0.802, +CDD+G+H 0.793**. CDD alone beats G alone, and CDD adds more over G (+0.041) than G over
CDD (+0.017), so guard mass is a **complement** to distance: it captures something distance misses,
not a replacement. Likelihood-ratio tests in sample: G over CDD LR 102 (p 5e−22), H on top LR 57
(p 3e−12).

Reading: the passer finds the man the defense is leaving. Guard mass sees the help defender who is
"half on" two attackers, which distance to the nearest defender cannot.

### 5.2 Shoot or not at the catch — **null** (`assignment_selection.py`)

* 2,358 catches that start with a completed non-inbound pass, within 30 ft of the rim. Labels: the
  touch ends in a shot (FGX/FGM/FGX3/FGM3/FOU_S/BLK or a shot carrying the touchId); "quick" = shot
  within 1.0 s of the catch.
* SplineTransformer + logistic, LOGO. (G, Hprim) over location + CDD: **shot −0.0012 [−0.006, +0.004],
  4/10 games; quick shot +0.0003 [−0.004, +0.004]**. CDD over (G, H) still helps (+0.005 / +0.019).
  corr(CDD, G) at the catch = −0.70.

### 5.3 Summary of what the feature is for

| Question | Better than CDD? |
|---|---|
| Who gets the pass (off-ball) | **Adds over CDD, 10/10 games** (complement, not replacement) |
| Does the catcher shoot | No |

So: entropy / guard mass is a **spacing and shot-selection** metric (who is open, who the defense
chose to leave), not a shot-contest metric.

---

## 6. Animations (`animate_assignment.py`, outputs/animations/)

```
../../.venv/bin/python animate_assignment.py --n 2 --still   # explainer + open + help
../../.venv/bin/python animate_assignment.py --pnr --n 2 --still
../../.venv/bin/python animate_assignment.py --coach --still
```

Parameters in all animations = the mean of the 10 LOGO fits.

| File | What it shows |
|---|---|
| `explainer.gif` | Synthetic drive. Corner attacker A, driver B, A's defender X sags to help. Shows the guarding points μ (×), σ circles, bars P(X→A) vs P(X→B), X's entropy curve. Subtitle = the formula. |
| `explainer_coaches.gif` | Same drive in coach language: "Who is this defender really guarding?", × = "A's spot", bars "Where is X's attention?" (staying home vs helping, %), entropy = **"Defender's split attention"** (locked on his man → split). Captions: home on A → split while helping → committed to B, kick to the corner. End state checked: X is 86% on B, 14% on A. |
| `open_<game>_<frame>.gif` | Real passes that led to a shot and went to the **least-guarded** teammate who was **not** the one farthest from a defender (where G says something CDD does not). E.g. 184439: #25 Len alone under the rim, G = 0.04 vs ≥ 1.02 for everyone else. 178442: two defenders split between #0 and #10, #99 left in the paint (G 0.28). |
| `help_<game>_<frame>.gif` | Highest sustained defender entropy (rolling 5 sampled frames) in each of the top games. |
| `roll_<game>_<frame>.gif`, `pop_...` | Successful pick-and-roll / pick-and-pop (see below). |

Real-play layout: court with the hoop always on the right (180° rotation when the hoop is on the
left); line width/opacity = P(defender → attacker) (drawn if > 0.06); defender fill = entropy
(white → dark red, max ln 3); × = guarding point μ with a dotted line to its attacker; halo radius ∝ √G
and the G value next to each attacker; orange ring = ball handler (from SC touches); event banner
(SCREEN ±0.5 s around the pick frame, PASS during the pass, SHOT for 1 s after release). Right: the
5×5 P matrix (defender rows ordered by a Hungarian assignment on the first frame so it starts
diagonal), SkillCorner's matchup boxed in orange; guard-mass bars with a dashed "one defender's worth"
line (bars < 0.5 drawn light). Every 2nd frame (12.5 fps).

**Pick-and-roll / pop selection** (`pick_pnr`): SkillCorner has no roll/pop label, so: a `picks` event
(not a handoff) where the ball handler passes to the screener within 4 s and the screener **makes** a
shot within 2 s of the catch. Roll = shot ≤ 10 ft from the rim (43 in the 10 games); pop = ≥ 16 ft
(6). Ranked by the screener's minimum guard mass between the screen and the pass.
* `roll_179612_8790`: #0 Badio off #12 Sako's screen; two defenders on Badio (G 1.79), nobody rotates,
  Sako rolls with G 0.16 and scores.
* `pop_184439_109697`: #9 Huertas off #88 Mills; Huertas G 1.79, Mills pops with G 0.21 and hits.
* Caveat: SC tags both as "switch" coverage, yet nobody picks up the screener; they look like a hard
  show / trap. Don't quote SC coverage labels without checking the tracking.

---

## 7. Folder layout and how to run

```
acb_defensive_entropy/
  common.py                 paths, own tracking parser/cache (data/matches -> cache/), events, hoop, pos/vel
  assignment.py             fit (LOGO) -> outputs/assignment_fit.csv, outputs/assignment_frames.pkl
  assignment_tests.py       receiver choice (clogit) -> receiver_options.parquet
  assignment_selection.py   shoot-or-not at the catch -> selection_catch.parquet
  animate_assignment.py     all GIFs / stills -> outputs/animations/
  cache/  outputs/          generated (cache and tables git-ignored; animations kept)
```

From `validation/acb_defensive_entropy/`, with `data/matches/` present at the repo root:

```bash
../../.venv/bin/python common.py                    # parse tracking -> cache/ (~15 s total)
../../.venv/bin/python assignment.py                # ~1 min
../../.venv/bin/python assignment_tests.py > outputs/assignment_tests.log
../../.venv/bin/python assignment_selection.py > outputs/assignment_selection.log
../../.venv/bin/python animate_assignment.py --n 2 --still   # + --pnr, --coach
```

**Standalone:** reads only `data/matches/`, with its own copy of the tracking parser keeping
(frame, player_id, x, y) and the ball.

---

## 8. Data facts that matter here

* Player and ball tracks: 25 fps rows, information at ~10 Hz (positions are linear between 0.1 s knots).
  Velocities need ≥ 5–6 frame spans.
* SkillCorner: pass `endFrame` = touch `startFrame` = catch; shot `startFrame` = release.
* `chances[].offPlayerIds / defPlayerIds` give the lineups; `frontcourtFrame` starts the half court.
* `catch_and_shoot` can be None (use `.fillna(False)`); `release_distance` NaN for some shots.

---

## 9. Next steps (proposed, not built)

1. **Gravity over expected:** G an off-ball player draws vs E[G | location, ball position]. Player /
   team spacing value.
2. **Best available option at the shot:** the shooter's expected value vs the most open teammate's
   (weighted by low G) — a direct shot-selection metric.
3. **Possession-level defensive confusion:** team mean / peak entropy, and its link to the shot that
   follows.
4. HMM smoothing (Franks' sticky transitions) on top of the supervised emission model.
5. Verify Keshri's defensive-entropy definition and cite it.
