# Where should you go without the ball?

# Introduction

**What makes an off-ball move good?** The usual answer is "he got open": the closest defender is far away. That
answer measures the defender, not the move. It doesn't say *where* he should have gone, what the defense would have
done about it, or whether the ball could ever reach him there.

Take one play. Gran Canaria against Baskonia. Louis Labeyrie (#21) sets an off-ball screen on the left wing for
Kassius Robertson (#30), and Robertson's defender, Trent Forrest, trails him over the top.

Freeze it 0.7 s after the screen. Robertson flares back out toward the top of the arc. If he had curled tight toward
the elbow instead, a pass to him would have been worth **1.31 points instead of 0.95**, and the offense's next pass
**+0.17** points better, with the defense allowed to react. Every move that takes him back out is red.

![Every spot Kassius Robertson can reach in the next 1.2 s after the screen, coloured by how much better (blue) or worse (red) the offense would be than with what he did. Star: best move. Dashed: his real path.](figures/surface_chance-114086-2-55_32336_still.png)

There is a catch. At the same moment, Kur Kuath's (#23) best move is **the same spot**. Each is right on his own;
together they would be standing on each other's toes. The possession ends with nothing.

**To value an off-ball move, we need four components:**

1. **Look value**: what would a shot from the spot he moves to be worth?
2. **Pass value**: how likely is the ball to get to that spot, and what is the look worth when it does?
3. **Defense**: these are hypothetical moves, so we have to account for how the defense would react to them. We
   use coverage, Franks' measure of who is guarding whom, to train a model that moves the defenders.
4. **Off-ball movement**: combine the three to value every move he could make, against the one he made.

![How the four components come together. Coloured boxes are models, white boxes are features, dashed arrows are a model's output.](figures/pipeline.png)

What we find: a **move-value surface** for any player at any moment, a map of where he should go in the next 1.2 s
with the defense reacting. Two notes fall out of it: players' individual best moves often collide, and a cut is worth
the most when the defender has left the line between his man and the ball.

# Data

SkillCorner tracking (25 Hz) and events for 10 ACB games. We use every live half-court frame, every 0.4 s, where
the same player holds the ball for the next 1.2 s: **16,261 moments and 65,044 off-ball player-moments**.

Every model is **held out by game**. The look, pass and defense models never see the game they are scored on, so a
result only counts if it holds on games the models weren't fit on:

![](figures/held_out_games.png)

# Four components to value a move

## 1) Look value: What is a shot worth?

A frame-level shot-make model scores a catch-and-shoot from any spot, against the defense around it. It is trained
on SkillCorner's **shotQuality**, their estimate of the make probability, rather than on makes and misses: the same
information with far less noise. Look value = P(make) × 2 or 3 points.

| Group | Variables |
|---|---|
| Shooter | distance and angle to the rim; speed, acceleration, direction of motion relative to the rim |
| Closest teammate | distance, angle, speed, acceleration, direction of motion relative to the shooter |
| Closest defender | distance, angle, speed, acceleration, direction of motion relative to the shooter |
| Second-closest defender | distance, angle, speed, acceleration, direction of motion relative to the shooter |
| Context | shot clock, period, dribbles before the shot (0 at a catch), rim distance × shot clock |

A gradient-boosted model (xgboost) on these 32 inputs. **Check:** on 1,407 held-out shots it explains 55% of the
variance in shotQuality, and on real makes it beats the same model trained on makes and misses in **10 of 10** games
(log-loss 0.637 vs 0.659).

Scored at every attacker's spot in every frame, it has learned the shape of a modern shot chart: about 1.3–1.4
points at the rim, 1.1–1.2 in the corners, 1.0 above the break, 0.7 in the midrange.

![](figures/look_map.png)

The look only sees distances. Who is guarding whom comes in with the defense model (3).

## 2) Pass value: What is the value of a pass?

Two models answer the passer's question:

* **Who gets the pass:** a logit over the four teammates, from pass length, the passing lane, the closest defender,
  and each teammate's position and velocity.
* **Where he catches it:** a moving receiver doesn't catch the ball where he stands. A catch-location model spreads
  each receiver over the spots where he would catch it.

$$\text{pass value} = \sum_{k=1}^{4} P(\text{pass to } k) \times \mathbb{E}\big[\text{look value at } k\text{'s catch spot}\big]$$

One pass, Real Madrid against Tenerife. Walter Tavares (#22) is alone under the rim: the model gives him **49%** of
the pass and **1.78 points** at his catch spot. The pass value of the moment is 1.21. The ball goes to Sergio Llull,
36 ft out, worth 0.40.

![Left: where the next catch is expected, with each teammate's pass probability. Middle: the look value if the ball were there. Right: the two combined, the value where the ball is likely to go. ×: where the ball was caught.](figures/pass_184439_69347.png)

**Check:** the receiver model puts 0.57 on the real receiver (0.25 by chance). A receiver's look averaged over his
catch spots matches his look at the real catch (r = 0.95), and beats his look where he stood in **10 of 10** games.

**The pass model is descriptive.** It says where passes usually go, not where they should go. A move that gets a
player open where passers never look gets little credit. Pass value also assumes a pass happens: it leaves out the
holder's own shot, turnovers, and what the receiver does after the catch (see Limits).

## 3) Defense: Building a defensive movement model

Moving changes the defense. This component predicts how, and it is where coverage and entropy come in.

### Who is guarding whom?

**A defender guards a point, not a man.** Franks et al. (2015) put the spot a defender should be in to guard
attacker *k* at a mix of the man, the ball and the hoop:

$$\mu_k = w_o O_k + w_b B + w_h H$$

Each defender's attention is a softmax over the five guarding points, so the closest defender to a shooter can be
guarding someone else. Fitted on SkillCorner's matchups, our weights (0.63 / 0.14 / 0.23) land almost exactly on
Franks' NBA ones (0.62 / 0.11 / 0.27).

From that 5×5 attention table:

* **Coverage G** (column sum): how many defenders' worth of attention is on an attacker. 1 = guarded, 2 = doubled,
  0 = left alone. This is Franks' *attention*, computed every frame.
* **Split attention H** (row entropy): is the defender locked on one man or caught between two?
* **Hole**: the attention missing across the off-ball attackers.

![A drive in coach language: the corner defender's attention slides from his man to the driver, then the kick-out.](figures/explainer_coaches.gif)

**Screens split attention.** On a pick, two defenders go to the ball handler (G 1.79), nobody rotates, and the
roller catches with G 0.16:

![Pick-and-roll: the screen pulls two defenders onto the ball handler and leaves the roller alone.](figures/roll_179612_8790.gif)

A screen doesn't have to beat a defender physically. It is enough to make two defenders unsure who has whom.

### The ghost defense

A neural network trained on the other nine games predicts where every defender goes in the next 0.4 s. It uses the
positions and velocities of all ten players and the ball, plus **coverage** and split attention from the assignment
table above, recomputed at every step: coverage is what tells a defender that his man is getting away. It *imitates* how ACB defenses react; it is not an optimal defense. We roll it forward three steps
(1.2 s) against the new offense, then re-run the pass value (2) on the result.

![The same Real Madrid possession against the real Tenerife defense (left) and the ghosts (right). Every 1.2 s, the horizon the defense model uses, the ghosts restart from the real defenders and then move on their own.](figures/ghosts_chance-184439-2-89.gif)

**Check 1:** adding coverage and entropy improves the ghosts' prediction of real defenders in **10 of 10** held-out
games.

**Check 2:** on the 65,044 moves players really made, the ghosts end up as close to the mover as the real defense
did: **0.02 ft apart on average**, correlation 0.90, and within 0.2 ft on hard cuts to the rim. They lag only on
players moving *away* from the rim, where they give 0.4 ft too much room.

![](figures/ghost_check.png)

## 4) Off-ball movement: Valuing off-ball movement

**Where he can go.** A player can't teleport: he has momentum. From his current position and velocity we push him
with a constant acceleration for 1.2 s, in 24 directions at four strengths, capped at the 99th percentile of
attackers' acceleration (19.9 ft/s²) and speed (15.6 ft/s) in these games. Add "keep going", "stop" and what he
really did: about 73 moves per player-moment. The reachable area is lopsided: forward is cheap, reversing is
expensive.

**What each move is worth.** Each move gets its own reaction from the defense model (3), then its pass value (2). The ball and the
other four attackers follow the recording. We score every move against what the player actually did:

$$\Delta V = \text{future pass value(move)} - \text{future pass value(his real move)}$$

This credits the mover's own look *and* what his move does for his teammates: if he drags a defender, someone
else's look improves. Mapping ΔV over every reachable spot gives the **move-value surface**, like Robertson's in
the introduction. The gap between a player's best and worst reachable move is 0.29 points at the median moment.

# Results

Across 65,044 moments, the real move ranks at the **64th percentile** of the moves a player could reach, and the best
one beats it by **0.06 points** at the median (an upper bound: the best of ~73 noisy estimates is biased up). Four
possessions show what the framework sees.

**1. He found the move: Walter Tavares (#22, Real Madrid), dive to a dunk.** Three seconds before the catch, 26 ft
out, the surface already points at the rim: a dive ending 10 ft out is worth +0.49 over his slower drift. He goes a
beat later. At his last read, 20 ft out, his best move is the one he makes, to within half a foot (+0.02). The pass
comes; dunk, shotQuality 97.6.

![](figures/surface_chance-184439-2-89_36019.gif)

**2. The best move can be no move: Hugo Benítez (#2, Manresa), corner three.** He relocates from under the rim to
the corner, and at every read on the way the best move is worth at most 0.03 more than his. In the corner, every
reachable spot is red: the best move is to stay (+0.01). He stays, catches and hits the three (shotQuality 45.8).

![](figures/surface_chance-114243-4-196_59183.gif)

**3. The roll he didn't take: Aleksander Balcerowski (#2, Málaga), after a ball screen.** He screens for Nihad
Dedovic (#14). 0.7 s later, two defenders are still tangled up in the screen within 6 ft of him, and the whole lane
in front of him is blue. He stays put, 22 ft out. A roll was worth +0.79 (catch look 0.73 → 1.79), the kind of
large gain that is partly the best-of-73 effect. Dedovic ends the possession with a missed stepback three.

![](figures/surface_chance-179612-1-15_59127.gif)

**4. The team left value on the floor: Gran Canaria, chance-114086-2-55, the possession from the introduction.** Kur Kuath's surface over the whole
possession: at 5.7 s he drifts away from the rim, and stepping into the gap was worth +0.39.

![](figures/surface_chance-114086-2-55_19426.gif)

And all four off-ball players. At 5.7 s, the four individual bests together are worth +0.22; chosen together, +0.42:
Labeyrie dives toward the rim instead of drifting up toward Kuath, and Brussino runs to the corner.

![Each on his own (left) vs as a team (right), every read of the possession.](figures/team_chance-114086-2-55.gif)

> **Note: best moves collide.** Each player's best move is computed with his teammates frozen. Put all four off-ball
> players on their best moves at once and in **29%** of moments two of them end within 5 ft of each other (real
> players: 7.5%), like Robertson and Kuath in the introduction. Moving all four at once gains +0.28 points, not the +0.45
> their solo gains add up to. Choosing the moves *together* (the player with the most to gain first, the defense
> reacting, the others re-scored around him) gets +0.40, better in 96% of moments and in all 10 games.
>
> ![Each off-ball player's best move with his teammates frozen (left) and the four moves chosen together (right).](figures/coord_chance-114086-2-55.png)

> **Note: when a cut is worth the most.** The same coverage and split attention that move the ghosts also say *when* to
> go. The best rim cut (ending within 12 ft of the rim, at least 6 ft closer) is worth **0.24 points** when the
> defender has left the line between his man and the ball (angle under 60°), and 0.05 when he sits on it. It is worth
> 0.17 when the defender is splitting his attention between two men, 0.04 when he is locked on. His distance from his
> guarding point matters a third as much as the angle: close is not the same as in position. All of this holds in 10
> of 10 games, and players take little of it: at angles under 60°, the real move gains 0.02 of the 0.24 available.
>
> ![](figures/when_cut.png)

# Limits

* **Cuts are scored against a typical defense, not an optimal one.** The ghosts imitate how ACB defenses react;
  they don't minimize openness. If anything they defend slightly *tidier* than real teams (they leave a little less
  open attention), so they don't hand cuts free value. A perfect defense would take away more of it.
* **Upper bound.** The best move is a maximum over about 73 noisy estimates, so "value left" is inflated. The
  coordinated plan maximizes four times and is inflated more. Rankings and the shape of the surface are more
  trustworthy than the level.
* **Does moving well win?** Offenses whose players move better score more in that chance (8/10 games), but the shot
  they get is not better by shotQuality. Shooters' moves before the catch are only slightly better than their
  teammates' (66th vs 64th percentile). We don't claim the surface predicts points.
* **Pass value is narrow.** It is the value of the next pass, assuming one happens. It leaves out the holder's own
  shot, turnovers and interceptions, and what the receiver does after the catch: every catch is scored as a
  catch-and-shoot. This flatters catches near the rim, where a big may not shoot.
* **The rest of the offense replays what happened** when one player is scored alone. Teammates' paths were a reaction
  to the mover's *real* move.
* **Bodies are not obstacles, and screens aren't moves.** Paths ignore players in the way. A screener gets no credit
  for the man he frees.
* **10 games.** The patterns hold game by game, but 10 games are too few to rank players: a player's average
  move quality is only moderately stable between the two halves of a game (r = 0.35).

# References

Cervone, D'Amour, Bornn & Goldsberry (2016). A multiresolution stochastic process model for predicting basketball
possession outcomes. *Journal of the American Statistical Association* 111(514).

Fernández & Bornn (2018). Wide open spaces: a statistical technique for measuring space creation in professional
soccer. *MIT Sloan Sports Analytics Conference*.

Franks, Miller, Bornn & Goldsberry (2015). Characterizing the spatial structure of defensive skill in professional
basketball. *Annals of Applied Statistics* 9(1).

Spearman (2018). Beyond expected goals. *MIT Sloan Sports Analytics Conference*.
