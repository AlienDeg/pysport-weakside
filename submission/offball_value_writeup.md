# What is a cut worth?

*Valuing off-ball movement in basketball*

Pablo Landeros & Pawel Kapuscinski

# Introduction

Basketball is played with one ball. At any moment, four of the five attackers don't have it. If one of them makes a
great cut and the shot rims out, the box score has no idea it happened. So we asked: **what is a cut worth, in points?**

To answer that, we build a **continuous value map** for each player without the ball. Every 0.4 seconds, we simulate the spots each off-ball player could reach in the next 1.2 seconds and estimate how many points the offense's next pass would be worth if it went to each one. We then fill in the space between those spots to get a continuous surface of what every reachable spot on the floor is worth. The value of an off-ball move is how much better its end point is than staying put.

## Great cut. No basket. No stat.

Here's a play we kept coming back to. Gran Canaria against Barcelona, first quarter. Mike Tobey (#18) hands the ball to
Kassius Robertson and sets a screen. The defense reacts and blitzes the ball, so Tobey cuts into the open lane. Robertson finds
him and he misses, so officially nothing happened. But even though the shot did not go in, he still created a very good look.

![The play from above. The map shows what every spot Tobey could reach is worth compared with staying put: blue is better, red is worse. Dashed: what he really did. Star: his best move.](figures/tobey_play.gif)

## How much was the cut worth?

Players who constantly create value with off-ball moves like this are easily overlooked by traditional box score stats. With our model, we want to give them credit. For this cut, that's **+0.13
points**. 

![Tobey's cut. The thick arrow is the 1.2 s we put a value on.](figures/tobey_cut.png)

## How every move gets a number

**To value an off-ball move, we need four components:**

1. <span class="c1">**Look value**</span>: how good would his shot be?
2. <span class="c2">**Pass value**</span>: how likely is the ball to get there, and what is the look worth if it does?
3. <span class="c3">**Defense**</span>: how would the defense react?
4. <span class="c4">**Off-ball movement**</span>: where could he go? Combine the other three and score every move he could make.

![How the four components come together. Coloured boxes are the components, dashed arrows are what one hands to the next.](figures/method.png)

What we get is a **move-value surface** for any player at any moment: a map of where he could go in the next 1.2 s and
what each spot is worth, with the defense reacting.

![Tobey's move-value surface as he starts his cut: every spot he can reach, coloured by the value of the offense's next pass. Star: best move. Dashed: what he really did.](figures/tobey_reachable_value.png)

# Data

For this competition, we had SkillCorner tracking (25 Hz) and events for 10 open Liga ACB games. We use every live half-court frame, every 0.4 s, where
the same player holds the ball for the next 1.2 s: **16,261 moments and 65,044 off-ball player-moments**.

We never score a game with a model that learned from it. Each game gets its own look, pass and defense models, trained on
the other nine to keep the evaluation as fair and unbiased as possible.

![](figures/held_out_games.png)

# Four components to value a move

## 1) Look value: what is a shot worth?

When Tobey gets the ball, he's 12 ft from the rim with a defender 4 ft away. That look is worth **0.83 points**.

So we built a frame-level shot-make model that scores a shot from any spot, given the spatial configuration of defenders, teammates and motion features of the ball handler. This model is a gradient-boosted model (xgboost) with 32 inputs trained on SkillCorner's shotQuality index, their estimate of the make probability, rather than on makes and misses: the same information with far less noise. As such, the final look value is computed as:

$$\text{look value} = P(\text{make}) \times (2 \text{ or } 3 \text{ points})$$

![What the model sees when Tobey gets the ball.](figures/tobey_look.png)

| Group | Variables |
|---|---|
| Shooter | distance and angle to the rim; speed, acceleration, direction of motion relative to the rim |
| Closest teammate | distance, angle, speed, acceleration, direction of motion relative to the shooter |
| Closest defender | distance, angle, speed, acceleration, direction of motion relative to the shooter |
| Second-closest defender | distance, angle, speed, acceleration, direction of motion relative to the shooter |
| Context | shot clock, period, dribbles before the shot (0 at a catch), rim distance × shot clock |

**Check:** on 1,407 held-out shots it explains 55% of the variance in shotQuality, and it predicts real makes better than
the same model trained on makes and misses in **10 of 10** games (log-loss 0.637 vs 0.659).

Scored at every attacker's spot in every frame, it draws the shot chart you'd expect: higher expected points at the rim and outside the arc.

![The average look across the floor, in expected points per shot.](figures/look_heatmap.png)

## 2) Pass value: what is the next pass worth?

A good look only matters if the ball gets there. To assess how likely the ball is to get to each player, two models answer the question:

* **Who gets the pass:** a logit over the four teammates, from pass length, the passing lane, the closest defender and the
  distance to the rim.
* **Where he catches it:** a moving receiver doesn't catch the ball where he stands. We use a conditional kernel density estimate,
  with weights from a random forest, to get a continuous map of the spots where he is likely to catch it.

Then, since we already have the value of a shot taken from any spatial configuration, the pass value is expressed as:

$$\text{pass value} = \sum_{k=1}^{4} P(\text{pass to } k) \times \mathbb{E}\big[\text{look value at } k\text{'s catch spot}\big]$$

Tobey gets the next pass **75%** of the time, and his look is worth **1.30 points**. Add up all four teammates, and
Robertson's next pass is worth **1.26**.

![Left: where the next catch is expected, with each teammate's pass probability. Middle: the look value if the ball were there. Right: the two combined, the value where the ball is likely to go.](figures/tobey_pass.png)

**Note: The pass model is descriptive.** Because of how it is built, its output describes where passes usually go, not where they should go. A move that gets a player
open where passers never look gets little credit.

## 3) Defense: how would they react?

Since we are generating hypothetical movements for the offensive players, *a hypothetical move requires a hypothetical defensive reaction*. Defenders aren't just going to stand there and watch if a player cuts to the basket rather than drifting away from it. Moving changes the defense. This component predicts how, and it is where coverage and entropy come in.

**Change the move and the defense changes.** If Tobey pops instead of cutting, the defenders end up in
different places. That play never happened, so we can't use what Barcelona really did. We need a model of how teams in
this league defend.

![The same moment, two moves, each with its own simulated defense. Left: the cut Tobey really made. Right: he pops instead.](figures/tobey_cut_vs_pop.gif)

The cut ends with 2 ft of space and the pop with 8, but a lot further from the rim.

### Who is guarding whom?

In their paper, *Characterizing the spatial structure of defensive skill in professional basketball*, Franks, Miller, Bornn & Goldsberry (2015) found a way to derive from tracking data that **a defender guards a point, not the man.** The spot a defender should be in to guard attacker *k*
is a mix of the man, the ball and the hoop:

$$\mu_k = w_o O_k + w_b B + w_h H$$

Each defender's attention is a softmax over the five guarding points, so the closest defender to a shooter can be guarding
someone else. Fitted on SkillCorner's matchups, our weights (0.63 / 0.14 / 0.23) land almost exactly on Franks' NBA ones
(0.62 / 0.11 / 0.27).

From that 5×5 attention table we get:

* **Coverage** (column sum): how many defenders' worth of attention is on an attacker. 1 = guarded, 2 = doubled, 0 = left
  alone.
* **Split attention** (row entropy): is the defender locked on one man or caught between two?

**Screens split attention.** A screen doesn't have to beat a defender physically. It's enough to make two defenders unsure
who has whom. The same happens on a drive, when a help
defender is caught between his man and the ball:

![A drive in coach language: the corner defender's attention slides from his man to the driver, then the kick-out.](figures/explainer_coaches.gif)

### The simulated defense

A neural network predicts where every defender goes in the next 0.4 s, from the positions and velocities of all ten
players and the ball, plus coverage and how split the defender's attention is.

We train this model and predict the defender's position 0.4 s later. In order to match the points in time established on our projected movement model, we roll it forward three steps (1.2 s) against the new move, then compute the pass value (2) on the result. It is worth noting that given the type of data and sample size we have, this model **imitates how ACB defenses react; it is not an optimal defense model.**

**Validating the model:** on the 65,044 moves players really made, the simulated defense ends up as close to the mover as the real one
did: **0.02 ft apart on average**, correlation 0.90. It only lags on players moving *away* from the rim, where it gives
about 0.4 ft too much room.

![Distance from the mover to his closest defender after 1.2 s, simulated vs real.](figures/defense_check.png)

## 4) Off-ball movement: what was the cut worth?

**Where can the player actually go?** A player can't teleport. He is already moving in a certain direction, and that limits the spots he can reach in the next 1.2 seconds. To find them, we start from his current position and velocity and simulate what happens if he accelerates in a given direction for the full 1.2 s. We repeat this for 24 directions, evenly spaced around him, and four levels of effort: 25%, 50%, 75% and 100% of an attacker's top acceleration.

To keep the moves realistic, we take the limits from the data: the 99th percentile of attackers' acceleration (19.9 ft/s²) and speed (15.6 ft/s) across the 10 games. Because every path starts from his current velocity, continuing the way he is already moving takes him further than turning around.

That gives 96 simulated moves. We add three more: keeping his current velocity, braking to a stop, and the move he really made. After dropping the ones that end out of bounds, we are left with about 73 moves per player-moment on average. Tobey, with open floor all around him, has all 99.

![Every spot Tobey can reach in the next 1.2 s. Dashed: what he really did.](figures/tobey_reachable.png)

**What each move is worth.** Now we can score every move he could make. Each one gets its own reaction from the defense model (3), then its pass value (2). The ball
and the other four attackers follow the recording. Yellow is worth more, purple is worth less:

![The same moves, coloured by the value of the offense's next pass. Star: best move. Dashed: what he really did.](figures/tobey_reachable_value.png)

**What the cut was worth.** To answer this, we compare the action with staying put, against the same simulated defense:

$$\text{value of the cut} = \text{pass value if he cuts} - \text{pass value if he stays} = 1.047 - 0.914 = \mathbf{+0.13}$$

We then interpolate between these reachable points to get a smooth value surface of the places on the floor the player can move to:

![Every spot compared with staying put. Blue is better, red is worse.](figures/tobey_cut_value.png)

In this case, the Tobey cut provided 0.13 points. That sounds small, but it's about one second of movement without the ball, and it's in the **top 6%** of the 65,044 player-moments we measured.

It also isn't only about his own shot. By cutting, Tobey's look goes from 0.83 to 1.07, and the chance that the pass goes
to Metu, with a 0.99 look, goes from 32% to 54%. The value counts the mover's own look *and* what his move does for his
teammates.

### Was there something better?

One question that naturally arises when creating a value framework is whether the player is finding the optimal action compared to the model outputs. To answer that, we compare every move available in his value map with the one he really made:

$$\Delta V = \text{future pass value(move)} - \text{future pass value(his real move)}$$

For Tobey, a slightly straighter run to the free throw line was worth 0.14 more. However, **the best move is normally an upper bound.** It is the best of about 73 estimates, so any single point might be a bit inflated. The actual shape of the surface is more trustworthy than the point estimates.

# Results

In this section we showcase some other plays where off-ball movement results in a good scoring opportunity, through the lens of our framework.

**1. He found the move: Walter Tavares (#22, Real Madrid), dive to a dunk.** Three seconds before the catch, 26 ft out, the
surface already points at the rim: a dive is worth +0.49 over his slower drift. He goes a beat later. At his last read, his
best move is the one he makes, to within half a foot. The pass comes, and he dunks it.

![](figures/surface_chance-184439-2-89_36019.gif)

**2. The best move can be no move: Hugo Benítez (#2, Manresa), corner three.** He relocates from under the rim to the
corner, and once he's there every other spot is red. He stays, catches and hits the three.

![](figures/surface_chance-114243-4-196_59183.gif)

**3. The roll he didn't take: Aleksander Balcerowski (#2, Málaga), after a ball screen.** Two defenders are still tangled
up in the screen and the whole lane in front of him is blue. He stays put, 22 ft out. A roll was worth +0.79. The
possession ends with a missed stepback three.

![](figures/surface_chance-179612-1-15_59127.gif)

## When is a cut worth the most?

Tobey went when the defense had committed to the ball, and that's the pattern in all 10 games. The best cut to the rim is
worth **0.24 points** when the defender has left the line between his man and the ball, and 0.05 when he sits on it. It's
worth 0.17 when the defender is splitting his attention between two men, and 0.04 when he's locked on.

Players take little of it: when the line is open, the real move gains 0.02 of the 0.24 available.

![](figures/when_cut.png)

## Best moves collide

One caveat we found is that each player's best move is computed with his teammates frozen. However, this is far from actual basketball dynamics. Sometimes players should move in a different direction than a teammate to avoid bringing a defender over to him. So when we ran the simulations and put all four off-ball players on their best moves at once, two of them ended within 5 ft of each other in **29%** of moments (real players: 7.5%). They'd be stepping on each other's toes.

We alleviate this by choosing the moves *together* and accounting for teammates' moves, one player at a time:

1. We score every reachable move for all four off-ball players, and the one with the most to gain goes first. His best move is locked in.
2. We re-score the remaining players with that move in place, so their options now account for where he is going and how the defense reacts to him.
3. The next player with the most to gain picks his best move, as long as it doesn't end within 5 ft of a teammate's chosen spot or pass within 3.5 ft of his path.
4. We repeat until all four players have a move. If nothing fits for a player, he keeps the move he really made.

Choosing the moves together gains the offense **+0.40 points** on its next pass, against **+0.28** when everyone takes his own best move at once, and it is better in 96% of moments.

![Each off-ball player's best move with his teammates frozen (left) and the four moves chosen together (right).](figures/coord_chance-114086-2-55.png)

# Applications

This works on any game with SkillCorner tracking, so the framework to value off-ball movement can easily be extended via our API to any chance. The code, the trained models and the viewer are in
[the repo](../README.md).

## Video analysis

The ability to quantify off-ball movement enables us to quickly pull up the possessions where an off-ball move really mattered. Instead of watching a full game to find them, an analyst can sort every chance by the value a player added, or by the value he left on the floor, and go straight to those clips.

From there, the viewer lets us pick a play and a player and ask: what if he'd taken another path off that screen? In the play below, Robertson comes off a screen and drifts away from the basket. The surface shows that staying along the arc was the better option, and by how much.

![Robertson comes off a screen and drifts out (dashed). Another path was worth +0.62.](figures/robertson_what_if.png)

## Coaching

The same surface can be used as a teaching tool. Rather than telling a player that he should have cut, a coach can show him where the space was, how the defense would likely have reacted, and which teammate would have benefited. It also helps to teach *when* to go: the best cuts come when the defender loses the line between his man and the ball, or is caught between two men. And since we can choose the four moves together, it can be used to study the spacing of the whole team, not just one player.

## Scouting and player development

With a tool like this, scouts can start to measure who reads the floor well without the ball. Two players with the same box score can be very different off the ball: one finds the open spot possession after possession, and the other stands and watches. Comparing each player's real moves with the ones he could have made puts a number on that difference.

For player development, the same comparison can be tracked over time and split by situation, such as after setting a screen, after a handoff or on the weak side, to see which reads a player already makes and which ones he needs to work on. Ranking players reliably would take more than the 10 games we have here, but the framework is ready for a full season of data.

# Limitations and future work

* **The defense is typical, not optimal.** The model is trained on what ACB defenses usually do. A perfect one that minimizes coverage holes would take away more value.
* **The best move is an upper bound.** It's the best of about 73 estimates, so any single point might be a bit inflated. The shape of the
  surface is more trustworthy than the point estimates.
* **Pass value is narrow.** It's the value of the next pass, assuming one happens. It leaves out the holder's own shot,
  turnovers, and what the receiver does after the catch.
* **Bodies are not fully accounted for as obstacles.** There may be bodies in the way of a simulated path, and the arrival times don't reflect that.
* We are not solving basketball, but trying to build a tool that helps understand the sport better. And a great cut is worth something, even when the shot doesn't fall.

# References

Cervone, D'Amour, Bornn & Goldsberry (2016). A multiresolution stochastic process model for predicting basketball
possession outcomes. *Journal of the American Statistical Association* 111(514).

Fernández & Bornn (2018). Wide open spaces: a statistical technique for measuring space creation in professional
soccer. *MIT Sloan Sports Analytics Conference*.

Franks, Miller, Bornn & Goldsberry (2015). Characterizing the spatial structure of defensive skill in professional
basketball. *Annals of Applied Statistics* 9(1).

Spearman (2018). Beyond expected goals. *MIT Sloan Sports Analytics Conference*.
