###############################################################################
############################## OPENNESS UTILS #################################
###############################################################################
#' Functions for openness on single frames (stage 2 of the assignment).
#'
#' Stage 1 P = who is guarding k. Stage 2 q = how well: the guard mass is discounted by
#' how far the guarding defender is from k's guarding point (symmetric penalty, s = 6 ft,
#' the variant every LOGO fold picked on receiver choice):
#'   q[j, k]  = exp(-|D_j - mu_k|^2 / 2 s^2)
#'   G_eff_k  = sum_j P[j, k] * q[j, k]
#'   hole     = sum over off-ball attackers of max(0, 1 - G_eff_k)   (uncovered attention)
#' Every frame uses its game's held-out (LOGO) weights from outputs/assignment_fit.csv.
#' Single frame: O, D, V are 5 x 2 matrices (rows = players), ball and hoop are c(x, y).

S_OPEN <- 6.0 # ft, stage-2 penalty scale
TAU <- 0.3    # s, reaction time for arrival
VMAX <- 18.0  # ft/s, ~99th pct of player speed


#' Function that returns a game's held-out weights and sigma from the fit table
game_params <- function(fit_, game_id_) {
  r <- fit_[as.character(fit_$game) == as.character(game_id_), ]
  return(list(w = c(r$g_off, r$g_ball, r$g_hoop), sigma = r$sigma))
}


#' Function that returns the state of one frame (O, D, defender velocity V, ball) or NULL
#' if anybody or the ball is missing. Velocity over VEL frames back, 0 where missing
frame_state <- function(trk_, off_, dfn_, frame_) {
  if (frame_ - VEL < 0 || frame_ + 1 > nrow(trk_$ball)) return(NULL)
  O <- lookup_xy(trk_, off_, rep(frame_, 5))
  D <- lookup_xy(trk_, dfn_, rep(frame_, 5))
  D0 <- lookup_xy(trk_, dfn_, rep(frame_ - VEL, 5))
  ball <- trk_$ball[frame_ + 1, 1:2]
  if (anyNA(O) || anyNA(D) || anyNA(ball)) return(NULL)
  V <- (D - D0) * 25 / VEL
  V[is.na(V)] <- 0
  return(list(O = O, D = D, V = V, ball = ball))
}


guard_points <- function(w, O, ball, hoop) {
  mu <- w[1] * O
  mu[, 1] <- mu[, 1] + w[2] * ball[1] + w[3] * hoop[1]
  mu[, 2] <- mu[, 2] + w[2] * ball[2] + w[3] * hoop[2]
  return(mu)
}


#' Squared distance from every defender (rows) to every guarding point (columns): 5 x 5
dist2_to <- function(D, mu) {
  return(outer(D[, 1], mu[, 1], "-")^2 + outer(D[, 2], mu[, 2], "-")^2)
}


#' Function that returns P (5 defenders x 5 attackers) and the guarding points of one frame.
#' With nobody_c: the softmax gets a 'guarding nobody' option with logit -c^2 / 2 sigma^2,
#' so a defender far from everybody leaks mass (rows sum < 1)
assign_frame <- function(par_, O, D, ball, hoop, nobody_c = NULL) {
  mu <- guard_points(par_$w, O, ball, hoop)
  u <- -dist2_to(D, mu) / (2 * par_$sigma^2)
  if (!is.null(nobody_c)) u <- cbind(u, -nobody_c^2 / (2 * par_$sigma^2))
  e <- exp(u - apply(u, 1, max))
  P <- e / rowSums(e)
  return(list(P = P[, 1:5], mu = mu))
}


entropy_rows <- function(P) {
  return(-rowSums(P * log(pmin(pmax(P, 1e-12), 1))))
}


#' Stage-2 guard mass per attacker
open_mass <- function(P, D, mu, s = S_OPEN) {
  q <- exp(-dist2_to(D, mu) / (2 * s^2))
  return(colSums(P * q))
}


#' Uncovered attention on the attackers in `who`
hole <- function(G_eff, who) {
  return(sum(pmax(0, 1 - G_eff[who])))
}


#' Ball holder: closest attacker to the ball if within r ft, else keep the previous one
holder <- function(O, ball, prev = NULL, r = 4.0) {
  d <- sqrt((O[, 1] - ball[1])^2 + (O[, 2] - ball[2])^2)
  if (min(d) <= r || is.null(prev)) return(which.min(d))
  return(prev)
}


#' Seconds for defender j (rows) to reach guarding point k (columns):
#' reaction TAU at current velocity, then a straight line at VMAX
arrival <- function(D, V, mu) {
  p <- D + V * TAU
  return(TAU + sqrt(dist2_to(p, mu)) / VMAX)
}
