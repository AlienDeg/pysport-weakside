###############################################################################
############################# ASSIGNMENT UTILS ################################
###############################################################################
#' Functions for the soft defensive assignment (Franks et al. 2015 guarding point).
#'
#' Guarding point of attacker k:  mu_k = w_o * O_k + w_b * Ball + w_h * Hoop   (weights sum to 1)
#' P(defender j guards k) = softmax_k( -|D_j - mu_k|^2 / 2 sigma^2 )
#' Fitted on the SkillCorner matchup intervals (supervised, leave-one-game-out).
#'
#' From P (5 defenders x 5 attackers, rows sum to 1):
#'   guard mass G_k = sum_j P[j, k]   (how much of the defense is on attacker k)
#'   entropy    H_j = -sum_k P[j, k] log P[j, k]   (0 = locked on his man, ln 2 = split 50/50)

STEP <- 5 # sample every 5th frame (0.2 s)


# ---- sampled frames ----
#' Function that returns every sampled live frontcourt frame of a game:
#' positions of the 5 attackers / 5 defenders, ball, hoop and the matchup target
#' (attacker slot 1-5 each defender is guarding, NA if no matchup)
frames_for_game <- function(game_id_) {
  ev <- read_events(game_id_)
  trk <- load_tracking(game_id_)

  chances <- tibble(chance_id = ev$chances$id,
                    possession_id = ev$chances$possessionId,
                    f0 = ev$chances$frontcourtFrame,
                    f_end = ev$chances$endFrame,
                    off = ev$chances$offPlayerIds,
                    dfn = ev$chances$defPlayerIds) %>%
    filter(!is.na(f0),
           chance_id %in% ev$matchups$chanceId,
           lengths(off) == 5,
           lengths(dfn) == 5) %>%
    left_join(hoop_table(ev), by = "possession_id")

  frames <- chances %>%
    mutate(frame = map2(f0, f_end, ~ if (.y >= .x) seq(.x, .y, by = STEP) else integer(0))) %>%
    unnest(frame)

  # positions of the 5 attackers and 5 defenders at each frame
  for (i in 1:5) {
    o_xy <- lookup_xy(trk, map_dbl(frames$off, i), frames$frame)
    d_xy <- lookup_xy(trk, map_dbl(frames$dfn, i), frames$frame)
    frames[[paste0("ox", i)]] <- o_xy[, "x"]
    frames[[paste0("oy", i)]] <- o_xy[, "y"]
    frames[[paste0("dx", i)]] <- d_xy[, "x"]
    frames[[paste0("dy", i)]] <- d_xy[, "y"]
  }
  ball <- lookup_ball(trk, frames$frame)
  frames <- frames %>%
    mutate(bx = ball[, 1], by = ball[, 2], bz = ball[, 3]) %>%
    filter(if_all(c(starts_with("ox"), starts_with("oy"), starts_with("dx"), starts_with("dy"), bx, by, bz),
                  ~ !is.na(.x))) %>%
    mutate(row_id = row_number())

  # matchup target: last matchup (event order) of the chance covering the frame
  matchups <- tibble(m_order = seq_along(ev$matchups$id),
                     chance_id = ev$matchups$chanceId,
                     m_start = ev$matchups$startFrame,
                     m_end = ev$matchups$endFrame,
                     def_id = ev$matchups$defPlayerId,
                     off_id = ev$matchups$offPlayerId)
  targets <- frames %>%
    select(row_id, chance_id, frame, off, dfn) %>%
    inner_join(matchups, by = "chance_id", relationship = "many-to-many") %>%
    filter(m_start <= frame, frame <= m_end) %>%
    mutate(def_slot = map2_int(def_id, dfn, ~ match(.x, .y)),
           off_slot = map2_int(off_id, off, ~ match(.x, .y))) %>%
    filter(!is.na(def_slot), !is.na(off_slot)) %>%
    group_by(row_id, def_slot) %>%
    slice_max(m_order, n = 1) %>%
    ungroup()

  tgt <- matrix(NA_integer_, nrow(frames), 5)
  tgt[cbind(targets$row_id, targets$def_slot)] <- targets$off_slot
  for (j in 1:5) frames[[paste0("tgt", j)]] <- tgt[, j]

  frames <- frames %>%
    mutate(game_id = game_id_) %>%
    select(game_id, chance_id, frame, off, dfn, starts_with("ox"), starts_with("oy"),
           starts_with("dx"), starts_with("dy"), bx, by, hx, hy, starts_with("tgt"))
  return(frames)
}


#' Function that turns a frames dataframe into the matrices the model needs (n x 5 each)
frame_matrices <- function(frames_) {
  cols <- function(prefix) as.matrix(frames_[paste0(prefix, 1:5)])
  return(list(ox = cols("ox"), oy = cols("oy"), dx = cols("dx"), dy = cols("dy"),
              bx = frames_$bx, by = frames_$by, hx = frames_$hx, hy = frames_$hy,
              tgt = cols("tgt")))
}


# ---- model ----
#' theta = (log raw weights for offense, ball, hoop; log sigma)
theta_to_params <- function(theta) {
  w <- exp(theta[1:3])
  return(list(w = w / sum(w), sigma = exp(theta[4])))
}


#' Function that returns P as an n x 5 x 5 array: P[i, j, k] = P(defender j guards attacker k) at frame i
soft_assignment <- function(theta, m_) {
  par <- theta_to_params(theta)
  w <- par$w
  s2 <- par$sigma^2
  # guarding points of the 5 attackers (n x 5); ball and hoop vectors recycle down the columns
  mu_x <- w[1] * m_$ox + w[2] * m_$bx + w[3] * m_$hx
  mu_y <- w[1] * m_$oy + w[2] * m_$by + w[3] * m_$hy

  n <- nrow(m_$ox)
  P <- array(NA_real_, c(n, 5, 5))
  for (j in 1:5) {
    u <- -((m_$dx[, j] - mu_x)^2 + (m_$dy[, j] - mu_y)^2) / (2 * s2)
    u <- u - u[cbind(1:n, max.col(u, ties.method = "first"))] # stable softmax
    e <- exp(u)
    P[, j, ] <- e / rowSums(e)
  }
  return(P)
}


#' Mean negative log-likelihood of the matchup targets
nll_assignment <- function(theta, m_) {
  P <- soft_assignment(theta, m_)
  ll <- c()
  for (j in 1:5) {
    has_tgt <- !is.na(m_$tgt[, j])
    p <- P[cbind(which(has_tgt), j, m_$tgt[has_tgt, j])]
    ll <- c(ll, log(pmin(pmax(p, 1e-12), 1)))
  }
  return(-mean(ll))
}


fit_assignment <- function(m_) {
  theta0 <- log(c(0.6, 0.1, 0.3, 3.0))
  fit <- optim(theta0, nll_assignment, m_ = m_, method = "Nelder-Mead", control = list(maxit = 2000))
  return(fit$par)
}


# ---- outputs ----
guard_mass <- function(P) {
  G <- matrix(0, dim(P)[1], 5)
  for (j in 1:5) G <- G + P[, j, ]
  return(G)
}


defender_entropy <- function(P) {
  H <- matrix(NA_real_, dim(P)[1], 5)
  for (j in 1:5) H[, j] <- -rowSums(P[, j, ] * log(pmin(pmax(P[, j, ], 1e-12), 1)))
  return(H)
}
