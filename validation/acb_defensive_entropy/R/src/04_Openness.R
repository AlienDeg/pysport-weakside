###############################################################################
############################### 04_ OPENNESS ##################################
###############################################################################
#' Script to compute plain guard mass G and stage-2 openness G_eff at two moments:
#'   1. Passes: every completed non-inbound frontcourt 5v5 pass, at the pass start,
#'      one row per off-ball option (receiver-choice rows, as in stage2.py)
#'   2. Shots: the eventual shooter before non-fouled shots with a shotQuality, at
#'      1.0 s and 0.5 s before release, release, the pass to him and his catch (shooter_check.py A)
#' Uses the held-out weights from outputs/assignment_fit.csv (03_FitAssignment.R).
#' Saves outputs/pass_openness.csv and outputs/shot_openness.csv

fit <- read.csv(paste0(OUT_DIR, "assignment_fit.csv"))


# ---- 1. passes ----
# null flags in the event json read as NA here; treat them as FALSE (isTRUE)
pass_rows <- list()
for (g in GAMES) {
  ev <- read_events(g)
  trk <- load_tracking(g)
  par <- game_params(fit, g)
  hoops <- hoop_table(ev)
  chances <- ev$chances

  for (i in seq_along(ev$passes$id)) {
    p <- ev$passes[i, ]
    ci <- match(p$chanceId, chances$id)
    if (isTRUE(p$inbounds) || isTRUE(p$backcourt) || !isTRUE(p$complete) || is.na(ci) || is.na(chances$frontcourtFrame[ci])) next
    off <- chances$offPlayerIds[[ci]]
    dfn <- chances$defPlayerIds[[ci]]
    f <- p$startFrame
    if (length(off) != 5 || length(dfn) != 5 || f < chances$frontcourtFrame[ci] ||
        !(p$passerId %in% off) || !(p$receiverId %in% off) || p$receiverId == p$passerId) next

    st <- frame_state(trk, off, dfn, f)
    if (is.null(st)) next
    hoop <- unlist(hoops[hoops$possession_id == p$possessionId, c("hx", "hy")])
    a <- assign_frame(par, st$O, st$D, st$ball, hoop)
    G <- colSums(a$P)
    G_eff <- open_mass(a$P, st$D, a$mu)

    passer <- match(p$passerId, off)
    for (k in setdiff(1:5, passer)) {
      pass_rows[[length(pass_rows) + 1]] <- data.frame(
        key = p$id, game_id = g, receiver_id = off[k],
        chosen = as.integer(off[k] == p$receiverId),
        pass_dist = sqrt(sum((st$O[k, ] - st$O[passer, ])^2)),
        rim_dist = sqrt(sum((st$O[k, ] - hoop)^2)),
        cdd = min(sqrt((st$D[, 1] - st$O[k, 1])^2 + (st$D[, 2] - st$O[k, 2])^2)),
        G = G[k], G_eff = G_eff[k])
    }
  }
  print(paste0("Game ", g, ": ", length(pass_rows), " pass options so far"))
}
pass_openness <- bind_rows(pass_rows)
write.csv(pass_openness, paste0(OUT_DIR, "pass_openness.csv"), row.names = FALSE)


# ---- 2. shooter before the shot ----
#' Function that returns the shooter's coverage features at one frame (NULL if the state is missing)
shooter_feats <- function(trk_, par_, off_, dfn_, frame_, k, hoop) {
  st <- frame_state(trk_, off_, dfn_, frame_)
  if (is.null(st)) return(NULL)
  a <- assign_frame(par_, st$O, st$D, st$ball, hoop)
  G_eff <- open_mass(a$P, st$D, a$mu)
  H_def <- entropy_rows(a$P)
  h <- holder(st$O, st$ball, prev = k)
  rest <- setdiff(1:5, c(k, h))
  rim_t <- sqrt(sum((st$O[k, ] - hoop)^2))
  return(data.frame(cdd = min(min(sqrt((st$D[, 1] - st$O[k, 1])^2 + (st$D[, 2] - st$O[k, 2])^2)), 20),
                    G = sum(a$P[, k]), Ge = G_eff[k],
                    Hprim = H_def[which.max(a$P[, k])], Hteam = mean(H_def),
                    hole_rest = hole(G_eff, rest),
                    rim_t = rim_t, three_t = as.integer(rim_t >= 22.15 || abs(st$O[k, 2]) >= 21.65),
                    on_ball = as.integer(h == k)))
}

shot_rows <- list()
for (g in GAMES) {
  ev <- read_events(g)
  trk <- load_tracking(g)
  par <- game_params(fit, g)
  hoops <- hoop_table(ev)
  chances <- ev$chances
  touches <- ev$touches

  # pass that ends at (receiver, frame); the last one wins on duplicates
  passes_in <- tibble(receiver_id = ev$passes$receiverId, end_frame = ev$passes$endFrame,
                      start_frame = ev$passes$startFrame,
                      keep_ = ev$passes$complete %in% TRUE & !(ev$passes$inbounds %in% TRUE)) %>%
    filter(keep_) %>%
    group_by(receiver_id, end_frame) %>%
    slice_tail(n = 1) %>%
    ungroup()

  for (i in seq_along(ev$shots$id)) {
    s <- ev$shots[i, ]
    ci <- match(s$chanceId, chances$id)
    if (is.na(ci) || isTRUE(s$fouled) || is.na(s$shotQuality) || is.na(chances$frontcourtFrame[ci])) next
    off <- chances$offPlayerIds[[ci]]
    dfn <- chances$defPlayerIds[[ci]]
    if (length(off) != 5 || length(dfn) != 5 || !(s$shooterId %in% off) || s$shotType == "heave") next

    k <- match(s$shooterId, off)
    hoop <- unlist(hoops[hoops$possession_id == s$possessionId, c("hx", "hy")])
    fr <- s$startFrame
    ti <- match(s$touchId, touches$id)

    # the pass that started his touch (catch within +/- 3 frames of the touch start)
    pass_start <- NA
    if (!is.na(ti)) {
      for (d in c(0, -1, 1, -2, 2, -3, 3)) {
        hit <- passes_in %>% filter(receiver_id == s$shooterId, end_frame == touches$startFrame[ti] + d)
        if (nrow(hit) > 0) {
          pass_start <- hit$start_frame
          break
        }
      }
    }
    when <- c("rel-1.0" = fr - 25, "rel-0.5" = fr - 12, "release" = fr)
    if (!is.na(pass_start)) when <- c(when, "pass" = pass_start, "catch" = touches$startFrame[ti] + 2)

    base <- data.frame(game_id = g, shot_id = s$id, sq = s$shotQuality, made = as.integer(s$outcome),
                       val = ifelse(s$three, 3, 2), dist = min(s$distance, 40), three = as.integer(s$three),
                       stype = s$shotType, cs = as.integer(isTRUE(s$catchAndShoot)),
                       hold = ifelse(is.na(ti), NA, (fr - touches$startFrame[ti]) / 25))
    for (tag in names(when)) {
      f <- when[[tag]]
      if (f < chances$frontcourtFrame[ci] || f > fr) next
      x <- shooter_feats(trk, par, off, dfn, f, k, hoop)
      if (!is.null(x)) shot_rows[[length(shot_rows) + 1]] <- cbind(base, tag = tag, lead = (fr - f) / 25, x)
    }
  }
  print(paste0("Game ", g, ": ", length(shot_rows), " shooter frames so far"))
}
shot_openness <- bind_rows(shot_rows)
write.csv(shot_openness, paste0(OUT_DIR, "shot_openness.csv"), row.names = FALSE)
