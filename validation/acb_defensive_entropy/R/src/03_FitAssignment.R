###############################################################################
############################ 03_ FIT ASSIGNMENT ###############################
###############################################################################
#' Script to fit the soft assignment leave-one-game-out: weights and sigma are fitted on
#' the other 9 games, so every frame is scored with parameters that never saw its game.
#' Saves outputs/assignment_fit.csv (one row per held-out game) and
#' outputs/assignment_frames.rds (P, guard mass G and defender entropy H per frame)

frames_all <- readRDS(paste0(OUT_DIR, "assignment_inputs.rds"))

fit_results <- data.frame()
frames_scored <- data.frame()
for (g in GAMES) {
  # ---- fit on the other 9 games ----
  print(paste0("Fitting without game ", g))
  theta <- fit_assignment(frame_matrices(frames_all %>% filter(game_id != g)))
  par <- theta_to_params(theta)

  # ---- score the held-out game ----
  test <- frames_all %>% filter(game_id == g)
  m_test <- frame_matrices(test)
  P <- soft_assignment(theta, m_test)

  hits <- c()
  hits_nearest <- c()
  for (j in 1:5) {
    has_tgt <- !is.na(m_test$tgt[, j])
    pred <- max.col(P[, j, ], ties.method = "first")
    d2 <- (m_test$dx[, j] - m_test$ox)^2 + (m_test$dy[, j] - m_test$oy)^2
    nearest <- max.col(-d2, ties.method = "first")
    hits <- c(hits, (pred == m_test$tgt[, j])[has_tgt])
    hits_nearest <- c(hits_nearest, (nearest == m_test$tgt[, j])[has_tgt])
  }

  fit_results <- rbind(fit_results,
                       data.frame(game = g, n = length(hits), top1 = mean(hits),
                                  nearest_top1 = mean(hits_nearest),
                                  nll = nll_assignment(theta, m_test),
                                  g_off = par$w[1], g_ball = par$w[2], g_hoop = par$w[3],
                                  sigma = par$sigma))

  # P flattened defender by defender: P_j_k
  P_wide <- do.call(cbind, map(1:5, ~ P[, .x, ]))
  colnames(P_wide) <- paste0("P_", rep(1:5, each = 5), "_", rep(1:5, 5))
  G <- guard_mass(P)
  colnames(G) <- paste0("G_", 1:5)
  H <- defender_entropy(P)
  colnames(H) <- paste0("H_", 1:5)
  frames_scored <- bind_rows(frames_scored,
                             bind_cols(test %>% select(game_id, chance_id, frame, off, dfn),
                                       as_tibble(P_wide), as_tibble(G), as_tibble(H)))
}

print(fit_results %>% mutate(across(where(is.numeric), ~ round(.x, 3))))
print(paste0("mean top1 ", round(mean(fit_results$top1), 3),
             " vs nearest attacker ", round(mean(fit_results$nearest_top1), 3)))

write.csv(fit_results, paste0(OUT_DIR, "assignment_fit.csv"), row.names = FALSE)
saveRDS(frames_scored, paste0(OUT_DIR, "assignment_frames.rds"))
