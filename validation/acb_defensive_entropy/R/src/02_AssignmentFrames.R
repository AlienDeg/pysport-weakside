###############################################################################
############################ 02_ ASSIGNMENT FRAMES ############################
###############################################################################
#' Script to collect every sampled live frontcourt frame (every 0.2 s) of every game:
#' positions, ball, hoop and the SkillCorner matchup target of each defender.
#' Saves outputs/assignment_inputs.rds

frames_all <- data.frame()
for (g in GAMES) {
  frames_g <- frames_for_game(g)
  print(paste0("Game ", g, ": ", nrow(frames_g), " frames"))
  frames_all <- bind_rows(frames_all, frames_g)
}

saveRDS(frames_all, paste0(OUT_DIR, "assignment_inputs.rds"))
