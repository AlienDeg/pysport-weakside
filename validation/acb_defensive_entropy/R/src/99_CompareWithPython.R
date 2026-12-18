###############################################################################
######################## 99_ COMPARE WITH PYTHON ##############################
###############################################################################
#' Script to check the R rewrite against the Python outputs:
#'   acb_defensive_entropy/outputs/assignment_fit.csv            (assignment.py)
#'   acb_coverage_shot_quality/outputs/pass_rows_stage2.parquet  (stage2.py, G and Ge_sym_6)
#'   acb_coverage_shot_quality/outputs/shooter_check.parquet     (shooter_check.py, part A features)
#' Differences come only from the optimizer: scipy and R's optim stop Nelder-Mead at slightly
#' different points. With the Python weights plugged in, P matches to ~1e-15.

library(nanoparquet)

max_diff <- function(a, b) signif(max(abs(a - b), na.rm = TRUE), 3)

# ---- fit ----
fit_r <- read.csv(paste0(OUT_DIR, "assignment_fit.csv"))
fit_py <- read.csv("validation/acb_defensive_entropy/outputs/assignment_fit.csv")
print("Fit: max |R - Python| by column")
print(sapply(c("n", "top1", "nearest_top1", "nll", "g_off", "g_ball", "g_hoop", "sigma"),
             function(v) max_diff(fit_r[[v]], fit_py[[v]])))

# ---- passes ----
pass_r <- read.csv(paste0(OUT_DIR, "pass_openness.csv"))
pass_py <- read_parquet("validation/acb_coverage_shot_quality/outputs/pass_rows_stage2.parquet") %>%
  select(key, pass_dist, G_py = G, G_eff_py = Ge_sym_6)
# same option = same pass and same passer -> receiver distance
pass_both <- pass_r %>%
  mutate(pd_ = round(pass_dist, 6)) %>%
  inner_join(pass_py %>% mutate(pd_ = round(pass_dist, 6)) %>% select(-pass_dist), by = c("key", "pd_"))
print(paste0("Passes: ", nrow(pass_r), " options in R, ", nrow(pass_py), " in Python, ",
             nrow(pass_both), " matched"))
print(paste0("  G     max diff ", max_diff(pass_both$G, pass_both$G_py),
             " | corr ", round(cor(pass_both$G, pass_both$G_py), 8)))
print(paste0("  G_eff max diff ", max_diff(pass_both$G_eff, pass_both$G_eff_py),
             " | corr ", round(cor(pass_both$G_eff, pass_both$G_eff_py), 8)))

# ---- shooter frames ----
feats <- c("cdd", "G", "Ge", "Hprim", "Hteam", "hole_rest", "rim_t", "three_t", "on_ball")
shot_r <- read.csv(paste0(OUT_DIR, "shot_openness.csv"))
shot_py <- read_parquet("validation/acb_coverage_shot_quality/outputs/shooter_check.parquet")
shot_both <- inner_join(shot_r, shot_py, by = c("shot_id", "tag"), suffix = c("", "_py"))
print(paste0("Shooter frames: ", nrow(shot_r), " in R, ", nrow(shot_py), " in Python, ",
             nrow(shot_both), " matched"))
for (v in feats) {
  print(paste0("  ", v, " max diff ", max_diff(shot_both[[v]], shot_both[[paste0(v, "_py")]])))
}
