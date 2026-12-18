###############################################################################
################################### MAIN ######################################
###############################################################################
#' R version of the soft defensive assignment (acb_defensive_entropy/assignment.py)
#' and the stage-2 openness G_eff (acb_coverage_shot_quality/common.py, stage2.py, shooter_check.py).
#' Run from the repo root:
#'   Rscript validation/acb_defensive_entropy/R/MAIN.R
#' Outputs go to validation/acb_defensive_entropy/R/outputs/ (the Python outputs are never touched).

# * Load functions ----
source("validation/acb_defensive_entropy/R/utils/data_utils.R")
source("validation/acb_defensive_entropy/R/utils/assignment_utils.R")
source("validation/acb_defensive_entropy/R/utils/openness_utils.R")

# * Run scripts ----
source(paste0(R_DIR, "src/01_BuildCache.R"))        # tracking -> cache/ (~2 min the first time)
source(paste0(R_DIR, "src/02_AssignmentFrames.R"))  # sampled frames + matchup targets
source(paste0(R_DIR, "src/03_FitAssignment.R"))     # LOGO fit -> assignment_fit.csv, assignment_frames.rds
source(paste0(R_DIR, "src/04_Openness.R"))          # G and G_eff at passes and before shots
source(paste0(R_DIR, "src/99_CompareWithPython.R")) # check against the Python outputs
