###############################################################################
############################### 01_ BUILD CACHE ###############################
###############################################################################
#' Script to parse the raw tracking of every game once into cache/{game}_tracking.rds

for (g in GAMES) {
  load_tracking(g)
  print(paste0("Cached tracking for game ", g))
}
