###############################################################################
################################ DATA UTILS ###################################
###############################################################################
#' Functions to read the SkillCorner tracking + event data.
#' The raw *_tracking_data.jsonl.gz is parsed once per game into cache/{game}_tracking.rds
#' (ball: frame, ball_x, ball_y, ball_z / players: frame, player_id, x, y).
#' Player and ball tracks are 10 Hz knots interpolated to 25 fps, so velocities
#' need spans of >= 5-6 frames (VEL).

# * Load libraries ----
library(dplyr)
library(tidyr)
library(purrr)
library(jsonlite)

# ---- paths and constants ----
DATA_DIR <- "data/matches/"
R_DIR <- "validation/acb_defensive_entropy/R/"
CACHE_DIR <- paste0(R_DIR, "cache/")
OUT_DIR <- paste0(R_DIR, "outputs/")
dir.create(CACHE_DIR, showWarnings = FALSE)
dir.create(OUT_DIR, showWarnings = FALSE)

GAMES <- sort(list.dirs(DATA_DIR, full.names = FALSE, recursive = FALSE))
HOOP_X <- 40.75
VEL <- 6 # backward span in frames for velocities


# ---- tracking ----
#' Function that parses one game's tracking file into a ball and a players dataframe
parse_tracking <- function(game_id_) {
  path <- paste0(DATA_DIR, game_id_, "/", game_id_, "_tracking_data.jsonl.gz")
  lfs_tag <- charToRaw("version https://git-lfs")
  if (identical(readBin(path, "raw", n = length(lfs_tag)), lfs_tag)) {
    stop(paste0(path, " is a Git LFS pointer, not the tracking data."))
  }

  lines_ <- readLines(gzfile(path))
  frames_ <- fromJSON(paste0("[", paste(lines_, collapse = ","), "]"), simplifyVector = FALSE)

  # ball: one row per frame that has an xyz
  ball_rows <- map(frames_, function(d) {
    xyz <- d$ball$xyz
    if (is.null(xyz)) return(NULL)
    c(d$frameIdx, unlist(xyz))
  })
  ball <- do.call(rbind, compact(ball_rows)) %>%
    as.data.frame() %>%
    setNames(c("frame", "ball_x", "ball_y", "ball_z")) %>%
    distinct(frame, .keep_all = TRUE) %>%
    arrange(frame)

  # players: home then away, only the ones with an xyz and an id
  player_rows <- map(frames_, function(d) {
    pl <- c(d$homePlayers, d$awayPlayers)
    pl <- keep(pl, ~ !is.null(.x$xyz) && !is.null(.x$playerId))
    if (length(pl) == 0) return(NULL)
    cbind(d$frameIdx,
          map_dbl(pl, ~ .x$playerId),
          map_dbl(pl, ~ .x$xyz[[1]]),
          map_dbl(pl, ~ .x$xyz[[2]]))
  })
  players <- do.call(rbind, compact(player_rows)) %>%
    as.data.frame() %>%
    setNames(c("frame", "player_id", "x", "y")) %>%
    distinct(frame, player_id, .keep_all = TRUE) %>%
    arrange(player_id, frame)

  return(list(ball = ball, players = players))
}


#' Function that returns the tracking of a game as lookup matrices (row = frame + 1).
#' Parses the raw file the first time and caches it as .rds
load_tracking <- function(game_id_) {
  cache_file <- paste0(CACHE_DIR, game_id_, "_tracking.rds")
  if (!file.exists(cache_file)) {
    print(paste0("Parsing tracking for game ", game_id_))
    saveRDS(parse_tracking(game_id_), cache_file)
  }
  trk <- readRDS(cache_file)

  # players: one column per player id, NA where missing
  ids <- sort(unique(trk$players$player_id))
  n_frames <- max(trk$players$frame) + 1
  idx <- cbind(trk$players$frame + 1, match(trk$players$player_id, ids))
  pos_x <- matrix(NA_real_, n_frames, length(ids))
  pos_y <- matrix(NA_real_, n_frames, length(ids))
  pos_x[idx] <- trk$players$x
  pos_y[idx] <- trk$players$y

  # ball: n x 3 (x, y, z)
  ball_xyz <- matrix(NA_real_, max(trk$ball$frame) + 1, 3)
  ball_xyz[trk$ball$frame + 1, ] <- as.matrix(trk$ball[, c("ball_x", "ball_y", "ball_z")])

  return(list(ids = ids, x = pos_x, y = pos_y, ball = ball_xyz))
}


#' Function that looks up (x, y) of players at frames. NA if the player or the frame is missing
lookup_xy <- function(trk_, pids, frames) {
  col <- match(pids, trk_$ids)
  row <- frames + 1
  ok <- !is.na(col) & row >= 1 & row <= nrow(trk_$x)
  x <- rep(NA_real_, length(pids))
  y <- rep(NA_real_, length(pids))
  x[ok] <- trk_$x[cbind(row[ok], col[ok])]
  y[ok] <- trk_$y[cbind(row[ok], col[ok])]
  return(cbind(x = x, y = y))
}


#' Function that looks up the ball at frames: n x 3, NA rows past the end of the track
lookup_ball <- function(trk_, frames) {
  row <- frames + 1
  out <- matrix(NA_real_, length(frames), 3)
  ok <- row >= 1 & row <= nrow(trk_$ball)
  out[ok, ] <- trk_$ball[row[ok], ]
  return(out)
}


# ---- events ----
read_events <- function(game_id_) {
  return(fromJSON(paste0(DATA_DIR, game_id_, "/", game_id_, "_dynamic_events.json")))
}


#' Function that returns the raw-tracking hoop x of the attacking team per possession
#' (leftHoop TRUE -> x = -40.75, y is always 0)
hoop_table <- function(ev_) {
  tibble(possession_id = ev_$possessions$id,
         hx = ifelse(ev_$possessions$leftHoop, -HOOP_X, HOOP_X),
         hy = 0)
}
