"""OBMV models: look value, pass value, matchups (who guards whom) and the defense model."""
import xgboost  # noqa: F401  (must load before torch on macOS: the two OpenMP runtimes crash the other way round)
