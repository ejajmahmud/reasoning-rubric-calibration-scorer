"""Quadratic weighted kappa, confusion matrix, and drift scorer for discrete reasoning rubrics."""
from .core import (
    CalibrationReport,
    CalibrationSample,
    DriftAlert,
    RubricCalibrationError,
    compute_quadratic_weighted_kappa,
    score_rubric_calibration,
)

__version__ = "0.1.0"
__all__ = [
    "CalibrationReport",
    "CalibrationSample",
    "DriftAlert",
    "RubricCalibrationError",
    "compute_quadratic_weighted_kappa",
    "score_rubric_calibration",
]
