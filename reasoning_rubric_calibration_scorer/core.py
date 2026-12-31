"""Discrete rubric calibration scoring, QWK computation, and drift detection."""
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


class RubricCalibrationError(ValueError):
    """Raised when calibration samples or score range configuration are invalid."""


@dataclass(frozen=True)
class CalibrationSample:
    """Single golden-vs-predicted discrete rubric score observation."""

    sample_id: str
    gold_score: int
    pred_score: int

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], idx: int, min_score: int, max_score: int) -> "CalibrationSample":
        if not isinstance(raw, dict):
            raise RubricCalibrationError(f"Sample {idx} must be a dict.")
        sid = str(raw.get("sample_id") or f"sample_{idx + 1}").strip()
        if "gold_score" not in raw or "pred_score" not in raw:
            raise RubricCalibrationError(f"Sample '{sid}' requires 'gold_score' and 'pred_score'.")
        gold = int(raw["gold_score"])
        pred = int(raw["pred_score"])
        if not (min_score <= gold <= max_score) or not (min_score <= pred <= max_score):
            raise RubricCalibrationError(
                f"Sample '{sid}' scores ({gold}, {pred}) outside [{min_score}, {max_score}]."
            )
        return cls(sample_id=sid, gold_score=gold, pred_score=pred)


@dataclass(frozen=True)
class DriftAlert:
    """Threshold drift or calibration degradation alert."""

    code: str
    severity: str
    observed: float
    threshold: float
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "observed": round(self.observed, 4),
            "threshold": round(self.threshold, 4),
            "message": self.message,
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Comprehensive calibration metrics, confusion matrix, and drift alerts."""

    total_samples: int
    min_score: int
    max_score: int
    exact_accuracy: float
    adjacent_accuracy: float
    mae: float
    rmse: float
    quadratic_weighted_kappa: float
    mean_gold: float
    mean_pred: float
    mean_bias: float
    severe_error_rate: float
    confusion_matrix: List[List[int]]
    per_class_f1: Dict[int, float]
    alerts: Tuple[DriftAlert, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_samples": self.total_samples,
            "min_score": self.min_score,
            "max_score": self.max_score,
            "exact_accuracy": round(self.exact_accuracy, 4),
            "adjacent_accuracy": round(self.adjacent_accuracy, 4),
            "mae": round(self.mae, 4),
            "rmse": round(self.rmse, 4),
            "quadratic_weighted_kappa": round(self.quadratic_weighted_kappa, 4),
            "mean_gold": round(self.mean_gold, 4),
            "mean_pred": round(self.mean_pred, 4),
            "mean_bias": round(self.mean_bias, 4),
            "severe_error_rate": round(self.severe_error_rate, 4),
            "confusion_matrix": self.confusion_matrix,
            "per_class_f1": {str(k): round(v, 4) for k, v in self.per_class_f1.items()},
            "alerts": [a.to_dict() for a in self.alerts],
        }


def compute_quadratic_weighted_kappa(
    gold_scores: Sequence[int],
    pred_scores: Sequence[int],
    min_score: int = 1,
    max_score: int = 5,
) -> Tuple[float, List[List[int]]]:
    """Compute Quadratic Weighted Kappa and KxK confusion matrix."""
    if len(gold_scores) != len(pred_scores) or not gold_scores:
        raise RubricCalibrationError("gold_scores and pred_scores must be equal-length and non-empty.")
    if max_score <= min_score:
        raise RubricCalibrationError("max_score must be greater than min_score.")

    k = max_score - min_score + 1
    n = len(gold_scores)
    matrix = [[0 for _ in range(k)] for _ in range(k)]
    hist_g = [0] * k
    hist_p = [0] * k

    for g, p in zip(gold_scores, pred_scores):
        if not (min_score <= g <= max_score) or not (min_score <= p <= max_score):
            raise RubricCalibrationError(f"Scores ({g}, {p}) outside [{min_score}, {max_score}].")
        gi = g - min_score
        pi = p - min_score
        matrix[gi][pi] += 1
        hist_g[gi] += 1
        hist_p[pi] += 1

    denom_span = float((k - 1) ** 2)
    num = 0.0
    den = 0.0
    for i in range(k):
        for j in range(k):
            weight = ((i - j) ** 2) / denom_span
            expected = (hist_g[i] * hist_p[j]) / n
            num += weight * matrix[i][j]
            den += weight * expected

    if math.isclose(den, 0.0):
        qwk = 1.0 if math.isclose(num, 0.0) else 0.0
    else:
        qwk = 1.0 - (num / den)
    return qwk, matrix


def score_rubric_calibration(
    samples: Sequence[Dict[str, Any]],
    min_score: int = 1,
    max_score: int = 5,
    min_qwk: float = 0.70,
    max_abs_mean_bias: float = 0.35,
    max_severe_error_rate: float = 0.10,
    baseline_qwk: Optional[float] = None,
    max_qwk_drop: float = 0.10,
) -> CalibrationReport:
    """Evaluate rubric judge predictions against golden scores and check drift thresholds."""
    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)) or not samples:
        raise RubricCalibrationError("samples must be a non-empty sequence of sample dicts.")
    if max_score <= min_score:
        raise RubricCalibrationError("max_score must exceed min_score.")

    parsed = [CalibrationSample.from_dict(s, idx, min_score, max_score) for idx, s in enumerate(samples)]
    golds = [s.gold_score for s in parsed]
    preds = [s.pred_score for s in parsed]
    n = len(parsed)

    qwk, matrix = compute_quadratic_weighted_kappa(golds, preds, min_score=min_score, max_score=max_score)
    exact = sum(1 for g, p in zip(golds, preds) if g == p) / n
    adjacent = sum(1 for g, p in zip(golds, preds) if abs(g - p) <= 1) / n
    abs_errs = [abs(p - g) for g, p in zip(golds, preds)]
    mae = sum(abs_errs) / n
    rmse = math.sqrt(sum(e * e for e in abs_errs) / n)
    mean_g = sum(golds) / n
    mean_p = sum(preds) / n
    mean_bias = mean_p - mean_g
    severe_rate = sum(1 for e in abs_errs if e >= 2) / n

    k = max_score - min_score + 1
    per_class_f1: Dict[int, float] = {}
    for idx in range(k):
        tp = matrix[idx][idx]
        row_sum = sum(matrix[idx])
        col_sum = sum(matrix[r][idx] for r in range(k))
        denom = row_sum + col_sum
        per_class_f1[min_score + idx] = (2.0 * tp / denom) if denom > 0 else 0.0

    alerts: List[DriftAlert] = []
    if qwk < min_qwk:
        alerts.append(
            DriftAlert(
                code="LOW_QWK",
                severity="high",
                observed=qwk,
                threshold=min_qwk,
                message=f"Quadratic weighted kappa {qwk:.3f} fell below minimum {min_qwk:.2f}.",
            )
        )
    if abs(mean_bias) > max_abs_mean_bias:
        alerts.append(
            DriftAlert(
                code="MEAN_SCORE_DRIFT",
                severity="medium",
                observed=mean_bias,
                threshold=max_abs_mean_bias,
                message=f"Predicted rubric mean shifted by {mean_bias:+.3f} vs golden mean.",
            )
        )
    if severe_rate > max_severe_error_rate:
        alerts.append(
            DriftAlert(
                code="SEVERE_DISAGREEMENT",
                severity="high",
                observed=severe_rate,
                threshold=max_severe_error_rate,
                message=f"Severe disagreements (|pred-gold| >= 2) at {severe_rate:.1%} > {max_severe_error_rate:.1%}.",
            )
        )
    if baseline_qwk is not None and (baseline_qwk - qwk) > max_qwk_drop:
        alerts.append(
            DriftAlert(
                code="BASELINE_QWK_REGRESSION",
                severity="high",
                observed=baseline_qwk - qwk,
                threshold=max_qwk_drop,
                message=f"QWK dropped by {baseline_qwk - qwk:.3f} from baseline {baseline_qwk:.3f}.",
            )
        )
    distinct_preds = len(set(preds))
    if len(set(golds)) >= 3 and distinct_preds <= 1:
        alerts.append(
            DriftAlert(
                code="CLASS_COLLAPSE",
                severity="critical",
                observed=float(distinct_preds),
                threshold=2.0,
                message="Predictions collapsed onto a single score bucket.",
            )
        )

    return CalibrationReport(
        total_samples=n,
        min_score=min_score,
        max_score=max_score,
        exact_accuracy=exact,
        adjacent_accuracy=adjacent,
        mae=mae,
        rmse=rmse,
        quadratic_weighted_kappa=qwk,
        mean_gold=mean_g,
        mean_pred=mean_p,
        mean_bias=mean_bias,
        severe_error_rate=severe_rate,
        confusion_matrix=matrix,
        per_class_f1=per_class_f1,
        alerts=tuple(alerts),
    )
