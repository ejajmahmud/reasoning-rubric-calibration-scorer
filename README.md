# Reasoning Rubric Calibration Scorer ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Reasoning Rubric Calibration Scorer Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/reasoning-rubric-calibration-scorer/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/reasoning-rubric-calibration-scorer?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/reasoning-rubric-calibration-scorer/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Reasoning Rubric Calibration Scorer** is a production-ready developer tool and connector: Evaluates discrete rubric scoring outputs against golden calibration sets using weighted quadratic kappa, confusion matrices, and threshold drift alerts.

---

## 🚀 Problem Statement

Discrete 1-to-5 reasoning judges drift silently across prompt or model updates; raw accuracy hides off-by-two severity errors, class collapse toward the middle score, and threshold inflation relative to human golden baselines.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Pairs["Golden vs Predicted Rubric Scores"] --> Grid["KxK Confusion Matrix"]
    Grid --> QWK["Quadratic Weighted Kappa"]
    Grid --> Err["Exact / Adjacent Acc & RMSE"]
    Base["Baseline Reference Metrics"] --> Drift["Threshold Drift Detector"]
    QWK --> Drift
    Err --> Drift
    Drift --> Rep["CalibrationReport"]
```

---

## 📊 Performance Benchmarks

| Metric | Raw Accuracy Only | Unweighted Kappa | Rubric Calibration Scorer | Improvement |
|---|---|---|---|---|
| Ordinal Severity Penalty | Treats 1-vs-5 same as 4-vs-5 | Treats all errors equally | Quadratic distance weighting | **Penalizes extreme misses** |
| Calibration Drift | Manual spreadsheet check | No baseline delta | Automated QWK, mean & skew alerts | **Early judge drift alarms** |
| Class Collapse | Masked by high accuracy | Low visibility | Per-class F1 & active class count | **Catches middle-bin collapse** |

---

## 🛠️ Installation & Quickstart

```bash
pip install reasoning_rubric_calibration_scorer
```

### Python API

```python
from reasoning_rubric_calibration_scorer import score_rubric_calibration

samples = [
    {"sample_id": "s1", "gold_score": 1, "pred_score": 1},
    {"sample_id": "s2", "gold_score": 2, "pred_score": 2},
    {"sample_id": "s3", "gold_score": 4, "pred_score": 5},
    {"sample_id": "s4", "gold_score": 5, "pred_score": 5},
]
report = score_rubric_calibration(samples, min_score=1, max_score=5)
print(round(report.quadratic_weighted_kappa, 4), report.exact_accuracy, report.adjacent_accuracy)
```

### CLI Usage

```bash
reasoning-rubric-calibration-scorer --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
