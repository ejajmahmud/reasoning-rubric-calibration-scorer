import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from reasoning_rubric_calibration_scorer import (
    RubricCalibrationError,
    compute_quadratic_weighted_kappa,
    score_rubric_calibration,
)
from reasoning_rubric_calibration_scorer.cli import main


class TestReasoningRubricCalibrationScorer(unittest.TestCase):
    def test_perfect_calibration_scores_one(self):
        samples = [
            {"sample_id": "1", "gold_score": 1, "pred_score": 1},
            {"sample_id": "2", "gold_score": 3, "pred_score": 3},
            {"sample_id": "3", "gold_score": 5, "pred_score": 5},
        ]
        rep = score_rubric_calibration(samples)
        self.assertEqual(rep.quadratic_weighted_kappa, 1.0)
        self.assertEqual(rep.exact_accuracy, 1.0)
        self.assertEqual(rep.alerts, ())

    def test_severe_disagreement_and_mean_drift_alert(self):
        samples = [
            {"sample_id": "1", "gold_score": 1, "pred_score": 4},
            {"sample_id": "2", "gold_score": 2, "pred_score": 5},
            {"sample_id": "3", "gold_score": 3, "pred_score": 5},
            {"sample_id": "4", "gold_score": 2, "pred_score": 4},
        ]
        rep = score_rubric_calibration(samples, baseline_qwk=0.85)
        codes = {a.code for a in rep.alerts}
        self.assertIn("LOW_QWK", codes)
        self.assertIn("MEAN_SCORE_DRIFT", codes)
        self.assertIn("SEVERE_DISAGREEMENT", codes)
        self.assertIn("BASELINE_QWK_REGRESSION", codes)

    def test_class_collapse_detection(self):
        samples = [
            {"sample_id": "1", "gold_score": 1, "pred_score": 3},
            {"sample_id": "2", "gold_score": 3, "pred_score": 3},
            {"sample_id": "3", "gold_score": 5, "pred_score": 3},
        ]
        rep = score_rubric_calibration(samples)
        self.assertIn("CLASS_COLLAPSE", {a.code for a in rep.alerts})

    def test_qwk_matrix_dimensions_and_penalties(self):
        qwk_close, mat_close = compute_quadratic_weighted_kappa([1, 5], [2, 4], 1, 5)
        qwk_far, _ = compute_quadratic_weighted_kappa([1, 5], [5, 1], 1, 5)
        self.assertEqual(len(mat_close), 5)
        self.assertGreater(qwk_close, qwk_far)

    def test_out_of_range_scores_raise(self):
        with self.assertRaises(RubricCalibrationError):
            score_rubric_calibration([{"sample_id": "x", "gold_score": 6, "pred_score": 3}], 1, 5)
        with self.assertRaises(RubricCalibrationError):
            score_rubric_calibration([])

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["total_samples"], 6)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cal.json"
            p.write_text(json.dumps([
                {"sample_id": "a", "gold_score": 1, "pred_score": 1},
                {"sample_id": "b", "gold_score": 5, "pred_score": 5},
            ]), encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["quadratic_weighted_kappa"], 1.0)


if __name__ == "__main__":
    unittest.main()
