"""CLI entrypoint for reasoning-rubric-calibration-scorer."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import RubricCalibrationError, score_rubric_calibration


def _demo_samples() -> List[Dict[str, Any]]:
    return [
        {"sample_id": "r1", "gold_score": 1, "pred_score": 2},
        {"sample_id": "r2", "gold_score": 2, "pred_score": 3},
        {"sample_id": "r3", "gold_score": 3, "pred_score": 3},
        {"sample_id": "r4", "gold_score": 4, "pred_score": 5},
        {"sample_id": "r5", "gold_score": 5, "pred_score": 5},
        {"sample_id": "r6", "gold_score": 1, "pred_score": 4},
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score discrete reasoning rubric calibration with QWK and drift alerts.")
    parser.add_argument("--demo", action="store_true", help="Run built-in calibration demo.")
    parser.add_argument("--input", type=str, help="Path to JSON file with samples.")
    parser.add_argument("--json", action="store_true", help="Output JSON.")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.error("Provide --demo or --input <path>.")

    try:
        if args.demo:
            samples = _demo_samples()
            rep = score_rubric_calibration(samples, baseline_qwk=0.85).to_dict()
        else:
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
            samples = raw["samples"] if isinstance(raw, dict) else raw
            rep = score_rubric_calibration(samples).to_dict()
    except (OSError, KeyError, TypeError, json.JSONDecodeError, RubricCalibrationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(
            f"samples={rep['total_samples']} qwk={rep['quadratic_weighted_kappa']} "
            f"exact={rep['exact_accuracy']} alerts={len(rep['alerts'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
