"""Reproducible ML evaluation script for ChargePilot (Classifier & kWh Predictor)."""

import json
import sys

from acn_ml import evaluate_user_input_models, load_kwh_metrics, train_and_evaluate_kwh_models
from classifier import compare_classifier_models, evaluate_classifier


def run_full_evaluation(retrain_kwh: bool = False) -> dict:
    """Run reproducible stratified CV on the ticket classifier and inspect/evaluate kWh models."""
    clf_eval = evaluate_classifier()
    clf_comp = compare_classifier_models()
    if retrain_kwh:
        kwh_metrics = train_and_evaluate_kwh_models()
    else:
        kwh_metrics = load_kwh_metrics()
        if kwh_metrics is not None and "user_inputs_evaluation" not in kwh_metrics:
            ui_eval = evaluate_user_input_models()
            if ui_eval is not None:
                kwh_metrics["user_inputs_evaluation"] = {
                    k: v for k, v in ui_eval.items() if k != "best_pipeline"
                }

    return {
        "ticket_classifier": {
            "num_samples": clf_eval["num_samples"],
            "class_counts": clf_eval["class_counts"],
            "cv_accuracy": clf_eval["accuracy"],
            "train_accuracy": clf_eval["train_accuracy"],
            "overfitting_gap": clf_eval["overfitting_gap"],
            "macro_f1": clf_eval["macro_f1"],
            "weighted_f1": clf_eval["weighted_f1"],
            "oof_mean_confidence": clf_eval["oof_mean_confidence"],
            "top1_brier_score": clf_eval["top1_brier_score"],
            "expected_calibration_error": clf_eval["expected_calibration_error"],
            "duplicate_check": clf_eval["duplicate_check"],
            "model_comparison": clf_comp,
        },
        "kwh_predictor": kwh_metrics,
    }


if __name__ == "__main__":
    retrain = "--retrain-kwh" in sys.argv
    report = run_full_evaluation(retrain_kwh=retrain)
    print(json.dumps(report, indent=2))
