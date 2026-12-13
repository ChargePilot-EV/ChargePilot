"""NLP ticket classification pipeline, stratified evaluation, and input-quality validation."""

import csv
import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import Config

UNCERTAINTY_CONFIDENCE_THRESHOLD = 0.35
UNCERTAINTY_MARGIN_THRESHOLD = 0.08

LOW_INFO_PHRASES = {
    "hi",
    "hello",
    "hey",
    "help",
    "help me",
    "please help",
    "test",
    "testing",
    "asdf",
    "ok",
    "okay",
    "na",
    "n/a",
    "none",
    "issue",
    "problem",
    "not working",
}

EV_DOMAIN_HINT_WORDS = {
    "charge",
    "charger",
    "charging",
    "ev",
    "evse",
    "kwh",
    "ocpp",
    "rfid",
    "ccs2",
    "type",
    "connector",
    "cable",
    "gun",
    "plug",
    "payment",
    "paid",
    "upi",
    "card",
    "wallet",
    "refund",
    "debited",
    "deducted",
    "billed",
    "invoice",
    "session",
    "offline",
    "fault",
    "faulted",
    "slow",
    "throttled",
    "authentication",
    "authorize",
    "idtag",
    "tariff",
    "battery",
    "station",
    "bay",
}


def validate_issue_description(text: str) -> Dict[str, Any]:
    """
    Validate whether a driver issue description contains enough meaningful information
    for EV ticket triage rather than being a greeting or empty/filler message.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return {
            "is_valid": False,
            "reason": "Issue description is required. Please describe your EV charging issue.",
        }

    normalized = re.sub(r"[^a-z0-9\s]", "", cleaned.lower()).strip()
    words = re.findall(r"[a-zA-Z]{2,}", cleaned)

    if normalized in LOW_INFO_PHRASES:
        return {
            "is_valid": False,
            "reason": (
                "Please provide a clear description of the EV charging issue "
                "(e.g., charger status, payment/refund details, RFID error, or connector problem)."
            ),
        }

    if len(cleaned) < 12 or len(words) < 3:
        return {
            "is_valid": False,
            "reason": (
                "Issue description is too brief to diagnose. Please include at least 3 words "
                "describing what happened at the charging station."
            ),
        }

    has_ev_context = any(w.lower() in EV_DOMAIN_HINT_WORDS for w in words)
    if len(words) <= 3 and not has_ev_context:
        return {
            "is_valid": False,
            "reason": (
                "Additional information needed: please describe the specific EV charging, "
                "station, connector, RFID, or payment issue."
            ),
        }

    return {"is_valid": True, "reason": ""}


def load_training_data(csv_path: Optional[str] = None) -> Tuple[List[str], List[str]]:
    """Load ticket texts and category labels from CSV training dataset."""
    path = csv_path or Config.TRAINING_DATA_PATH
    texts: List[str] = []
    labels: List[str] = []
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = (row.get("text") or "").strip()
            category = (row.get("category") or "").strip()
            if text and category:
                texts.append(text)
                labels.append(category)
    if not texts:
        raise ValueError(f"No training records found in {path}")
    return texts, labels


def check_training_duplicates(
    csv_path: Optional[str] = None, similarity_threshold: float = 0.85
) -> Dict[str, Any]:
    """Detect exact and high-similarity near-duplicate training examples."""
    texts, labels = load_training_data(csv_path)
    norm_texts = [t.lower().strip() for t in texts]
    exact_dups = len(norm_texts) - len(set(norm_texts))

    vec = TfidfVectorizer(ngram_range=(1, 2))
    mat = vec.fit_transform(norm_texts)
    sim_mat = cosine_similarity(mat)

    near_duplicates: List[Dict[str, Any]] = []
    n = len(texts)
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_mat[i, j])
            if score >= similarity_threshold:
                near_duplicates.append(
                    {
                        "idx_a": i + 1,
                        "idx_b": j + 1,
                        "similarity": round(score, 4),
                        "text_a": texts[i],
                        "text_b": texts[j],
                        "cat_a": labels[i],
                        "cat_b": labels[j],
                    }
                )

    return {
        "total_samples": n,
        "exact_duplicates": exact_dups,
        "near_duplicate_count": len(near_duplicates),
        "near_duplicates": near_duplicates[:15],
    }


def build_pipeline() -> Pipeline:
    """Create the scikit-learn TF-IDF + LogisticRegression pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    stop_words=None,
                    sublinear_tf=True,
                    max_features=4000,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=2.5,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def _compute_oof_calibration(
    pipeline: Pipeline,
    texts: List[str],
    labels: List[str],
    skf: StratifiedKFold,
) -> Tuple[List[str], float, float, float]:
    """Compute out-of-fold predictions, mean confidence, top-1 Brier score, and ECE."""
    oof_probs = cross_val_predict(pipeline, texts, labels, cv=skf, method="predict_proba")
    fitted_clone = Pipeline(pipeline.steps)
    fitted_clone.fit(texts, labels)
    pipe_classes = list(fitted_clone.classes_)
    pred_indices = oof_probs.argmax(axis=1)
    preds = [str(pipe_classes[idx]) for idx in pred_indices]
    confs = oof_probs.max(axis=1)
    correct = [1.0 if p == y else 0.0 for p, y in zip(preds, labels)]

    mean_conf = round(float(confs.mean()), 4)
    brier = round(float(sum((float(c) - y) ** 2 for c, y in zip(confs, correct)) / len(correct)), 4)
    ece = 0.0
    for lo, hi in [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]:
        bucket = [(float(c), y) for c, y in zip(confs, correct) if lo <= float(c) < hi]
        if bucket:
            b_acc = sum(y for _, y in bucket) / len(bucket)
            b_conf = sum(c for c, _ in bucket) / len(bucket)
            ece += (len(bucket) / len(correct)) * abs(b_acc - b_conf)
    return preds, mean_conf, brier, round(ece, 4)


def evaluate_classifier(csv_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Run reproducible 5-fold Stratified Cross-Validation and return:
    accuracy, macro_f1, weighted_f1, per-category precision/recall/F1,
    confusion matrix, calibration metrics, overfitting gap, confused pairs, and duplicate checks.
    """
    texts, labels = load_training_data(csv_path)
    classes = sorted(set(labels))
    pipeline = build_pipeline()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    preds, mean_conf, top1_brier, ece = _compute_oof_calibration(pipeline, texts, labels, skf)

    # Measure training-set accuracy explicitly alongside CV accuracy to surface overfitting gap
    train_pipe = build_pipeline()
    train_pipe.fit(texts, labels)
    train_preds = train_pipe.predict(texts)
    train_acc = round(float(accuracy_score(labels, train_preds)), 4)

    acc = round(float(accuracy_score(labels, preds)), 4)
    overfitting_gap = round(train_acc - acc, 4)
    macro_f1 = round(float(f1_score(labels, preds, average="macro")), 4)
    weighted_f1 = round(float(f1_score(labels, preds, average="weighted")), 4)
    report_dict = classification_report(labels, preds, labels=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(labels, preds, labels=classes).tolist()

    pair_counts: Counter = Counter()
    error_examples: List[Dict[str, str]] = []
    for text, y_true, y_pred in zip(texts, labels, preds):
        if y_true != y_pred:
            pair_counts[(y_true, y_pred)] += 1
            error_examples.append(
                {"true": y_true, "predicted": y_pred, "text": text}
            )

    top_confused = [
        {"true_category": k[0], "predicted_category": k[1], "count": v}
        for k, v in pair_counts.most_common(10)
    ]

    dup_info = check_training_duplicates(csv_path)

    return {
        "num_samples": len(texts),
        "classes": classes,
        "class_counts": dict(sorted(Counter(labels).items())),
        "cv_strategy": "5-fold StratifiedKFold (shuffle=True, random_state=42)",
        "accuracy": acc,
        "train_accuracy": train_acc,
        "overfitting_gap": overfitting_gap,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "oof_mean_confidence": mean_conf,
        "top1_brier_score": top1_brier,
        "expected_calibration_error": ece,
        "classification_report": report_dict,
        "confusion_matrix": cm,
        "top_confused_pairs": top_confused,
        "error_examples": error_examples[:20],
        "duplicate_check": dup_info,
    }


def compare_classifier_models(csv_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Compare candidate text classifiers + calibrated variants using 5-fold StratifiedKFold."""
    texts, labels = load_training_data(csv_path)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = [
        (
            "TF-IDF + LogisticRegression",
            build_pipeline(),
        ),
        (
            "TF-IDF + Calibrated(LogisticRegression)",
            Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            ngram_range=(1, 2), sublinear_tf=True, max_features=4000
                        ),
                    ),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            LogisticRegression(
                                max_iter=1000,
                                C=2.5,
                                class_weight="balanced",
                                random_state=42,
                            ),
                            cv=3,
                            method="sigmoid",
                        ),
                    ),
                ]
            ),
        ),
        (
            "TF-IDF + Calibrated(LinearSVC)",
            Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            ngram_range=(1, 2), sublinear_tf=True, max_features=4000
                        ),
                    ),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            LinearSVC(
                                C=1.0, class_weight="balanced", random_state=42
                            ),
                            cv=3,
                            method="sigmoid",
                        ),
                    ),
                ]
            ),
        ),
        (
            "TF-IDF + ComplementNB",
            Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            ngram_range=(1, 2), sublinear_tf=True, max_features=4000
                        ),
                    ),
                    ("clf", ComplementNB(alpha=0.5)),
                ]
            ),
        ),
    ]
    results: List[Dict[str, Any]] = []
    for name, pipe in candidates:
        preds, mean_conf, top1_brier, ece = _compute_oof_calibration(pipe, texts, labels, skf)
        results.append(
            {
                "model": name,
                "accuracy": round(float(accuracy_score(labels, preds)), 4),
                "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
                "weighted_f1": round(float(f1_score(labels, preds, average="weighted")), 4),
                "oof_mean_confidence": mean_conf,
                "top1_brier_score": top1_brier,
                "expected_calibration_error": ece,
            }
        )
    return results


def train_and_save_model(
    csv_path: Optional[str] = None,
    model_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Train the ticket classifier from CSV, persist it to disk, and run stratified evaluation."""
    texts, labels = load_training_data(csv_path)
    pipeline = build_pipeline()
    pipeline.fit(texts, labels)

    target_path = model_path or Config.MODEL_PATH
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    joblib.dump(pipeline, target_path)

    eval_summary = evaluate_classifier(csv_path)
    return {
        "model_path": target_path,
        "num_samples": len(texts),
        "classes": list(pipeline.classes_),
        "cv_accuracy_mean": eval_summary["accuracy"],
        "macro_f1": eval_summary["macro_f1"],
        "weighted_f1": eval_summary["weighted_f1"],
        "evaluation": eval_summary,
    }


class TicketClassifier:
    """Wrapper around the persisted TF-IDF + Logistic Regression ticket classifier."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_path = model_path or Config.MODEL_PATH
        self.pipeline: Optional[Pipeline] = None
        self.ensure_loaded()

    def ensure_loaded(self) -> None:
        """Load the saved model from disk, or train and save if not present."""
        if os.path.exists(self.model_path):
            self.pipeline = joblib.load(self.model_path)
        else:
            train_and_save_model(model_path=self.model_path)
            self.pipeline = joblib.load(self.model_path)

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict EV support category and confidence score for a ticket description.
        Rejects empty or meaningless greetings/filler inputs without fabricating a category.
        """
        validation = validate_issue_description(text)
        if not validation["is_valid"]:
            return {
                "category": "Insufficient Input",
                "confidence": 0.0,
                "probabilities": {},
                "needs_more_info": True,
                "validation_reason": validation["reason"],
            }

        assert self.pipeline is not None
        probs = self.pipeline.predict_proba([text.strip()])[0]
        classes = list(self.pipeline.classes_)
        prob_map = {
            cls: round(float(p), 4)
            for cls, p in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
        }
        sorted_probs = sorted(probs, reverse=True)
        best_idx = int(probs.argmax())
        best_conf = round(float(probs[best_idx]), 4)
        margin = (
            round(float(sorted_probs[0] - sorted_probs[1]), 4)
            if len(sorted_probs) >= 2
            else best_conf
        )
        is_uncertain = (
            best_conf < UNCERTAINTY_CONFIDENCE_THRESHOLD
            or margin < UNCERTAINTY_MARGIN_THRESHOLD
        )
        uncertainty_note = (
            f"Uncertain ML classification (confidence={best_conf:.2f}, margin={margin:.2f}); "
            "diagnostic evidence and human review should take precedence."
            if is_uncertain
            else ""
        )
        return {
            "category": classes[best_idx],
            "confidence": best_conf,
            "confidence_margin": margin,
            "is_uncertain": is_uncertain,
            "uncertainty_note": uncertainty_note,
            "probabilities": prob_map,
            "needs_more_info": False,
            "validation_reason": "",
        }
