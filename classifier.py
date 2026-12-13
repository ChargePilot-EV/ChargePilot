"""NLP ticket classification pipeline, stratified evaluation, and input-quality validation."""

import csv
import json
import math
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
    log_loss,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import Config

UNCERTAINTY_CONFIDENCE_THRESHOLD = Config.CLASSIFIER_MEDIUM_CONFIDENCE_THRESHOLD
UNCERTAINTY_MARGIN_THRESHOLD = Config.CLASSIFIER_MARGIN_THRESHOLD
HIGH_CONFIDENCE_THRESHOLD = Config.CLASSIFIER_HIGH_CONFIDENCE_THRESHOLD


def classify_confidence_band(
    confidence: Optional[float],
    margin: Optional[float] = None,
    high_threshold: Optional[float] = None,
    medium_threshold: Optional[float] = None,
    margin_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Map raw classifier confidence and top-1/top-2 margin into explicit High / Medium / Low
    confidence bands and determine whether human review is required.
    Safely routes missing, NaN, or out-of-range values to Low + human review.
    """
    hi_t = Config.CLASSIFIER_HIGH_CONFIDENCE_THRESHOLD if high_threshold is None else float(high_threshold)
    med_t = Config.CLASSIFIER_MEDIUM_CONFIDENCE_THRESHOLD if medium_threshold is None else float(medium_threshold)
    mar_t = Config.CLASSIFIER_MARGIN_THRESHOLD if margin_threshold is None else float(margin_threshold)

    try:
        conf_val = float(confidence) if confidence is not None else float("nan")
    except (TypeError, ValueError):
        conf_val = float("nan")

    if math.isnan(conf_val) or math.isinf(conf_val) or conf_val < 0.0 or conf_val > 1.0:
        return {
            "confidence_band": "Low",
            "human_review_required": True,
            "routing_reason": "Missing or invalid classifier confidence; routed to human review.",
        }

    margin_val: Optional[float] = None
    if margin is not None:
        try:
            m_f = float(margin)
            if not math.isnan(m_f) and not math.isinf(m_f):
                margin_val = m_f
        except (TypeError, ValueError):
            margin_val = None

    if conf_val < med_t:
        return {
            "confidence_band": "Low",
            "human_review_required": True,
            "routing_reason": (
                f"Low classifier confidence ({conf_val:.2f} < {med_t:.2f}); "
                "human review required rather than treating category as certain."
            ),
        }

    if margin_val is not None and margin_val < mar_t:
        return {
            "confidence_band": "Low",
            "human_review_required": True,
            "routing_reason": (
                f"Ambiguous top-2 margin ({margin_val:.2f} < {mar_t:.2f}); "
                "human review required to disambiguate competing categories."
            ),
        }

    if conf_val >= hi_t:
        return {
            "confidence_band": "High",
            "human_review_required": False,
            "routing_reason": (
                f"High classifier confidence ({conf_val:.2f} >= {hi_t:.2f}); "
                "proceeding with standard diagnostic verification."
            ),
        }

    return {
        "confidence_band": "Medium",
        "human_review_required": False,
        "routing_reason": (
            f"Medium classifier confidence ({med_t:.2f} <= {conf_val:.2f} < {hi_t:.2f}); "
            "proceeding with diagnostic verification and confidence-gated escalation."
        ),
    }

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


def _wilson_ci_95(successes: int, total: int) -> Tuple[float, float]:
    """Compute exact Wilson 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _compute_oof_calibration(
    pipeline: Pipeline,
    texts: List[str],
    labels: List[str],
    skf: StratifiedKFold,
) -> Dict[str, Any]:
    """
    Compute leakage-free out-of-fold predictions, top-1 & multiclass Brier scores,
    multiclass log loss, ECE, 5-bin reliability diagram data, and per-class calibration.
    """
    oof_probs = cross_val_predict(pipeline, texts, labels, cv=skf, method="predict_proba")
    fitted_clone = Pipeline(pipeline.steps)
    fitted_clone.fit(texts, labels)
    pipe_classes = [str(c) for c in fitted_clone.classes_]
    cls_to_idx = {c: i for i, c in enumerate(pipe_classes)}

    pred_indices = oof_probs.argmax(axis=1)
    preds = [pipe_classes[idx] for idx in pred_indices]
    confs = oof_probs.max(axis=1)
    correct = [1.0 if p == y else 0.0 for p, y in zip(preds, labels)]

    mean_conf = round(float(confs.mean()), 4)
    top1_brier = round(
        float(sum((float(c) - y) ** 2 for c, y in zip(confs, correct)) / len(correct)), 4
    )

    # True multiclass Brier score: mean over samples of sum_k (p_k - y_k)^2
    mc_brier_sum = 0.0
    for prob_row, y_true in zip(oof_probs, labels):
        t_idx = cls_to_idx[y_true]
        for k, p_k in enumerate(prob_row):
            y_k = 1.0 if k == t_idx else 0.0
            mc_brier_sum += (float(p_k) - y_k) ** 2
    multiclass_brier = round(mc_brier_sum / len(labels), 4)

    mc_log_loss = round(float(log_loss(labels, oof_probs, labels=pipe_classes)), 4)

    ece = 0.0
    reliability_bins: List[Dict[str, Any]] = []
    bin_edges = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    for lo, hi in bin_edges:
        hi_label = 1.0 if hi > 1.0 else hi
        bucket = [(float(c), y) for c, y in zip(confs, correct) if lo <= float(c) < hi]
        if bucket:
            b_acc = sum(y for _, y in bucket) / len(bucket)
            b_conf = sum(c for c, _ in bucket) / len(bucket)
            ece += (len(bucket) / len(correct)) * abs(b_acc - b_conf)
            reliability_bins.append(
                {
                    "bin": f"{lo:.1f}-{hi_label:.1f}",
                    "count": len(bucket),
                    "avg_confidence": round(b_conf, 4),
                    "empirical_accuracy": round(b_acc, 4),
                    "gap": round(abs(b_acc - b_conf), 4),
                }
            )
        else:
            reliability_bins.append(
                {
                    "bin": f"{lo:.1f}-{hi_label:.1f}",
                    "count": 0,
                    "avg_confidence": None,
                    "empirical_accuracy": None,
                    "gap": None,
                }
            )

    per_class_cal: Dict[str, Dict[str, Any]] = {}
    for cls_name in sorted(pipe_classes):
        k = cls_to_idx[cls_name]
        probs_k = [float(row[k]) for row in oof_probs]
        y_k = [1.0 if y == cls_name else 0.0 for y in labels]
        ovr_brier = round(sum((p - y) ** 2 for p, y in zip(probs_k, y_k)) / len(y_k), 4)
        mean_p = round(sum(probs_k) / len(probs_k), 4)
        emp_rate = round(sum(y_k) / len(y_k), 4)
        per_class_cal[cls_name] = {
            "support": int(sum(y_k)),
            "mean_predicted_prob": mean_p,
            "empirical_rate": emp_rate,
            "ovr_brier_score": ovr_brier,
            "calibration_bias": round(mean_p - emp_rate, 4),
        }

    return {
        "preds": preds,
        "oof_mean_confidence": mean_conf,
        "top1_brier_score": top1_brier,
        "multiclass_brier_score": multiclass_brier,
        "log_loss": mc_log_loss,
        "expected_calibration_error": round(ece, 4),
        "reliability_bins": reliability_bins,
        "per_class_calibration": per_class_cal,
    }


def evaluate_classifier(csv_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Run reproducible 5-fold Stratified Cross-Validation and return:
    accuracy, macro_f1, weighted_f1, per-category precision/recall/F1,
    confusion matrix, multiclass calibration metrics, reliability diagram bins,
    overfitting gap, confused pairs, and duplicate checks.
    """
    texts, labels = load_training_data(csv_path)
    classes = sorted(set(labels))
    pipeline = build_pipeline()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cal = _compute_oof_calibration(pipeline, texts, labels, skf)
    preds = cal["preds"]

    # Measure training-set accuracy explicitly alongside CV accuracy to surface overfitting gap
    train_pipe = build_pipeline()
    train_pipe.fit(texts, labels)
    train_preds = train_pipe.predict(texts)
    train_acc = round(float(accuracy_score(labels, train_preds)), 4)

    correct_count = sum(1 for p, y in zip(preds, labels) if p == y)
    acc = round(float(accuracy_score(labels, preds)), 4)
    ci_lo, ci_hi = _wilson_ci_95(correct_count, len(labels))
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
        "accuracy_ci_95": [ci_lo, ci_hi],
        "uncertainty_interval_note": (
            f"Overall 95% Wilson CI is [{ci_lo:.4f}, {ci_hi:.4f}] on n={len(texts)} samples; "
            "per-class (n=25) and per-bin calibration intervals are too wide for narrow reliability guarantees."
        ),
        "train_accuracy": train_acc,
        "overfitting_gap": overfitting_gap,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "oof_mean_confidence": cal["oof_mean_confidence"],
        "top1_brier_score": cal["top1_brier_score"],
        "multiclass_brier_score": cal["multiclass_brier_score"],
        "log_loss": cal["log_loss"],
        "expected_calibration_error": cal["expected_calibration_error"],
        "reliability_bins": cal["reliability_bins"],
        "per_class_calibration": cal["per_class_calibration"],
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
        cal = _compute_oof_calibration(pipe, texts, labels, skf)
        preds = cal["preds"]
        results.append(
            {
                "model": name,
                "accuracy": round(float(accuracy_score(labels, preds)), 4),
                "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
                "weighted_f1": round(float(f1_score(labels, preds, average="weighted")), 4),
                "oof_mean_confidence": cal["oof_mean_confidence"],
                "top1_brier_score": cal["top1_brier_score"],
                "multiclass_brier_score": cal["multiclass_brier_score"],
                "log_loss": cal["log_loss"],
                "expected_calibration_error": cal["expected_calibration_error"],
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
                "confidence_band": "Low",
                "human_review_required": True,
                "routing_reason": validation["reason"],
                "confidence_is_calibrated": False,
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
        band_info = classify_confidence_band(best_conf, margin=margin)
        is_uncertain = bool(band_info["human_review_required"])
        uncertainty_note = (
            f"Uncertain ML classification (confidence={best_conf:.2f}, margin={margin:.2f}); "
            "diagnostic evidence and human review should take precedence."
            if is_uncertain
            else ""
        )
        return {
            "category": str(classes[best_idx]),
            "confidence": best_conf,
            "confidence_margin": margin,
            "confidence_band": band_info["confidence_band"],
            "human_review_required": band_info["human_review_required"],
            "routing_reason": band_info["routing_reason"],
            "confidence_is_calibrated": False,
            "is_uncertain": is_uncertain,
            "uncertainty_note": uncertainty_note,
            "probabilities": prob_map,
            "needs_more_info": False,
            "validation_reason": "",
        }
