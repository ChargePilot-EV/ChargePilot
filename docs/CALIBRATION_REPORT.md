# ChargePilot Classifier Calibration & Confidence Routing Report

**Evaluation Strategy:** Leakage-free 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `data/ev_tickets_training.csv` (`n = 225` samples, `25` per class across `9` categories, `0` duplicates). Out-of-fold probabilities are never computed on samples used to fit the corresponding base model.

---

## 1. Model Comparison (Out-of-Fold Stratified CV)

| Model | Accuracy | Macro F1 | Weighted F1 | Mean Conf. | Top-1 Brier | Multiclass Brier | Log Loss | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + LogisticRegression (Primary)** | **0.9067** | **0.9069** | **0.9069** | 0.3396 | 0.3937 | 0.5181 | 1.1636 | 0.5671 |
| TF-IDF + Calibrated(LogisticRegression) | 0.8978 | 0.8982 | 0.8982 | 0.6711 | 0.1194 | 0.2162 | 0.5022 | 0.2267 |
| TF-IDF + Calibrated(LinearSVC) | 0.8978 | 0.8981 | 0.8981 | 0.6822 | 0.1125 | 0.2057 | 0.4835 | 0.2156 |
| TF-IDF + ComplementNB | 0.8756 | 0.8719 | 0.8719 | 0.2658 | 0.4661 | 0.6243 | 1.4001 | 0.6098 |

- **95% Wilson CI on Primary Accuracy (`n = 225`):** `[0.8615, 0.9381]`.
- **Training Accuracy vs. CV Accuracy:** `1.0000` vs. `0.9067` (`overfitting_gap = 0.0933`).
- **Dataset Size Limitation:** With `n = 25` samples per class (`45` per CV fold), per-class and per-bin calibration confidence intervals are too wide for narrow probability guarantees. Raw `LogisticRegression` outputs are therefore explicitly treated as **heuristic confidence scores, not calibrated probabilities** (`confidence_is_calibrated = False`).

---

## 2. Reliability Diagram (Primary `LogisticRegression`, 5 OOF Confidence Bins)

```text
Empirical Accuracy vs. Mean Predicted Confidence (Underconfident across populated bins)
Bin 0.0-0.2 (n= 23): Conf 0.1696 | Acc 0.5652 | Gap 0.3956  | #####...... (56.5% vs 17.0%)
Bin 0.2-0.4 (n=131): Conf 0.2975 | Acc 0.9160 | Gap 0.6185  | #########.. (91.6% vs 29.8%)
Bin 0.4-0.6 (n= 67): Conf 0.4638 | Acc 1.0000 | Gap 0.5362  | ##########. (100%  vs 46.4%)
Bin 0.6-0.8 (n=  4): Conf 0.6149 | Acc 1.0000 | Gap 0.3851  | ##########. (100%  vs 61.5%)
Bin 0.8-1.0 (n=  0): Conf   N/A  | Acc   N/A  | Gap   N/A   | (no OOF predictions >= 0.80)
```

---

## 3. Per-Class One-vs-Rest Calibration Diagnostics

| Category | Support | Mean Pred. Prob. | Empirical Rate | OvR Brier | Calibration Bias |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Authentication Failure | 25 | 0.1110 | 0.1111 | 0.0613 | -0.0001 |
| Charger Offline | 25 | 0.1115 | 0.1111 | 0.0578 | +0.0004 |
| Charging Session Failure | 25 | 0.1111 | 0.1111 | 0.0693 | 0.0000 |
| Connector or Charging Failure | 25 | 0.1119 | 0.1111 | 0.0511 | +0.0008 |
| Energy Mismatch | 25 | 0.1099 | 0.1111 | 0.0538 | -0.0012 |
| General EV Support | 25 | 0.1105 | 0.1111 | 0.0554 | -0.0006 |
| Payment Failure | 25 | 0.1093 | 0.1111 | 0.0652 | -0.0018 |
| Refund Request | 25 | 0.1138 | 0.1111 | 0.0559 | +0.0027 |
| Slow Charging | 25 | 0.1111 | 0.1111 | 0.0483 | 0.0000 |

---

## 4. Confidence-Aware Routing Rules (`classifier.py`, `agents.py`)
Thresholds are configurable in `config.py` (`CLASSIFIER_HIGH_CONFIDENCE_THRESHOLD = 0.55`, `CLASSIFIER_MEDIUM_CONFIDENCE_THRESHOLD = 0.35`, `CLASSIFIER_MARGIN_THRESHOLD = 0.08`):
- **High (`conf >= 0.55` and `margin >= 0.08`):** Proceeds with standard diagnostic verification (`human_review_required = False`).
- **Medium (`0.35 <= conf < 0.55` and `margin >= 0.08`):** Proceeds with diagnostic verification and confidence-gated escalation (`human_review_required = False`).
- **Low (`conf < 0.35`, `margin < 0.08`, or missing/NaN/out-of-range confidence):** Sets `human_review_required = True` and triggers `EscalationAgent` human review with an explicit `routing_reason`.
- **Severity Independence:** `severity.py` P1–P4 rules remain deterministic and diagnostic-driven; confidence alone never downgrades a critical incident or determines severity.
