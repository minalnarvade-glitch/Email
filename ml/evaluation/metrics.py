"""
Evaluation Metrics for Cybersecurity Threat Detection Models.

Prioritizes detection performance and critical risk metrics:
- Accuracy, Precision, Recall, F1-Score
- False Negative Rate (FNR): Critical in cybersecurity because an undetected phishing email
  allows malicious payloads/credentials theft.
- False Positive Rate (FPR): Measures user friction / legitimate disruption.
- ROC-AUC: Evaluates discriminative power across classification thresholds.
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_classification_metrics(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
    y_prob: Optional[Union[List[float], np.ndarray]] = None,
    pos_label: int = 1
) -> Dict[str, float]:
    """
    Calculate performance metrics with explicit forensic risk indicators.

    Returns:
    - accuracy
    - precision
    - recall
    - f1_score
    - false_negative_rate (FN / (FN + TP))
    - false_positive_rate (FP / (FP + TN))
    - roc_auc (if probability vector is provided)
    """
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    if len(y_true_arr) == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "false_negative_rate": 0.0,
            "false_positive_rate": 0.0,
            "roc_auc": None,
        }

    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    # Average mode based on unique class count
    unique_classes = np.unique(y_true_arr)
    is_binary = len(unique_classes) <= 2

    if is_binary:
        prec = float(precision_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0))
        rec = float(recall_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0))
        f1 = float(f1_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0))

        # Binary confusion components
        tp = int(np.sum((y_true_arr == pos_label) & (y_pred_arr == pos_label)))
        fn = int(np.sum((y_true_arr == pos_label) & (y_pred_arr != pos_label)))
        tn = int(np.sum((y_true_arr != pos_label) & (y_pred_arr != pos_label)))
        fp = int(np.sum((y_true_arr != pos_label) & (y_pred_arr == pos_label)))

        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    else:
        prec = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
        rec = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
        f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
        fnr = 0.0
        fpr = 0.0

    # ROC AUC calculation
    auc_val: Optional[float] = None
    if y_prob is not None and is_binary and len(unique_classes) == 2:
        try:
            auc_val = float(roc_auc_score(y_true_arr, np.array(y_prob)))
        except ValueError:
            auc_val = None

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "false_negative_rate": round(fnr, 4),
        "false_positive_rate": round(fpr, 4),
        "roc_auc": round(auc_val, 4) if auc_val is not None else None,
    }
