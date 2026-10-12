"""
Model Evaluation Engine for Email Threat Classification.

Enforces sound evaluation methodology:
- Tests strictly on unseen evaluation/test sets
- Computes comprehensive classification metrics
- Emphasizes False Negative identification
- Never generates fabricated evaluation metrics
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np

from ml.evaluation.confusion_matrix import compute_confusion_matrix
from ml.evaluation.metrics import calculate_classification_metrics


def evaluate_model(
    model: Any,
    vectorizer: Any,
    test_texts: List[str],
    test_labels: List[int],
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Evaluate a fitted TF-IDF + Classifier model on unseen test samples.

    Parameters:
    - model: Trained scikit-learn classifier
    - vectorizer: Fitted TfidfVectorizer
    - test_texts: List of preprocessed email texts
    - test_labels: List of ground-truth integer labels (0=legitimate, 1=phishing)
    - class_names: Optional human-readable class names

    Returns:
    Structured dictionary with metrics, confusion matrix, and sample count.
    """
    if len(test_texts) == 0 or len(test_labels) == 0:
        return {
            "status": "error",
            "message": "Empty test set provided. Evaluation requires labeled test samples.",
            "metrics": {},
            "confusion_matrix": {}
        }

    # Transform test texts using ONLY the pre-fitted vectorizer (no refitting, prevents data leakage)
    X_test = vectorizer.transform(test_texts)
    y_true = np.array(test_labels)

    # Predict classifications
    y_pred = model.predict(X_test)

    # Predict probabilities if supported
    y_prob = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)
        # Class 1 (phishing) probability
        if probs.shape[1] >= 2:
            y_prob = probs[:, 1]

    # Calculate metrics
    metrics = calculate_classification_metrics(y_true=y_true, y_pred=y_pred, y_prob=y_prob, pos_label=1)

    # Calculate confusion matrix
    cm_results = compute_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        labels=[0, 1],
        class_names=class_names or ["Legitimate", "Phishing"]
    )

    return {
        "status": "evaluated",
        "sample_count": len(test_labels),
        "metrics": metrics,
        "confusion_matrix": cm_results,
    }
