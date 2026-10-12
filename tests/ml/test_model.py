"""
Tests for Model Inference, Metrics, and Evaluation Engine.
"""

from pathlib import Path
import sys
import unittest

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.evaluation.confusion_matrix import compute_confusion_matrix
from ml.evaluation.evaluate import evaluate_model
from ml.evaluation.metrics import calculate_classification_metrics
from ml.inference.predictor import predict_email


class TestModelModule(unittest.TestCase):

    def test_metrics_calculation(self):
        """Test calculation of precision, recall, F1, and critical False Negative Rate."""
        y_true = [0, 0, 1, 1, 1]
        y_pred = [0, 1, 1, 0, 1]  # 1 False Positive, 1 False Negative

        metrics = calculate_classification_metrics(y_true=y_true, y_pred=y_pred, pos_label=1)

        self.assertEqual(metrics["accuracy"], 0.6)
        # Recall = TP / (TP + FN) = 2 / 3 = 0.6667
        self.assertAlmostEqual(metrics["recall"], 0.6667, places=3)
        # False Negative Rate = FN / (FN + TP) = 1 / 3 = 0.3333
        self.assertAlmostEqual(metrics["false_negative_rate"], 0.3333, places=3)
        # False Positive Rate = FP / (FP + TN) = 1 / 2 = 0.5
        self.assertEqual(metrics["false_positive_rate"], 0.5)

    def test_confusion_matrix_structure(self):
        """Test confusion matrix computes TN, FP, FN, TP correctly."""
        y_true = [0, 0, 1, 1]
        y_pred = [0, 0, 0, 1]  # 1 FN

        cm_res = compute_confusion_matrix(y_true, y_pred, labels=[0, 1])
        breakdown = cm_res["metrics_breakdown"]

        self.assertEqual(breakdown["true_negatives"], 2)
        self.assertEqual(breakdown["false_positives"], 0)
        self.assertEqual(breakdown["false_negatives"], 1)
        self.assertEqual(breakdown["true_positives"], 1)
        self.assertIn("Forensic Alert: 1 False Negatives", cm_res["formatted_table"])

    def test_evaluate_empty_input(self):
        """Test evaluate_model handles empty test set safely."""
        res = evaluate_model(model=None, vectorizer=None, test_texts=[], test_labels=[])
        self.assertEqual(res["status"], "error")

    def test_predict_without_trained_model(self):
        """Test predictor reports model_not_trained rather than fabricating predictions."""
        res = predict_email("ml/data/raw/test/email_0001.eml", model_dir="tests/fixtures/no_model")
        self.assertEqual(res["status"], "model_not_trained")
        self.assertIsNone(res["classification"])
        self.assertIsNone(res["probability"])


if __name__ == "__main__":
    unittest.main()
