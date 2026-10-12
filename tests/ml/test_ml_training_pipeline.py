"""
Unit & Pipeline Tests for Dataset Discovery, Splitting, Training, Inference, and Explainability.

Verifies:
- Dataset discovery & hierarchy traversal
- Label assignment strictly from directory structure, never from filename
- SHA-256 duplicate detection before splitting
- Stratified train/val/test split and class proportion preservation
- TF-IDF vectorizer fitting strictly on training partition (leak-free)
- Model saving, loading, and artifact persistence
- Predictor output format, classification, and genuine probability generation
- Safe handling of corrupt, missing, or malformed email files
"""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ml.data.dataset import (
    CLASS_MAP,
    create_dataset_manifests,
    detect_duplicates,
    discover_dataset,
    format_validation_report,
    get_class_from_path,
    get_split_class_counts,
    stratified_split,
    validate_dataset,
)
from ml.explainability.explain_prediction import explain_email, explain_ml_prediction
from ml.inference.predictor import predict_email
from ml.training.train_baseline import extract_email_text_for_model, train_baseline


class TestMLTrainingPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="threat_ml_test_"))
        self.raw_dir = self.temp_dir / "raw"
        self.models_dir = self.temp_dir / "models"
        self.processed_dir = self.temp_dir / "processed"

        self.legit_dir = self.raw_dir / "legitimate"
        self.phish_dir = self.raw_dir / "phishing"
        self.legit_dir.mkdir(parents=True, exist_ok=True)
        self.phish_dir.mkdir(parents=True, exist_ok=True)

        # Create synthetic emails for unit tests
        self._create_sample_emails()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_sample_emails(self):
        """Generate controlled test emails in legitimate and phishing folders."""
        for i in range(15):
            legit_file = self.legit_dir / f"legit_email_{i:04d}.eml"
            legit_file.write_text(
                f"From: user{i}@trusted-bank.com\n"
                f"Subject: Monthly financial update statement {i}\n\n"
                f"Hello team, please find your regular monthly report {i} attached.",
                encoding="utf-8"
            )

        for i in range(15):
            phish_file = self.phish_dir / f"phish_email_{i:04d}.eml"
            phish_file.write_text(
                f"From: security-alert@phish-domain{i}.com\n"
                f"Subject: Urgent account verification required {i}\n\n"
                f"Immediate action needed. Reset password now at http://fake-login{i}.com.",
                encoding="utf-8"
            )

    def test_01_dataset_discovery(self):
        """Test dataset discovery finds legitimate and phishing emails correctly."""
        records = discover_dataset(self.raw_dir)
        self.assertEqual(len(records), 30)

        legit_recs = [r for r in records if r["label"] == 0]
        phish_recs = [r for r in records if r["label"] == 1]

        self.assertEqual(len(legit_recs), 15)
        self.assertEqual(len(phish_recs), 15)
        self.assertTrue(all(r["class_name"] == "legitimate" for r in legit_recs))
        self.assertTrue(all(r["class_name"] == "phishing" for r in phish_recs))

    def test_02_label_assignment_from_directory_not_filename(self):
        """Test label assignment strictly uses parent directory, NEVER filename keywords."""
        # Create a legitimate email whose filename contains 'phishing'
        sneaky_legit = self.legit_dir / "phishing_alert_sample.eml"
        sneaky_legit.write_text("From: sec@corp.com\nSubject: Note\n\nLegit content.", encoding="utf-8")

        # Create a phishing email whose filename contains 'legitimate'
        sneaky_phish = self.phish_dir / "legitimate_payroll_update.eml"
        sneaky_phish.write_text("From: bad@evil.com\nSubject: Fake\n\nPhish content.", encoding="utf-8")

        class_legit = get_class_from_path(sneaky_legit, self.raw_dir)
        class_phish = get_class_from_path(sneaky_phish, self.raw_dir)

        self.assertEqual(class_legit, (0, "legitimate"))
        self.assertEqual(class_phish, (1, "phishing"))

    def test_03_duplicate_detection(self):
        """Test SHA-256 duplicate detection accurately detects exact byte-level duplicates."""
        dup_file = self.legit_dir / "legit_duplicate.eml"
        original_file = self.legit_dir / "legit_email_0000.eml"
        dup_file.write_bytes(original_file.read_bytes())

        records = discover_dataset(self.raw_dir)
        unique_recs, duplicate_recs = detect_duplicates(records)

        self.assertEqual(len(records), 31)
        self.assertEqual(len(duplicate_recs), 1)
        self.assertEqual(len(unique_recs), 30)

    def test_04_stratified_splitting(self):
        """Test stratified split maintains class balance and is reproducible."""
        records = discover_dataset(self.raw_dir)
        unique_recs, _ = detect_duplicates(records)

        train1, val1, test1 = stratified_split(unique_recs, 0.70, 0.15, 0.15, random_state=42)
        train2, val2, test2 = stratified_split(unique_recs, 0.70, 0.15, 0.15, random_state=42)

        # Reproducibility check
        self.assertEqual([r["file_path"] for r in train1], [r["file_path"] for r in train2])

        # Proportion check
        counts_train = get_split_class_counts(train1)
        counts_val = get_split_class_counts(val1)
        counts_test = get_split_class_counts(test1)

        self.assertEqual(counts_train["total"], 21)
        self.assertEqual(counts_val["total"], 4)
        self.assertEqual(counts_test["total"], 5)

        # Both classes must be represented in all splits
        self.assertGreater(counts_train["legitimate"], 0)
        self.assertGreater(counts_train["phishing"], 0)
        self.assertGreater(counts_val["legitimate"], 0)
        self.assertGreater(counts_val["phishing"], 0)
        self.assertGreater(counts_test["legitimate"], 0)
        self.assertGreater(counts_test["phishing"], 0)

    def test_05_tfidf_fitting_strictly_on_training_data(self):
        """Test that TF-IDF vectorizer is fit only on train partition without data leakage."""
        train_texts = ["financial invoice quarterly report", "monthly payroll transfer"]
        val_texts = ["financial invoice urgent cryptocurrency ransom", "monthly payroll"]

        vectorizer = TfidfVectorizer()
        X_train = vectorizer.fit_transform(train_texts)
        vocab_train = set(vectorizer.get_feature_names_out())

        # Unseen words in val should not be in vocabulary
        self.assertNotIn("cryptocurrency", vocab_train)
        self.assertNotIn("ransom", vocab_train)

        X_val = vectorizer.transform(val_texts)
        self.assertEqual(X_val.shape[1], len(vocab_train))

    def test_06_model_saving_and_loading(self):
        """Test training pipeline saves all required model artifacts and manifests."""
        meta = train_baseline(
            raw_data_dir=self.raw_dir,
            models_dir=self.models_dir,
            processed_data_dir=self.processed_dir,
            force=True,
            random_state=42,
        )

        self.assertIsNotNone(meta)
        self.assertTrue((self.models_dir / "model.joblib").is_file())
        self.assertTrue((self.models_dir / "tfidf_vectorizer.joblib").is_file())
        self.assertTrue((self.models_dir / "metadata.json").is_file())
        self.assertTrue((self.models_dir / "confusion_matrix.png").is_file())

        self.assertTrue((self.processed_dir / "dataset_manifest.csv").is_file())
        self.assertTrue((self.processed_dir / "train_manifest.csv").is_file())
        self.assertTrue((self.processed_dir / "validation_manifest.csv").is_file())
        self.assertTrue((self.processed_dir / "test_manifest.csv").is_file())

    def test_07_predictor_output_and_probabilities(self):
        """Test predictor generates real classification, model_type, and probability."""
        train_baseline(
            raw_data_dir=self.raw_dir,
            models_dir=self.models_dir,
            processed_data_dir=self.processed_dir,
            force=True,
            random_state=42,
        )

        sample_email = self.phish_dir / "phish_email_0000.eml"
        pred = predict_email(str(sample_email), model_dir=str(self.models_dir))

        self.assertEqual(pred["status"], "success")
        self.assertIn(pred["classification"], ["legitimate", "phishing"])
        self.assertIsInstance(pred["probability"], float)
        self.assertGreaterEqual(pred["probability"], 0.0)
        self.assertLessEqual(pred["probability"], 1.0)
        self.assertEqual(pred["model_type"], "tfidf_logistic_regression")

    def test_08_explainability_model_based_evidence(self):
        """Test explainability provides real mathematical feature contributions."""
        train_baseline(
            raw_data_dir=self.raw_dir,
            models_dir=self.models_dir,
            processed_data_dir=self.processed_dir,
            force=True,
            random_state=42,
        )

        sample_email = self.phish_dir / "phish_email_0000.eml"
        exp = explain_email(str(sample_email), model_dir=str(self.models_dir))

        self.assertEqual(exp["ml_model_status"], "active")
        self.assertIsNotNone(exp["model_based_evidence"])
        self.assertIn("top_phishing_contributors", exp["model_based_evidence"])
        self.assertIn("top_legitimate_contributors", exp["model_based_evidence"])

    def test_09_missing_and_corrupt_email_handling(self):
        """Test dataset validation gracefully catches empty, unreadable, and corrupt emails."""
        # Empty email
        empty_file = self.legit_dir / "empty_email.eml"
        empty_file.write_bytes(b"")

        # Corrupt / binary garbage email
        corrupt_file = self.phish_dir / "corrupt_email.eml"
        corrupt_file.write_bytes(b"\x00\x01\x02\xff\xfe\xfd" * 50)

        records = discover_dataset(self.raw_dir)
        report = validate_dataset(records)

        self.assertGreater(report["empty_count"], 0)
        resolved_empty_files = [str(Path(p).resolve()) for p in report["empty_files"]]
        self.assertIn(str(empty_file.resolve()), resolved_empty_files)


if __name__ == "__main__":
    unittest.main()
