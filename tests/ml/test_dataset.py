"""
Tests for Dataset Scanning and Data Preparation.
"""

from pathlib import Path
import sys
import unittest

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.training.train_baseline import scan_dataset, load_and_preprocess_emails


class TestDatasetModule(unittest.TestCase):

    def test_scan_dataset_structure(self):
        """Test dataset scanner discovers existing legitimate email without crashing."""
        data_dir = Path("ml/data/raw")
        categories = scan_dataset(data_dir)

        self.assertIn("legitimate", categories)
        self.assertIn("phishing", categories)
        self.assertIn("bec", categories)
        self.assertGreaterEqual(len(categories["legitimate"]), 1)

    def test_load_and_preprocess_emails(self):
        """Test loading and preprocessing on existing sample email."""
        sample_path = Path("ml/data/raw/legitimate/email_0001.eml")
        if sample_path.is_file():
            texts = load_and_preprocess_emails([sample_path])
            self.assertEqual(len(texts), 1)
            self.assertIn("optical analog computing", texts[0])


if __name__ == "__main__":
    unittest.main()
