"""
Single Email Testing Script for Email Threat Analysis Pipeline.

Validates:
raw email file -> email parser -> text preprocessing -> text features
-> URL features -> domain features -> header features -> structured feature output
"""

import os
from pathlib import Path
import pprint
import sys

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.preprocessing.feature_extraction import extract_features


def test_email(file_path: str = "ml/data/raw/test/email_0001.eml") -> None:
    path = Path(file_path)
    if not path.is_file():
        # Fallback to legitimate folder if test folder not present
        alt_path = Path("ml/data/raw/legitimate/email_0001.eml")
        if alt_path.is_file():
            path = alt_path
        else:
            print(f"Error: Email file not found at {file_path}")
            sys.exit(1)

    print(f"Loading email from: {path}\n")
    features = extract_features(str(path))
    meta = features["metadata"]

    print("Email successfully parsed\n")

    print(f"Subject:\n{meta['subject']}")
    print(f"From:\n{meta['from']}")
    print(f"To:\n{meta['to']}")
    print()

    print("Received Headers:")
    print(features["header_features"]["received_count"])
    print()

    print("URLs Found:")
    print(features["url_features"]["url_count"])
    if features["url_features"]["extracted_urls"]:
        for u in features["url_features"]["extracted_urls"]:
            print(f"  {u}")
    print()

    print("Domains Found:")
    print(features["domain_features"]["domain_count"])
    print(f"  Sender Domain: {features['domain_features']['sender_domain']}")
    if features["domain_features"]["url_domains"]:
        print(f"  URL Domains: {', '.join(features['domain_features']['url_domains'])}")
    print()

    print("Header Features:")
    pprint.pprint(features["header_features"], indent=2)
    print()

    print("Text Features:")
    pprint.pprint(features["text_features"], indent=2)
    print()

    print("URL Features:")
    pprint.pprint(features["url_features"], indent=2)
    print()

    print("Domain Features:")
    pprint.pprint(features["domain_features"], indent=2)
    print()

    print("Overall Extracted Features:")
    pprint.pprint(features["flattened_features"], indent=2)
    print()


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "ml/data/raw/test/email_0001.eml"
    test_email(target)
