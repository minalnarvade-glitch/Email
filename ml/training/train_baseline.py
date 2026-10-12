"""
Baseline Threat Detection Model Training Pipeline (TF-IDF + Logistic Regression).

Safety & Data Integrity Guardrails:
- Discovers raw .eml emails from class directories (legitimate / phishing)
- Assigns labels strictly from directory structure, NEVER from filenames
- Validates all dataset emails for readability, empty files, and malformed structures
- Cryptographic SHA-256 deduplication BEFORE train/test splitting
- Stratified train (70%) / validation (15%) / test (15%) split with fixed random seed
- Strictly fits TF-IDF vectorizer ONLY on the training partition (prevents data leakage)
- Trains and compares Model A (class_weight=None) and Model B (class_weight='balanced')
- Selects configuration on validation partition and evaluates ONCE on held-out test set
- Saves trained model, vectorizer, confusion matrix plot, and rich metadata
- Generates processed dataset manifests (dataset_manifest.csv, train_manifest.csv, etc.)
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ml.data.dataset import (
    CLASS_MAP,
    create_dataset_manifests,
    detect_duplicates,
    discover_dataset,
    format_validation_report,
    get_split_class_counts,
    stratified_split,
    validate_dataset,
)
from ml.evaluation.confusion_matrix import compute_confusion_matrix
from ml.evaluation.evaluate import evaluate_model
from ml.evaluation.metrics import calculate_classification_metrics
from ml.preprocessing.clean_email import parse_raw_email
from ml.preprocessing.text_preprocessing import clean_email_text

# Minimum required samples per class for baseline model training
MIN_SAMPLES_PER_CLASS = 10
MIN_TOTAL_SAMPLES = 20


def scan_dataset(data_dir: Union[str, Path]) -> Dict[str, List[Path]]:
    """
    Scan raw data directory for labeled email files (.eml and .txt).
    Preserves backward compatibility with existing tests.
    """
    path = Path(data_dir)
    categories: Dict[str, List[Path]] = {"legitimate": [], "phishing": [], "bec": []}

    for cat in categories.keys():
        cat_path = path / cat
        if cat_path.is_dir():
            for ext in ("*.eml", "*.txt"):
                categories[cat].extend(sorted(list(cat_path.glob(ext))))

    return categories


def extract_email_text_for_model(email_input: Union[str, Path, bytes, Dict[str, Any]]) -> str:
    """
    Construct textual representation for TF-IDF training and inference.
    Combines: Subject, From, Reply-To, and safely cleaned body text.
    Avoids dumping raw binary headers into the vocabulary.
    """
    if isinstance(email_input, dict):
        parsed = email_input
    else:
        parsed = parse_raw_email(email_input)

    subj = parsed.get("subject", "") or ""
    from_hdr = parsed.get("from", "") or ""
    reply_to = parsed.get("reply_to", "") or ""
    body_text = parsed.get("body_text", "") or ""
    body_html = parsed.get("body_html", "") or ""

    cleaned_body = clean_email_text(body_text=body_text, body_html=body_html, lowercase=True)

    parts = [p.strip() for p in [subj, from_hdr, reply_to, cleaned_body] if p.strip()]
    return " ".join(parts).lower()


def load_and_preprocess_emails(file_paths: List[Path]) -> List[str]:
    """
    Load raw emails, parse structure, and produce cleaned preprocessed texts.
    Preserves backward compatibility with existing tests.
    """
    cleaned_texts = []
    for fp in file_paths:
        try:
            text = extract_email_text_for_model(fp)
            cleaned_texts.append(text)
        except Exception as e:
            print(f"Warning: Failed to parse {fp.name}: {e}")
    return cleaned_texts


def build_text_corpus(records: List[Dict[str, Any]]) -> Tuple[List[str], List[int]]:
    """
    Extract preprocessed texts and integer labels for a list of dataset records.
    """
    texts = []
    labels = []
    for rec in records:
        fpath = Path(rec["file_path"])
        try:
            text = extract_email_text_for_model(fpath)
            texts.append(text)
            labels.append(rec["label"])
        except Exception as e:
            print(f"Warning: Failed to preprocess {fpath.name}: {e}")
    return texts, labels


def train_baseline(
    raw_data_dir: Union[str, Path] = "ml/data/raw",
    models_dir: Union[str, Path] = "ml/models/baseline",
    processed_data_dir: Union[str, Path] = "ml/data/processed",
    force: bool = False,
    random_state: int = 42,
) -> Optional[Dict[str, Any]]:
    """
    Execute baseline threat detection training pipeline with rigorous forensic safeguards:
    1. Automatic dataset discovery (supporting nested subdirectories)
    2. Comprehensive dataset validation and reporting
    3. Cryptographic SHA-256 duplicate detection before split
    4. Stratified 70/15/15 Train / Validation / Test split
    5. Clean email text extraction (Subject, From, Reply-To, Body)
    6. TF-IDF vectorizer fit strictly on training partition only
    7. Training and comparing Model A (class_weight=None) vs Model B (class_weight='balanced')
    8. Evaluating tradeoffs on validation partition and selecting best configuration
    9. Evaluating selected model once on held-out test partition
    10. Saving model artifacts, vectorizer, confusion matrix visualization, and metadata
    11. Saving processed dataset manifests
    """
    raw_path = Path(raw_data_dir).resolve()
    print("=" * 60)
    print("AI-POWERED EMAIL THREAT DETECTION - BASELINE TRAINING PIPELINE")
    print("=" * 60)
    print(f"Scanning raw data directory: {raw_path}")

    # 1. Discover dataset
    try:
        discovered_records = discover_dataset(raw_path)
    except FileNotFoundError:
        print(f"Error: Raw data directory not found: {raw_path}")
        return None

    # Check minimum adequacy
    legit_disc = [r for r in discovered_records if r["label"] == 0]
    phish_disc = [r for r in discovered_records if r["label"] == 1]
    total_disc = len(discovered_records)

    has_enough_samples = (
        len(legit_disc) >= MIN_SAMPLES_PER_CLASS
        and len(phish_disc) >= MIN_SAMPLES_PER_CLASS
        and total_disc >= MIN_TOTAL_SAMPLES
    )

    if not has_enough_samples and not force:
        print("Training skipped.")
        print()
        print("Reason:")
        print("Insufficient labeled training data.")
        print()
        print(f"Current samples: {total_disc}")
        print(f"  - Legitimate: {len(legit_disc)}")
        print(f"  - Phishing:   {len(phish_disc)}")
        print()
        print("Required:")
        print(f"A properly labeled dataset containing minimum {MIN_SAMPLES_PER_CLASS} per class, {MIN_TOTAL_SAMPLES} total.")
        return None

    # 2. Dataset Validation
    print("\nRunning dataset validation across all discovered emails...")
    val_report = validate_dataset(discovered_records)
    print("\n" + format_validation_report(val_report))

    # 3. Deduplication via SHA-256 BEFORE train/test split
    print("\nRunning cryptographic SHA-256 duplicate detection...")
    unique_records, duplicate_records = detect_duplicates(discovered_records)
    print(f"Total raw files:  {len(discovered_records)}")
    print(f"Exact duplicates: {len(duplicate_records)}")
    print(f"Unique emails:    {len(unique_records)}")

    # 4. Stratified Split (70% Train, 15% Validation, 15% Test)
    print("\nExecuting stratified train (70%) / validation (15%) / test (15%) split...")
    train_recs, val_recs, test_recs = stratified_split(
        unique_records,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        random_state=random_state,
    )

    train_counts = get_split_class_counts(train_recs)
    val_counts = get_split_class_counts(val_recs)
    test_counts = get_split_class_counts(test_recs)

    print(f"Train:      {train_counts['total']} (Legitimate: {train_counts['legitimate']}, Phishing: {train_counts['phishing']})")
    print(f"Validation: {val_counts['total']} (Legitimate: {val_counts['legitimate']}, Phishing: {val_counts['phishing']})")
    print(f"Test:       {test_counts['total']} (Legitimate: {test_counts['legitimate']}, Phishing: {test_counts['phishing']})")

    # 5. Extract preprocessed text
    print("\nExtracting and preprocessing email text content...")
    X_train_texts, y_train = build_text_corpus(train_recs)
    X_val_texts, y_val = build_text_corpus(val_recs)
    X_test_texts, y_test = build_text_corpus(test_recs)

    # 6. Fit TF-IDF strictly on training partition (prevent data leakage)
    print("\nFitting TF-IDF Vectorizer strictly on training partition...")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train_texts)
    X_val_vec = vectorizer.transform(X_val_texts)
    X_test_vec = vectorizer.transform(X_test_texts)

    vocab_size = len(vectorizer.vocabulary_)
    print(f"TF-IDF vocabulary size: {vocab_size} features")

    # 7. Model A vs Model B Training & Validation Comparison
    print("\nTraining Model A (class_weight=None)...")
    model_a = LogisticRegression(
        max_iter=1000,
        class_weight=None,
        random_state=random_state,
    )
    model_a.fit(X_train_vec, y_train)

    print("Training Model B (class_weight='balanced')...")
    model_b = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=random_state,
    )
    model_b.fit(X_train_vec, y_train)

    # Validation evaluation for Model A
    val_pred_a = model_a.predict(X_val_vec)
    val_prob_a = model_a.predict_proba(X_val_vec)[:, 1] if hasattr(model_a, "predict_proba") else None
    val_metrics_a = calculate_classification_metrics(y_true=y_val, y_pred=val_pred_a, y_prob=val_prob_a, pos_label=1)
    val_cm_a = compute_confusion_matrix(y_val, val_pred_a)

    # Validation evaluation for Model B
    val_pred_b = model_b.predict(X_val_vec)
    val_prob_b = model_b.predict_proba(X_val_vec)[:, 1] if hasattr(model_b, "predict_proba") else None
    val_metrics_b = calculate_classification_metrics(y_true=y_val, y_pred=val_pred_b, y_prob=val_prob_b, pos_label=1)
    val_cm_b = compute_confusion_matrix(y_val, val_pred_b)

    print("\n--- VALIDATION COMPARISON ---")
    print(f"Model A (Unweighted) -> Acc: {val_metrics_a['accuracy']:.4f}, Prec: {val_metrics_a['precision']:.4f}, Recall: {val_metrics_a['recall']:.4f}, F1: {val_metrics_a['f1_score']:.4f}, ROC-AUC: {val_metrics_a['roc_auc']:.4f}, FN: {val_cm_a['metrics_breakdown'].get('false_negatives', 0)}")
    print(f"Model B (Balanced)   -> Acc: {val_metrics_b['accuracy']:.4f}, Prec: {val_metrics_b['precision']:.4f}, Recall: {val_metrics_b['recall']:.4f}, F1: {val_metrics_b['f1_score']:.4f}, ROC-AUC: {val_metrics_b['roc_auc']:.4f}, FN: {val_cm_b['metrics_breakdown'].get('false_negatives', 0)}")

    # Model selection decision based on cybersecurity risk
    # In cybersecurity, missing phishing (False Negatives) is critical; high recall + strong F1 is prioritized
    if val_metrics_b["recall"] > val_metrics_a["recall"] and val_metrics_b["f1_score"] >= (val_metrics_a["f1_score"] - 0.02):
        selected_model = model_b
        selected_name = "Model B (class_weight='balanced')"
        selection_rationale = (
            f"Model B selected due to higher phishing recall ({val_metrics_b['recall']:.4f} vs {val_metrics_a['recall']:.4f}) "
            f"and lower false negatives ({val_cm_b['metrics_breakdown'].get('false_negatives', 0)} vs {val_cm_a['metrics_breakdown'].get('false_negatives', 0)}), "
            f"critically reducing undetected phishing risk while maintaining strong F1-score ({val_metrics_b['f1_score']:.4f})."
        )
    elif val_metrics_a["f1_score"] >= val_metrics_b["f1_score"]:
        selected_model = model_a
        selected_name = "Model A (class_weight=None)"
        selection_rationale = (
            f"Model A selected due to superior overall F1-score ({val_metrics_a['f1_score']:.4f} vs {val_metrics_b['f1_score']:.4f}) "
            f"and precision ({val_metrics_a['precision']:.4f} vs {val_metrics_b['precision']:.4f}) with balanced recall."
        )
    else:
        selected_model = model_b
        selected_name = "Model B (class_weight='balanced')"
        selection_rationale = "Model B selected prioritizing threat detection recall."

    print(f"\nSelection: {selected_name}")
    print(f"Rationale: {selection_rationale}")

    # 8. Unseen Held-Out Test Set Evaluation (Evaluated ONCE)
    print("\nEvaluating selected configuration ONCE on unseen held-out test partition...")
    test_pred = selected_model.predict(X_test_vec)
    test_prob = selected_model.predict_proba(X_test_vec)[:, 1] if hasattr(selected_model, "predict_proba") else None
    test_metrics = calculate_classification_metrics(y_true=y_test, y_pred=test_pred, y_prob=test_prob, pos_label=1)

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    cm_plot_file = models_path / "confusion_matrix.png"

    test_cm = compute_confusion_matrix(
        y_true=y_test,
        y_pred=test_pred,
        labels=[0, 1],
        class_names=["Legitimate", "Phishing"],
        save_path=cm_plot_file,
    )

    # 9. Format Report exactly as required
    report_text = f"""
========================================
EMAIL THREAT DETECTION BASELINE
========================================

Dataset
-------
Total unique emails: {len(unique_records)}
Legitimate: {val_report['legitimate_count']}
Phishing:   {val_report['phishing_count']}

Split
-----
Train:      {len(train_recs)}
Validation: {len(val_recs)}
Test:       {len(test_recs)}

Model
-----
TF-IDF + Logistic Regression ({selected_name})

Validation Results
------------------
Accuracy:  {val_metrics_b['accuracy'] if selected_model == model_b else val_metrics_a['accuracy']:.4f}
Precision: {val_metrics_b['precision'] if selected_model == model_b else val_metrics_a['precision']:.4f}
Recall:    {val_metrics_b['recall'] if selected_model == model_b else val_metrics_a['recall']:.4f}
F1:        {val_metrics_b['f1_score'] if selected_model == model_b else val_metrics_a['f1_score']:.4f}
ROC-AUC:   {val_metrics_b['roc_auc'] if selected_model == model_b else val_metrics_a['roc_auc']:.4f}

Test Results
------------
Accuracy:  {test_metrics['accuracy']:.4f}
Precision: {test_metrics['precision']:.4f}
Recall:    {test_metrics['recall']:.4f}
F1:        {test_metrics['f1_score']:.4f}
ROC-AUC:   {test_metrics['roc_auc']:.4f}

Confusion Matrix
----------------
                 Predicted
                 Legit  Phishing

Actual Legit     {test_cm['metrics_breakdown']['true_negatives']:<6} {test_cm['metrics_breakdown']['false_positives']:<8}
Actual Phishing  {test_cm['metrics_breakdown']['false_negatives']:<6} {test_cm['metrics_breakdown']['true_positives']:<8}
"""
    print(report_text)

    # 10. Save Model Artifacts
    model_file = models_path / "model.joblib"
    vectorizer_file = models_path / "tfidf_vectorizer.joblib"
    compat_vectorizer_file = models_path / "vectorizer.joblib"
    metadata_file = models_path / "metadata.json"

    joblib.dump(selected_model, model_file)
    joblib.dump(vectorizer, vectorizer_file)
    joblib.dump(vectorizer, compat_vectorizer_file)

    metadata: Dict[str, Any] = {
        "model_type": "LogisticRegression",
        "vectorizer": "TfidfVectorizer",
        "classes": ["legitimate", "phishing"],
        "random_state": random_state,
        "training_samples": len(train_recs),
        "validation_samples": len(val_recs),
        "test_samples": len(test_recs),
        "training_date": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "dataset_counts": {
            "total_raw": len(discovered_records),
            "exact_duplicates": len(duplicate_records),
            "unique_emails": len(unique_records),
            "legitimate": val_report["legitimate_count"],
            "phishing": val_report["phishing_count"],
        },
        "split_counts": {
            "train": train_counts,
            "validation": val_counts,
            "test": test_counts,
        },
        "vectorizer_config": {
            "lowercase": True,
            "ngram_range": [1, 2],
            "min_df": 2,
            "max_df": 0.95,
            "sublinear_tf": True,
            "vocabulary_size": vocab_size,
        },
        "model_configurations": {
            "model_a": {"class_weight": None, "max_iter": 1000, "random_state": random_state},
            "model_b": {"class_weight": "balanced", "max_iter": 1000, "random_state": random_state},
        },
        "validation_results": {
            "model_a": val_metrics_a,
            "model_b": val_metrics_b,
        },
        "selected_configuration": selected_name,
        "selection_rationale": selection_rationale,
        "test_results": test_metrics,
        "confusion_matrix": test_cm["metrics_breakdown"],
        "version": "1.0.0",
    }

    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nTrained model artifacts saved to: {models_path}")
    print(f"  - Model:             {model_file}")
    print(f"  - Vectorizer:        {vectorizer_file}")
    print(f"  - Metadata:          {metadata_file}")
    print(f"  - Confusion Matrix:  {cm_plot_file}")

    # 11. Save Manifests
    print(f"\nSaving processed dataset manifests to: {processed_data_dir}")
    manifest_paths = create_dataset_manifests(
        all_records=unique_records,
        train_records=train_recs,
        val_records=val_recs,
        test_records=test_recs,
        out_dir=processed_data_dir,
    )
    for name, p in manifest_paths.items():
        print(f"  - {name}: {p}")

    print("\nBaseline training pipeline successfully completed.")
    return metadata


if __name__ == "__main__":
    train_baseline()
