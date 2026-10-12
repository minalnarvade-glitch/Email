"""
Dataset Discovery, Validation, Deduplication, and Stratified Splitting.

Implements strict forensic integrity:
- Discovers raw .eml emails from class directories (legitimate / phishing)
- Labels assigned strictly from parent directory structure, NEVER from filenames
- Detects exact byte-level duplicates using SHA-256 before train/test splitting
- Generates comprehensive dataset validation reports
- Produces reproducible stratified train/validation/test splits
- Generates processed dataset manifests without altering raw source data
"""

import csv
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.model_selection import train_test_split

from ml.preprocessing.clean_email import parse_raw_email


CLASS_MAP = {
    "legitimate": 0,
    "phishing": 1,
}

LABEL_TO_CLASS = {v: k for k, v in CLASS_MAP.items()}


def get_class_from_path(file_path: Path, base_data_dir: Path) -> Optional[Tuple[int, str]]:
    """
    Determine class label and name strictly from directory structure relative to base_data_dir.
    Never uses the filename to determine the label.
    """
    try:
        rel = file_path.relative_to(base_data_dir)
        parts = [p.lower() for p in rel.parts[:-1]]  # Exclude filename
    except ValueError:
        # If relative_to fails, inspect path parts directly
        parts = [p.lower() for p in file_path.parent.parts]

    for part in parts:
        if part in CLASS_MAP:
            return CLASS_MAP[part], part

    # Check immediate parent directory name
    parent_name = file_path.parent.name.lower()
    if parent_name in CLASS_MAP:
        return CLASS_MAP[parent_name], parent_name

    return None


def discover_dataset(data_dir: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Discover all .eml files in data_dir for each class (supporting nested subdirectories).
    
    Returns list of dicts:
    [
        {
            "file_path": ".../legitimate/000abc.eml",
            "label": 0,
            "class_name": "legitimate"
        },
        ...
    ]
    """
    base_dir = Path(data_dir).resolve()
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    records: List[Dict[str, Any]] = []

    for class_name, label in CLASS_MAP.items():
        class_dir = base_dir / class_name
        if not class_dir.is_dir():
            continue

        for eml_file in sorted(class_dir.rglob("*.eml")):
            if eml_file.is_file():
                # Double-check label from directory hierarchy
                class_info = get_class_from_path(eml_file, base_dir)
                assigned_label = class_info[0] if class_info else label
                assigned_name = class_info[1] if class_info else class_name

                records.append({
                    "file_path": str(eml_file),
                    "label": assigned_label,
                    "class_name": assigned_name,
                })

    return records


def compute_file_sha256(file_path: Union[str, Path]) -> str:
    """Compute SHA-256 hash of raw file bytes."""
    path = Path(file_path)
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def validate_dataset(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Validate all discovered email files and generate a detailed diagnostic report.
    Checks:
    - Missing files
    - Unreadable files
    - Empty files
    - Malformed emails
    - Duplicate raw email count
    """
    total_files = len(records)
    legitimate_count = 0
    phishing_count = 0
    missing_files: List[str] = []
    unreadable_files: List[str] = []
    empty_files: List[str] = []
    malformed_emails: List[str] = []
    duplicate_records: List[str] = []
    valid_records: List[Dict[str, Any]] = []

    seen_hashes: Dict[str, str] = {}

    for rec in records:
        fpath = Path(rec["file_path"])
        label = rec["label"]

        if label == 0:
            legitimate_count += 1
        elif label == 1:
            phishing_count += 1

        if not fpath.exists():
            missing_files.append(str(fpath))
            continue

        try:
            raw_bytes = fpath.read_bytes()
        except Exception:
            unreadable_files.append(str(fpath))
            continue

        if len(raw_bytes.strip()) == 0:
            empty_files.append(str(fpath))
            continue

        # Check duplicate via SHA-256
        file_hash = hashlib.sha256(raw_bytes).hexdigest()
        rec["sha256"] = file_hash

        if file_hash in seen_hashes:
            duplicate_records.append(str(fpath))
        else:
            seen_hashes[file_hash] = str(fpath)

        # Validate email parsing
        try:
            parsed = parse_raw_email(fpath)
            if parsed.get("parsing_status") == "error":
                malformed_emails.append(str(fpath))
            else:
                valid_records.append(rec)
        except Exception:
            malformed_emails.append(str(fpath))

    report = {
        "total_files": total_files,
        "legitimate_count": legitimate_count,
        "phishing_count": phishing_count,
        "missing_count": len(missing_files),
        "unreadable_count": len(unreadable_files),
        "empty_count": len(empty_files),
        "malformed_count": len(malformed_emails),
        "duplicate_count": len(duplicate_records),
        "valid_count": len(valid_records),
        "missing_files": missing_files,
        "unreadable_files": unreadable_files,
        "empty_files": empty_files,
        "malformed_files": malformed_emails,
        "duplicate_files": duplicate_records,
    }

    return report


def format_validation_report(report: Dict[str, Any]) -> str:
    """Format validation summary report into clean human-readable text."""
    lines = [
        "Dataset Summary",
        "---------------",
        f"Legitimate: {report.get('legitimate_count', 0)}",
        f"Phishing:   {report.get('phishing_count', 0)}",
        f"Total:      {report.get('total_files', 0)}",
        "",
        "Validation Status",
        "-----------------",
        f"Valid emails:     {report.get('valid_count', 0)}",
        f"Missing files:    {report.get('missing_count', 0)}",
        f"Unreadable files: {report.get('unreadable_count', 0)}",
        f"Empty files:      {report.get('empty_count', 0)}",
        f"Malformed emails: {report.get('malformed_count', 0)}",
        f"Exact duplicates: {report.get('duplicate_count', 0)}",
    ]
    return "\n".join(lines)


def detect_duplicates(
    records: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Detect exact duplicate emails using SHA-256 cryptographic hashes of raw file content.
    Deduplication occurs BEFORE train/validation/test split.
    
    Returns:
    - unique_records: list of first-seen unique email records
    - duplicate_records: list of identified duplicate email records
    """
    seen_hashes: Dict[str, str] = {}
    unique_records: List[Dict[str, Any]] = []
    duplicate_records: List[Dict[str, Any]] = []

    for rec in records:
        fpath = Path(rec["file_path"])
        if not fpath.is_file():
            continue

        sha256 = rec.get("sha256")
        if not sha256:
            sha256 = compute_file_sha256(fpath)
            rec["sha256"] = sha256

        if sha256 in seen_hashes:
            duplicate_records.append(rec)
        else:
            seen_hashes[sha256] = str(fpath)
            unique_records.append(rec)

    return unique_records, duplicate_records


def stratified_split(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Perform a reproducible stratified train/validation/test split.
    Maintains class proportions across splits.
    
    Returns (train_records, val_records, test_records).
    """
    if not (0.99 <= train_ratio + val_ratio + test_ratio <= 1.01):
        raise ValueError("train_ratio, val_ratio, and test_ratio must sum to 1.0")

    labels = [r["label"] for r in records]

    # First split: Train vs (Val + Test)
    temp_ratio = val_ratio + test_ratio
    train_recs, temp_recs, train_labels, temp_labels = train_test_split(
        records,
        labels,
        test_size=temp_ratio,
        random_state=random_state,
        stratify=labels,
    )

    # Second split: Val vs Test
    test_share_of_temp = test_ratio / temp_ratio
    val_recs, test_recs = train_test_split(
        temp_recs,
        test_size=test_share_of_temp,
        random_state=random_state,
        stratify=temp_labels,
    )

    # Tag records with split assignment
    for r in train_recs:
        r["split"] = "train"
    for r in val_recs:
        r["split"] = "validation"
    for r in test_recs:
        r["split"] = "test"

    return train_recs, val_recs, test_recs


def get_split_class_counts(records: List[Dict[str, Any]]) -> Dict[str, int]:
    """Count legitimate and phishing samples in a record list."""
    counts = {"legitimate": 0, "phishing": 0, "total": len(records)}
    for r in records:
        if r["label"] == 0:
            counts["legitimate"] += 1
        elif r["label"] == 1:
            counts["phishing"] += 1
    return counts


def create_dataset_manifests(
    all_records: List[Dict[str, Any]],
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    out_dir: Union[str, Path] = "ml/data/processed",
) -> Dict[str, Path]:
    """
    Save processed dataset manifests as CSV files:
    - dataset_manifest.csv
    - train_manifest.csv
    - validation_manifest.csv
    - test_manifest.csv
    
    Columns: file_path, label, class_name, sha256, split
    """
    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    fieldnames = ["file_path", "label", "class_name", "sha256", "split"]

    def write_csv(filename: str, recs: List[Dict[str, Any]]) -> Path:
        filepath = output_path / filename
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for r in recs:
                # Ensure sha256 is present
                if "sha256" not in r:
                    r["sha256"] = compute_file_sha256(r["file_path"])
                writer.writerow(r)
        return filepath

    manifest_files = {
        "dataset_manifest": write_csv("dataset_manifest.csv", all_records),
        "train_manifest": write_csv("train_manifest.csv", train_records),
        "validation_manifest": write_csv("validation_manifest.csv", val_records),
        "test_manifest": write_csv("test_manifest.csv", test_records),
    }

    return manifest_files
