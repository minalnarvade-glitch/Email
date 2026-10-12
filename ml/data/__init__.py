"""
Data module for AI-Powered Email Threat Detection.
"""

from ml.data.dataset import (
    CLASS_MAP,
    LABEL_TO_CLASS,
    create_dataset_manifests,
    detect_duplicates,
    discover_dataset,
    format_validation_report,
    get_split_class_counts,
    stratified_split,
    validate_dataset,
)

__all__ = [
    "CLASS_MAP",
    "LABEL_TO_CLASS",
    "discover_dataset",
    "validate_dataset",
    "format_validation_report",
    "detect_duplicates",
    "stratified_split",
    "get_split_class_counts",
    "create_dataset_manifests",
]
