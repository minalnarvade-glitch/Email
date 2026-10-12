"""
Confusion Matrix Analysis for Cybersecurity Threat Models.

Emphasizes critical classification outcomes:
- True Negatives (Legitimate correctly cleared)
- False Positives (Legitimate incorrectly flagged)
- False Negatives (Phishing incorrectly passed as legitimate - Highest Risk)
- True Positives (Phishing correctly blocked)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Union[str, Path],
    title: str = "Confusion Matrix",
) -> Optional[str]:
    """
    Render and save confusion matrix heatmap using matplotlib and seaborn.
    Guarantees no display window opens in headless/script environments.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=False,
            ax=ax,
            annot_kws={"size": 14, "weight": "bold"},
        )
        ax.set_title(title, fontsize=13, pad=12, weight="bold")
        ax.set_xlabel("Predicted Class", fontsize=11, labelpad=8)
        ax.set_ylabel("Actual Class", fontsize=11, labelpad=8)
        plt.tight_layout()

        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        return str(out_path)
    except Exception as e:
        print(f"Warning: Failed to render confusion matrix PNG: {e}")
        return None


def compute_confusion_matrix(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
    labels: Optional[List[int]] = None,
    class_names: Optional[List[str]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Compute structured confusion matrix and formatted diagnostic breakdown.
    Optionally saves a PNG visualization if save_path is provided.
    """
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    if len(y_true_arr) == 0:
        return {
            "matrix": [],
            "labels": labels or [],
            "class_names": class_names or ["legitimate", "phishing"],
            "summary": "No data provided to compute confusion matrix.",
            "metrics_breakdown": {},
            "plot_path": None,
        }

    if labels is None:
        labels = [0, 1]
    if class_names is None:
        class_names = ["Legitimate", "Phishing"]

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    cm_list = cm.tolist()

    breakdown: Dict[str, int] = {}
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        breakdown = {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        }
        table_str = (
            f"Confusion Matrix:\n"
            f"                 Predicted\n"
            f"                 Legit  Phishing\n"
            f"Actual Legit     {tn:<6} {fp:<8}\n"
            f"Actual Phishing  {fn:<6} {tp:<8}\n\n"
            f"Forensic Alert: {fn} False Negatives (Phishing passed as safe)."
        )
    else:
        table_str = f"Confusion Matrix:\n{cm}"

    plot_file = None
    if save_path is not None:
        plot_file = plot_confusion_matrix(
            cm=cm,
            class_names=class_names,
            save_path=save_path,
            title="Baseline Model Confusion Matrix",
        )

    return {
        "matrix": cm_list,
        "labels": labels,
        "class_names": class_names,
        "metrics_breakdown": breakdown,
        "formatted_table": table_str,
        "plot_path": plot_file,
    }
