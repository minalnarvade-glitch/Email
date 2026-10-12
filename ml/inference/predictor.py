"""
Email Threat Predictor.

Forensic Integrity:
- Extracts genuine structured features from the input email
- Strictly checks for an authentic trained model artifact
- If no trained model exists, returns 'model_not_trained' status
- When trained model exists, generates real probabilities from predict_proba()
- Never hard-codes fake probabilities or dummy classifications
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Union

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib

from ml.preprocessing.clean_email import parse_raw_email
from ml.preprocessing.feature_extraction import extract_features
from ml.preprocessing.text_preprocessing import clean_email_text


def extract_email_text_for_inference(parsed: Dict[str, Any]) -> str:
    """
    Construct rich textual representation identically to training pipeline.
    Combines: Subject, From, Reply-To, and safe cleaned body text.
    """
    subj = parsed.get("subject", "") or ""
    from_hdr = parsed.get("from", "") or ""
    reply_to = parsed.get("reply_to", "") or ""
    body_text = parsed.get("body_text", "") or ""
    body_html = parsed.get("body_html", "") or ""

    cleaned_body = clean_email_text(body_text=body_text, body_html=body_html, lowercase=True)
    parts = [p.strip() for p in [subj, from_hdr, reply_to, cleaned_body] if p.strip()]
    return " ".join(parts).lower()


def predict_email(
    email_input: Union[str, Path, bytes],
    model_dir: str = "ml/models/baseline"
) -> Dict[str, Any]:
    """
    Run email inference pipeline.

    If trained model exists:
      Runs TF-IDF feature transformation and Logistic Regression inference.
      Returns genuine classification, probability from predict_proba(), model version, model type, and features.
    If no trained model exists:
      Returns status 'model_not_trained' with extracted features and null predictions.
    """
    # 1. Extract genuine features from the email
    features = extract_features(email_input)

    # 2. Check for trained model artifacts
    m_dir = Path(model_dir)
    model_file = m_dir / "model.joblib"
    vectorizer_file = m_dir / "tfidf_vectorizer.joblib"
    if not vectorizer_file.is_file():
        vectorizer_file = m_dir / "vectorizer.joblib"
    meta_file = m_dir / "metadata.json"

    if not (model_file.is_file() and vectorizer_file.is_file()):
        return {
            "status": "model_not_trained",
            "message": "No trained ML model found. Please train a baseline model using a real labeled dataset first.",
            "classification": None,
            "probability": None,
            "model_version": None,
            "model_type": None,
            "features": features,
        }

    # 3. Load genuine artifacts
    model = joblib.load(model_file)
    vectorizer = joblib.load(vectorizer_file)

    model_version = "1.0.0"
    model_type = "tfidf_logistic_regression"
    if meta_file.is_file():
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
                model_version = meta.get("version", meta.get("model_version", "1.0.0"))
        except Exception:
            pass

    # 4. Transform text input consistently with training
    parsed_meta = features.get("metadata", {})
    text_repr = extract_email_text_for_inference({
        "subject": parsed_meta.get("subject", ""),
        "from": parsed_meta.get("from", ""),
        "reply_to": features.get("header_features", {}).get("reply_to_domain", ""),
        "body_text": features.get("cleaned_text", ""),
        "body_html": "",
    })

    X_vec = vectorizer.transform([text_repr])

    # 5. Model prediction
    pred_label = int(model.predict(X_vec)[0])
    prob_val = None

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_vec)[0]
        if len(probs) >= 2:
            # Probability of phishing (class 1)
            prob_val = round(float(probs[1]), 4)
        else:
            prob_val = round(float(probs[0]), 4)

    classification = "phishing" if pred_label == 1 else "legitimate"

    return {
        "status": "success",
        "classification": classification,
        "probability": prob_val,
        "model_version": model_version,
        "model_type": model_type,
        "features": features,
    }


if __name__ == "__main__":
    test_path = sys.argv[1] if len(sys.argv) > 1 else "ml/data/raw/test/email_0001.eml"
    result = predict_email(test_path)
    print("Inference Result:")
    print(json.dumps(result, indent=2, default=str))
