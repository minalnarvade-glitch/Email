"""
Forensic Threat Explainability Engine.

Forensic Rule:
- Explanations for ML predictions are derived STRICTLY from actual model coefficients and TF-IDF weights.
- When no trained ML model exists, provides deterministic Rule/Feature Observations separately.
- Never fabricates explanations or reasons that did not mathematically contribute to the outcome.
- Clearly distinguishes Model-based evidence from Forensic/header observations.
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Union

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np

from ml.preprocessing.feature_extraction import extract_features
from ml.preprocessing.text_preprocessing import clean_email_text


def generate_rule_observations(features: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Generate factual forensic observations based strictly on extracted header, text, URL, and domain properties.
    Does not guess or assume unverified threat intent.
    """
    observations: List[Dict[str, str]] = []

    hf = features.get("header_features", {})
    tf = features.get("text_features", {})
    uf = features.get("url_features", {})
    df = features.get("domain_features", {})

    # 1. Routing & Infrastructure
    rc = hf.get("received_count", 0)
    observations.append({
        "category": "infrastructure_routing",
        "observation": f"Probable source infrastructure traversed {rc} relay hop(s) recorded in Received headers."
    })

    # 2. Envelope & Header alignment
    if hf.get("from_return_path_mismatch") == 1:
        f_dom = hf.get("from_domain", "")
        rp_dom = hf.get("return_path_domain", "")
        observations.append({
            "category": "header_alignment",
            "observation": f"Envelope alignment: From header domain ('{f_dom}') differs from Return-Path domain ('{rp_dom}')."
        })
    else:
        observations.append({
            "category": "header_alignment",
            "observation": "Envelope alignment: From header domain matches Return-Path domain."
        })

    if hf.get("from_reply_to_mismatch") == 1:
        observations.append({
            "category": "header_alignment",
            "observation": "Reply-To mismatch: Reply-To domain differs from From domain."
        })

    # 3. Authentication Verdicts
    spf = hf.get("spf_result", "unknown")
    dkim = hf.get("dkim_result", "unknown")
    dmarc = hf.get("dmarc_result", "unknown")

    observations.append({
        "category": "authentication",
        "observation": f"Authentication status recorded: SPF={spf}, DKIM={dkim}, DMARC={dmarc}."
    })

    # 4. Spam Filter Indicators
    if hf.get("x_spam_present") == 1:
        score = hf.get("x_spam_score")
        is_spam = hf.get("x_spam_is_spam")
        status_txt = "Spam" if is_spam == 1 else "Legitimate/Ham"
        observations.append({
            "category": "spam_scoring",
            "observation": f"Existing filter header (X-Spam-Status): score={score}, classified_as={status_txt}."
        })

    # 5. URL Indicators
    u_count = uf.get("url_count", 0)
    if u_count > 0:
        http_count = uf.get("http_url_count", 0)
        https_count = uf.get("https_url_count", 0)
        ip_count = uf.get("ip_address_url_count", 0)
        obs_msg = f"{u_count} URL(s) detected ({http_count} HTTP, {https_count} HTTPS)."
        if ip_count > 0:
            obs_msg += f" Alert: {ip_count} URL(s) use raw IP addresses rather than domain hostnames."
        observations.append({
            "category": "url_analysis",
            "observation": obs_msg
        })
    else:
        observations.append({
            "category": "url_analysis",
            "observation": "No URLs detected in email body or headers."
        })

    # 6. Lexical Threats
    urgency = tf.get("urgency_word_count", 0)
    financial = tf.get("financial_word_count", 0)
    cred = tf.get("credential_word_count", 0)

    if urgency > 0 or financial > 0 or cred > 0:
        observations.append({
            "category": "lexical_signals",
            "observation": (
                f"Keyword detection: {urgency} urgency term(s), "
                f"{financial} financial term(s), {cred} credential term(s)."
            )
        })
    else:
        observations.append({
            "category": "lexical_signals",
            "observation": "No urgency, credential harvesting, or financial coercion keywords identified."
        })

    return observations


def explain_ml_prediction(
    model: Any,
    vectorizer: Any,
    text: str,
    top_n: int = 5
) -> Dict[str, Any]:
    """
    Explain Logistic Regression prediction using exact model coefficients and input TF-IDF weights.
    Only reports features that genuinely exist in the fitted vocabulary and appear in the input text.
    Score = tfidf_weight * model_coefficient
    """
    X_vec = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()

    # Get non-zero feature indices for this sample
    non_zero_indices = X_vec.nonzero()[1]
    intercept = float(model.intercept_[0]) if hasattr(model, "intercept_") else 0.0

    if len(non_zero_indices) == 0:
        return {
            "top_phishing_contributors": [],
            "top_legitimate_contributors": [],
            "baseline_intercept": round(intercept, 4),
            "summary": "No TF-IDF vocabulary features present in input text.",
        }

    coef = model.coef_[0]

    contributions = []
    for idx in non_zero_indices:
        token = str(feature_names[idx])
        weight = float(X_vec[0, idx])
        c = float(coef[idx])
        score = weight * c
        contributions.append({
            "token": token,
            "tfidf_weight": round(weight, 4),
            "coefficient": round(c, 4),
            "contribution": round(score, 4),
        })

    # Sort positive contributions (toward phishing, positive coefficient * weight)
    sorted_phish = sorted(
        [item for item in contributions if item["contribution"] > 0],
        key=lambda x: x["contribution"],
        reverse=True,
    )

    # Sort negative contributions (toward legitimate, negative coefficient * weight)
    sorted_legit = sorted(
        [item for item in contributions if item["contribution"] < 0],
        key=lambda x: x["contribution"],
    )

    top_phish = sorted_phish[:top_n]
    top_legit = sorted_legit[:top_n]

    # Generate readable summary
    summary_lines = []
    if top_phish:
        summary_lines.append("Top features contributing toward phishing:")
        for item in top_phish:
            summary_lines.append(f"  - '{item['token']}' (weight: {item['tfidf_weight']}, coef: {item['coefficient']})")
    if top_legit:
        summary_lines.append("Top features contributing toward legitimate:")
        for item in top_legit:
            summary_lines.append(f"  - '{item['token']}' (weight: {item['tfidf_weight']}, coef: {item['coefficient']})")

    return {
        "top_phishing_contributors": top_phish,
        "top_legitimate_contributors": top_legit,
        "baseline_intercept": round(intercept, 4),
        "summary": "\n".join(summary_lines),
    }


def explain_email(
    email_input: Union[str, Path, bytes],
    model_dir: str = "ml/models/baseline"
) -> Dict[str, Any]:
    """
    Generate complete explainability report.
    Separates rule/feature observations from ML explanations.
    """
    features = extract_features(email_input)
    rule_obs = generate_rule_observations(features)

    # Check for trained ML model
    m_dir = Path(model_dir)
    model_file = m_dir / "model.joblib"
    vectorizer_file = m_dir / "tfidf_vectorizer.joblib"
    if not vectorizer_file.is_file():
        vectorizer_file = m_dir / "vectorizer.joblib"

    if not (model_file.is_file() and vectorizer_file.is_file()):
        return {
            "stage": "single_email_feature_extraction",
            "ml_model_status": "model_not_trained",
            "rule_observations": rule_obs,
            "forensic_header_observations": rule_obs,
            "ml_prediction_explanation": None,
            "model_based_evidence": None,
            "note": "ML model explanations will be derived from coefficients once a real labeled dataset is trained.",
        }

    # Load artifacts and compute real explanation
    model = joblib.load(model_file)
    vectorizer = joblib.load(vectorizer_file)

    subj = features.get("metadata", {}).get("subject", "") or ""
    from_hdr = features.get("metadata", {}).get("from", "") or ""
    reply_to = features.get("header_features", {}).get("reply_to_domain", "") or ""
    body = features.get("cleaned_text", "") or ""
    full_text = " ".join([p.strip() for p in [subj, from_hdr, reply_to, body] if p.strip()]).lower()

    ml_exp = explain_ml_prediction(model, vectorizer, full_text)

    return {
        "stage": "trained_model_inference",
        "ml_model_status": "active",
        "rule_observations": rule_obs,
        "forensic_header_observations": rule_obs,
        "ml_prediction_explanation": ml_exp,
        "model_based_evidence": ml_exp,
    }


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "ml/data/raw/test/email_0001.eml"
    exp = explain_email(target)
    print("Explainability Report:")
    print(json.dumps(exp, indent=2, default=str))
