"""
Central Feature Extraction Pipeline for Email Threat Detection.

Coordinates:
raw email -> email parser -> text preprocessing -> text features
-> URL features -> domain features -> header features -> structured JSON output
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

from ml.features.domain_features import extract_domain_features
from ml.features.header_features import extract_header_features
from ml.features.text_features import extract_text_features
from ml.features.url_features import extract_url_features
from ml.preprocessing.clean_email import parse_raw_email
from ml.preprocessing.text_preprocessing import clean_email_text


def extract_features(email_input: Union[str, Path, bytes]) -> Dict[str, Any]:
    """
    Execute full feature extraction pipeline on an email file path, raw bytes, or raw string.

    Returns a JSON-serializable structured dictionary containing:
    - metadata: parsed RFC headers & structure
    - cleaned_text: preprocessed email text
    - header_features: forensic header analysis
    - text_features: lexical & threat keyword metrics
    - url_features: static URL metrics (no network calls)
    - domain_features: multi-source domain properties
    - flattened_features: tabular numerical/categorical vector ready for ML models
    """
    # 1. Parse raw email safely
    parsed = parse_raw_email(email_input)

    # 2. Text preprocessing (safe HTML stripping, whitespace & unicode normalization)
    cleaned_text = clean_email_text(
        body_text=parsed.get("body_text", ""),
        body_html=parsed.get("body_html", ""),
        lowercase=False
    )

    # 3. Header features
    header_feat = extract_header_features(parsed)

    # 4. Text features
    text_feat = extract_text_features(
        body_text=cleaned_text,
        subject=parsed.get("subject", "")
    )

    # 5. URL features (statically without visiting, scanning body and headers)
    headers_text = " ".join([
        str(v) for v in parsed.get("list_headers", {}).values()
    ])
    url_feat = extract_url_features(
        text=parsed.get("body_text", ""),
        html=parsed.get("body_html", ""),
        headers_text=headers_text
    )

    # 6. Domain features
    domain_feat = extract_domain_features(
        from_header=parsed.get("from", ""),
        reply_to_header=parsed.get("reply_to", ""),
        message_id_header=parsed.get("message_id", ""),
        extracted_urls=url_feat.get("extracted_urls", [])
    )

    # 7. Build flattened feature vector for ML modeling
    flattened_features: Dict[str, Any] = {
        # Header features
        "from_reply_to_mismatch": header_feat["from_reply_to_mismatch"],
        "from_return_path_mismatch": header_feat["from_return_path_mismatch"],
        "sender_header_present": header_feat["sender_header_present"],
        "message_id_present": header_feat["message_id_present"],
        "received_count": header_feat["received_count"],
        "suspicious_routing_count": header_feat["suspicious_routing_count"],
        "authentication_headers_present": header_feat["authentication_headers_present"],
        "spf_result": header_feat["spf_result"],
        "dkim_result": header_feat["dkim_result"],
        "dmarc_result": header_feat["dmarc_result"],
        "x_spam_present": header_feat["x_spam_present"],
        "x_spam_is_spam": header_feat["x_spam_is_spam"],
        "x_spam_score": header_feat["x_spam_score"],
        # Text features
        "email_length": text_feat["email_length"],
        "subject_length": text_feat["subject_length"],
        "word_count": text_feat["word_count"],
        "sentence_count": text_feat["sentence_count"],
        "uppercase_ratio": text_feat["uppercase_ratio"],
        "digit_ratio": text_feat["digit_ratio"],
        "punctuation_ratio": text_feat["punctuation_ratio"],
        "exclamation_count": text_feat["exclamation_count"],
        "question_count": text_feat["question_count"],
        "urgency_word_count": text_feat["urgency_word_count"],
        "financial_word_count": text_feat["financial_word_count"],
        "credential_word_count": text_feat["credential_word_count"],
        "suspicious_phrase_count": text_feat["suspicious_phrase_count"],
        "cta_phrase_count": text_feat["cta_phrase_count"],
        # URL features
        "url_count": url_feat["url_count"],
        "unique_url_count": url_feat["unique_url_count"],
        "max_url_length": url_feat["max_url_length"],
        "avg_url_length": url_feat["avg_url_length"],
        "ip_address_url_count": url_feat["ip_address_url_count"],
        "https_url_count": url_feat["https_url_count"],
        "http_url_count": url_feat["http_url_count"],
        "suspicious_url_char_count": url_feat["suspicious_url_char_count"],
        "suspicious_url_keyword_count": url_feat["suspicious_url_keyword_count"],
        # Domain features
        "sender_domain_length": domain_feat["sender_domain_length"],
        "sender_subdomain_count": domain_feat["sender_subdomain_count"],
        "sender_domain_has_digits": domain_feat["sender_domain_has_digits"],
        "sender_domain_hyphen_count": domain_feat["sender_domain_hyphen_count"],
        "unique_url_domains_count": domain_feat["unique_url_domains_count"],
        "domain_count": domain_feat["domain_count"],
    }

    result: Dict[str, Any] = {
        "metadata": {
            "subject": parsed.get("subject", ""),
            "from": parsed.get("from", ""),
            "to": parsed.get("to", ""),
            "cc": parsed.get("cc", ""),
            "date": parsed.get("date", ""),
            "message_id": parsed.get("message_id", ""),
            "content_type": parsed.get("content_type", ""),
            "attachments_count": len(parsed.get("attachments", [])),
            "parsing_status": parsed.get("parsing_status", "unknown"),
        },
        "cleaned_text": cleaned_text,
        "header_features": header_feat,
        "text_features": text_feat,
        "url_features": url_feat,
        "domain_features": domain_feat,
        "flattened_features": flattened_features,
    }

    # Verify JSON serializability
    json.dumps(result)

    return result
