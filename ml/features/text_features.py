"""
Text Feature Extraction for Email Threat Analysis.

Extracts statistical, lexical, and semantic threat indicators from email text and subject.
Does not hard-code classifications based on single keywords.
"""

import re
import string
from typing import Any, Dict, List, Optional


# Curated keyword dictionaries for forensic threat scoring
URGENCY_KEYWORDS = [
    "urgent", "immediately", "immediate", "action required", "critical",
    "suspension", "suspend", "suspended", "terminated", "terminate",
    "within 24 hours", "within 48 hours", "expire", "expires", "expiring",
    "limited time", "act now", "warning", "final notice", "deadline",
    "attention required", "response required", "time-sensitive"
]

FINANCIAL_KEYWORDS = [
    "invoice", "payment", "bank", "wire", "transfer", "fund", "funds",
    "payroll", "crypto", "bitcoin", "btc", "wallet", "credit card",
    "billing", "receipt", "remittance", "statement", "beneficiary",
    "transaction", "direct deposit", "overdue", "swift", "reimbursement"
]

CREDENTIAL_KEYWORDS = [
    "password", "passcode", "login", "log in", "log-in", "signin",
    "sign in", "credential", "credentials", "verify", "verification",
    "security code", "2fa", "mfa", "reset", "authentication",
    "authenticate", "unlock", "passphrase", "validate account"
]

SUSPICIOUS_PHRASES = [
    "click here", "reset your password", "confirm your identity",
    "validate your account", "unauthorized access", "suspicious activity",
    "security alert", "update your account", "restore access",
    "account on hold", "reactivate", "unusual sign-in", "compromised"
]

CTA_PHRASES = [
    "click the link", "click on", "log in to", "update now",
    "download attachment", "open attachment", "follow the link",
    "sign in to", "complete form", "view document", "review document",
    "access your account", "verify now"
]


def _count_keyword_occurrences(text_lower: str, keywords: List[str]) -> int:
    """
    Count matches of keywords and phrases within lowercased text.
    Handles multi-word phrases and whole words safely.
    """
    total = 0
    for kw in keywords:
        if " " in kw or "-" in kw:
            # Phrase match
            total += text_lower.count(kw)
        else:
            # Whole word regex match
            matches = re.findall(rf"\b{re.escape(kw)}\b", text_lower)
            total += len(matches)
    return total


def extract_text_features(body_text: Optional[str] = "", subject: Optional[str] = "") -> Dict[str, Any]:
    """
    Extract comprehensive lexical and threat keyword features from email body and subject.
    Returns numeric features without hard-coding any threat verdict.
    """
    body = body_text or ""
    subj = subject or ""
    combined_text = f"{subj} {body}".strip()
    text_lower = combined_text.lower()

    # Length and counts
    email_length = len(body)
    subject_length = len(subj)
    words = re.findall(r"\b\w+\b", body)
    word_count = len(words)

    # Approximate sentence count (split on . ! ? followed by space or newline)
    sentences = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", body) if s.strip()]
    sentence_count = max(1, len(sentences)) if body.strip() else 0

    # Character distributions
    alpha_chars = [c for c in body if c.isalpha()]
    alpha_count = len(alpha_chars)
    uppercase_count = sum(1 for c in alpha_chars if c.isupper())
    uppercase_ratio = round(uppercase_count / max(1, alpha_count), 4) if alpha_count > 0 else 0.0

    digit_count = sum(1 for c in body if c.isdigit())
    digit_ratio = round(digit_count / max(1, email_length), 4) if email_length > 0 else 0.0

    punct_set = set(string.punctuation)
    punct_count = sum(1 for c in body if c in punct_set)
    punctuation_ratio = round(punct_count / max(1, email_length), 4) if email_length > 0 else 0.0

    exclamation_count = body.count("!") + subj.count("!")
    question_count = body.count("?") + subj.count("?")

    # Threat indicators
    urgency_word_count = _count_keyword_occurrences(text_lower, URGENCY_KEYWORDS)
    financial_word_count = _count_keyword_occurrences(text_lower, FINANCIAL_KEYWORDS)
    credential_word_count = _count_keyword_occurrences(text_lower, CREDENTIAL_KEYWORDS)
    suspicious_phrase_count = _count_keyword_occurrences(text_lower, SUSPICIOUS_PHRASES)
    cta_phrase_count = _count_keyword_occurrences(text_lower, CTA_PHRASES)

    return {
        "email_length": email_length,
        "subject_length": subject_length,
        "word_count": word_count,
        "sentence_count": sentence_count,
        "uppercase_ratio": uppercase_ratio,
        "digit_ratio": digit_ratio,
        "punctuation_ratio": punctuation_ratio,
        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "urgency_word_count": urgency_word_count,
        "financial_word_count": financial_word_count,
        "credential_word_count": credential_word_count,
        "suspicious_phrase_count": suspicious_phrase_count,
        "cta_phrase_count": cta_phrase_count,
    }
