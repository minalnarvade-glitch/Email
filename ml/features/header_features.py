"""
Header Feature Extraction for Email Threat Analysis.

Forensic Rules:
- Evaluates From vs. Reply-To and From vs. Return-Path alignment
- Detects Sender and Message-ID presence
- Counts Received hops and inspects routing patterns
- Evaluates SPF, DKIM, and DMARC authentication verdicts
- If a security result is absent, returns 'unknown' (never assumes unknown == fail)
- Extracts SpamAssassin / X-Spam-Status metrics when available
"""

from email.utils import parseaddr
import re
from typing import Any, Dict, List, Optional


def extract_header_domain(address_str: Optional[str]) -> str:
    """
    Safely extract domain from an email address header.
    """
    if not address_str:
        return ""
    _, addr = parseaddr(address_str)
    if not addr and "@" in address_str:
        match = re.search(r"[\w\.-]+@([\w\.-]+\.\w+)", address_str)
        if match:
            return match.group(1).lower().strip()
    if "@" in addr:
        return addr.split("@")[-1].lower().strip()
    return ""


def parse_authentication_results(
    auth_results: str,
    received_spf: str,
    dkim_signature: str
) -> Dict[str, str]:
    """
    Parse authentication verdicts for SPF, DKIM, and DMARC.
    Returns 'pass', 'fail', 'softfail', 'neutral', 'none', or 'unknown'.
    Never assumes unknown == fail.
    """
    combined_auth = f"{auth_results} {received_spf}".lower()

    # 1. SPF parsing
    spf_result = "unknown"
    spf_match = re.search(r"\bspf=(pass|fail|softfail|neutral|none|temperror|permerror)\b", combined_auth)
    if spf_match:
        spf_result = spf_match.group(1)
    elif received_spf:
        # e.g., 'Received-SPF: pass (myhost.net: ...)'
        first_word_match = re.search(r"^\s*(pass|fail|softfail|neutral|none)\b", received_spf.lower())
        if first_word_match:
            spf_result = first_word_match.group(1)

    # 2. DKIM parsing
    dkim_result = "unknown"
    dkim_match = re.search(r"\bdkim=(pass|fail|neutral|none|temperror|permerror)\b", combined_auth)
    if dkim_match:
        dkim_result = dkim_match.group(1)
    elif dkim_signature.strip():
        # Signature is present on message, but verification was not recorded in received headers
        dkim_result = "signature_present"

    # 3. DMARC parsing
    dmarc_result = "unknown"
    dmarc_match = re.search(r"\bdmarc=(pass|fail|none|temperror|permerror)\b", combined_auth)
    if dmarc_match:
        dmarc_result = dmarc_match.group(1)

    return {
        "spf_result": spf_result,
        "dkim_result": dkim_result,
        "dmarc_result": dmarc_result,
    }


def parse_spam_status(x_spam_status: str) -> Dict[str, Any]:
    """
    Parse SpamAssassin X-Spam-Status header if present.
    Example: 'No, hits=-8.4 required=5.0 tests=...'
    """
    if not x_spam_status or not x_spam_status.strip():
        return {
            "x_spam_present": 0,
            "x_spam_is_spam": None,
            "x_spam_score": None,
            "x_spam_threshold": None,
        }

    status_lower = x_spam_status.lower()
    is_spam = None
    if status_lower.startswith("yes"):
        is_spam = 1
    elif status_lower.startswith("no"):
        is_spam = 0

    score = None
    threshold = None

    score_match = re.search(r"\b(?:hits|score)=(-?[\d\.]+)", status_lower)
    if score_match:
        try:
            score = float(score_match.group(1))
        except ValueError:
            pass

    req_match = re.search(r"\brequired=([\d\.]+)", status_lower)
    if req_match:
        try:
            threshold = float(req_match.group(1))
        except ValueError:
            pass

    return {
        "x_spam_present": 1,
        "x_spam_is_spam": is_spam,
        "x_spam_score": score,
        "x_spam_threshold": threshold,
    }


def extract_header_features(parsed_email: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract comprehensive forensic header features from a parsed email dictionary.
    """
    from_hdr = parsed_email.get("from", "")
    reply_to_hdr = parsed_email.get("reply_to", "")
    return_path_hdr = parsed_email.get("return_path", "")
    sender_hdr = parsed_email.get("sender", "")
    msg_id_hdr = parsed_email.get("message_id", "")
    received_headers = parsed_email.get("received_headers", [])

    from_domain = extract_header_domain(from_hdr)
    reply_to_domain = extract_header_domain(reply_to_hdr)
    return_path_domain = extract_header_domain(return_path_hdr)

    # 1. Domain relationship mismatches
    from_reply_to_mismatch = 0
    if reply_to_domain and from_domain:
        from_reply_to_mismatch = 1 if reply_to_domain != from_domain else 0

    from_return_path_mismatch = 0
    if return_path_domain and from_domain:
        from_return_path_mismatch = 1 if return_path_domain != from_domain else 0

    # 2. Presence checks
    sender_present = 1 if sender_hdr and sender_hdr.strip() else 0
    message_id_present = 1 if msg_id_hdr and msg_id_hdr.strip() else 0

    # 3. Routing hops
    received_count = len(received_headers)

    # Routing anomaly inspection: check for suspicious patterns such as missing relays or unusual hops
    suspicious_routing_count = 0
    for rcv in received_headers:
        rcv_lower = rcv.lower()
        # Flags hops that claim forged or non-routable interfaces inconsistently
        if "bad syntax" in rcv_lower or "unknown host" in rcv_lower:
            suspicious_routing_count += 1

    # 4. Authentication inspection
    auth_results = parsed_email.get("authentication_results", "")
    received_spf = parsed_email.get("received_spf", "")
    dkim_sig = parsed_email.get("dkim_signature", "")

    auth_verdicts = parse_authentication_results(auth_results, received_spf, dkim_sig)
    auth_present = 1 if (auth_results or received_spf or dkim_sig) else 0

    # 5. Spam status
    spam_info = parse_spam_status(parsed_email.get("x_spam_status", ""))

    return {
        "from_domain": from_domain,
        "reply_to_domain": reply_to_domain,
        "return_path_domain": return_path_domain,
        "from_reply_to_mismatch": from_reply_to_mismatch,
        "from_return_path_mismatch": from_return_path_mismatch,
        "sender_header_present": sender_present,
        "message_id_present": message_id_present,
        "received_count": received_count,
        "suspicious_routing_count": suspicious_routing_count,
        "authentication_headers_present": auth_present,
        "spf_result": auth_verdicts["spf_result"],
        "dkim_result": auth_verdicts["dkim_result"],
        "dmarc_result": auth_verdicts["dmarc_result"],
        "x_spam_present": spam_info["x_spam_present"],
        "x_spam_is_spam": spam_info["x_spam_is_spam"],
        "x_spam_score": spam_info["x_spam_score"],
    }
