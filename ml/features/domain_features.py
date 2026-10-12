"""
Domain Feature Extraction for Email Threat Analysis.

Analyzes domains extracted from email headers (From, Reply-To, Message-ID) and body URLs.
Computes structural metrics without biased heuristic labeling (e.g., does not assume unknown TLD = malicious).
"""

from email.utils import parseaddr
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse


def extract_email_address_domain(header_value: Optional[str]) -> str:
    """
    Extract clean domain from an RFC 2822 header (e.g., 'From', 'Reply-To', 'Sender').
    Handles 'Name <user@domain.com>' format.
    """
    if not header_value:
        return ""
    _, addr = parseaddr(header_value)
    if not addr and "@" in header_value:
        # Fallback regex if parseaddr fails on raw unquoted strings
        match = re.search(r"[\w\.-]+@([\w\.-]+\.\w+)", header_value)
        if match:
            return match.group(1).lower().strip()
    if "@" in addr:
        return addr.split("@")[-1].lower().strip()
    return ""


def extract_message_id_domain(message_id: Optional[str]) -> str:
    """
    Extract domain portion from a Message-ID header (e.g., '<12345@domain.com>').
    """
    if not message_id:
        return ""
    cleaned = message_id.strip("<> \t\r\n")
    if "@" in cleaned:
        return cleaned.split("@")[-1].lower().strip()
    return ""


def analyze_single_domain(domain: Optional[str]) -> Dict[str, Any]:
    """
    Compute structural metrics for a specific domain name.
    """
    if not domain:
        return {
            "domain": "",
            "domain_length": 0,
            "subdomain_count": 0,
            "has_digits": 0,
            "hyphen_count": 0,
            "tld": "",
        }

    clean_dom = domain.lower().strip(".")
    parts = clean_dom.split(".")
    tld = parts[-1] if len(parts) > 1 else ""

    # Subdomain count: for 'sub.example.com', parts are ['sub', 'example', 'com'], subdomains = 1
    subdomain_count = max(0, len(parts) - 2)
    has_digits = 1 if any(c.isdigit() for c in clean_dom) else 0
    hyphen_count = clean_dom.count("-")

    return {
        "domain": clean_dom,
        "domain_length": len(clean_dom),
        "subdomain_count": subdomain_count,
        "has_digits": has_digits,
        "hyphen_count": hyphen_count,
        "tld": tld,
    }


def extract_domain_features(
    from_header: Optional[str] = "",
    reply_to_header: Optional[str] = "",
    message_id_header: Optional[str] = "",
    extracted_urls: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Extract multi-source domain features from email headers and URLs.
    Does not automatically flag domains purely based on TLD.
    """
    sender_domain = extract_email_address_domain(from_header)
    reply_to_domain = extract_email_address_domain(reply_to_header)
    message_id_domain = extract_message_id_domain(message_id_header)

    sender_metrics = analyze_single_domain(sender_domain)

    # Extract URL domains
    url_domains: List[str] = []
    if extracted_urls:
        for u in extracted_urls:
            parsed = urlparse(u)
            host = (parsed.hostname or "").lower().strip()
            if host and host not in url_domains:
                url_domains.append(host)

    # Calculate overall unique domain count
    all_domains = set()
    if sender_domain:
        all_domains.add(sender_domain)
    if reply_to_domain:
        all_domains.add(reply_to_domain)
    if message_id_domain:
        all_domains.add(message_id_domain)
    all_domains.update(url_domains)

    return {
        "sender_domain": sender_domain,
        "reply_to_domain": reply_to_domain,
        "message_id_domain": message_id_domain,
        "sender_domain_length": sender_metrics["domain_length"],
        "sender_subdomain_count": sender_metrics["subdomain_count"],
        "sender_domain_has_digits": sender_metrics["has_digits"],
        "sender_domain_hyphen_count": sender_metrics["hyphen_count"],
        "sender_tld": sender_metrics["tld"],
        "url_domains": url_domains,
        "unique_url_domains_count": len(url_domains),
        "domain_count": len(all_domains),
    }
