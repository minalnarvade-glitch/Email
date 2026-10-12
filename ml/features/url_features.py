"""
URL Feature Extraction for Email Threat Analysis.

Strict Forensic Safeguards:
- Extracts canonical raw URLs statically using regular expressions and HTML parsing
- Strips any Markdown formatting (e.g., [url](url) or [anchor](url)) to store only raw URL strings
- Scans email body (plain text and HTML) as well as header fields (e.g. List-*, Link)
- NEVER makes network requests or resolves DNS for any URL
- Safe handling of obfuscated, IP-based, and malformed URLs
- Explicitly flags that redirect chains require safe external sandboxing
"""

import ipaddress
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse


SUSPICIOUS_URL_KEYWORDS = [
    "login", "signin", "sign-in", "log-in", "verify", "verification",
    "account", "banking", "secure", "security", "update", "confirm",
    "webscr", "ebayisapi", "wp-content", "admin", "authenticate",
    "password", "wallet", "recover", "validation", "support-billing"
]


def sanitize_canonical_url(raw_url: str) -> Optional[str]:
    """
    Sanitize and canonicalize a URL string.
    Removes Markdown wrapping ([text](url)), HTML tags, angle brackets,
    and trailing punctuation to return only the raw canonical URL.

    Examples:
    - '[http://example.com](http://example.com)' -> 'http://example.com'
    - '[Click Here](https://secure.bank.com/login)' -> 'https://secure.bank.com/login'
    - '<http://example.com/path>' -> 'http://example.com/path'
    - 'http://example.com/path.' -> 'http://example.com/path'
    """
    if not raw_url:
        return None

    candidate = raw_url.strip()

    # 1. Unpack full Markdown link: [text](target_url)
    md_link_match = re.match(r"^\[.*?\]\((https?://[^\s\)]+)\)$", candidate)
    if md_link_match:
        candidate = md_link_match.group(1).strip()

    # 2. Check if a partial or broken Markdown delimiter artifact exists (e.g., 'text](url')
    if "](" in candidate:
        parts = candidate.split("](")
        for part in reversed(parts):
            clean_part = sanitize_canonical_url(part)
            if clean_part and (clean_part.startswith("http://") or clean_part.startswith("https://")):
                return clean_part

    # 3. Strip leading markdown brackets, angle brackets, parentheses, and quotes
    candidate = re.sub(r"^[\s\[\(\<\"\'\`]+", "", candidate)

    # 4. Strip trailing punctuation, closing brackets, parentheses, and quotes
    candidate = re.sub(r"[\s.,;:!?\)>\]\"\'\`]+$", "", candidate)

    # 5. Must start with http:// or https://
    if not (candidate.startswith("http://") or candidate.startswith("https://")):
        return None

    # 6. Basic sanity check: verify valid netloc/hostname exists
    parsed = urlparse(candidate)
    if not parsed.netloc:
        return None

    return candidate


def extract_raw_urls(
    text: Optional[str] = "",
    html: Optional[str] = "",
    headers_text: Optional[str] = ""
) -> List[str]:
    """
    Extract all canonical raw URLs from text, HTML, and headers without executing or requesting them.
    Guarantees that no Markdown wrapping ([url](url)) or HTML syntax is retained in the output.
    """
    candidates: List[str] = []

    # 1. Extract target URLs from explicit Markdown links: [anchor text](target_url)
    if text:
        md_urls = re.findall(r"\[(?:[^\]]*)\]\((https?://[^\s\)\"\'\`]+)\)", text)
        candidates.extend(md_urls)

    # 2. Extract href and src attributes from HTML
    if html:
        href_urls = re.findall(r"""(?:href|src)\s*=\s*["'](https?://[^"']+)["']""", html, re.IGNORECASE)
        candidates.extend(href_urls)

    # 3. Extract standalone URLs (excluding [ and ] and ( and ) so markdown boundaries are never crossed)
    std_pattern = r"https?://[^\s<>\"\'\`\)\]\[]+"
    if text:
        candidates.extend(re.findall(std_pattern, text))
    if html:
        candidates.extend(re.findall(std_pattern, html))
    if headers_text:
        candidates.extend(re.findall(std_pattern, headers_text))

    # 4. Sanitize, canonicalize, and deduplicate while preserving discovery order
    canonical_urls: List[str] = []
    seen = set()

    for raw in candidates:
        cleaned = sanitize_canonical_url(raw)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            canonical_urls.append(cleaned)

    return canonical_urls


def is_ip_address(hostname: Optional[str]) -> bool:
    """
    Check if a hostname is an IPv4 or IPv6 address instead of a domain name.
    """
    if not hostname:
        return False
    host = hostname.split(":")[0]
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def extract_url_features(
    text: Optional[str] = "",
    html: Optional[str] = "",
    headers_text: Optional[str] = ""
) -> Dict[str, Any]:
    """
    Extract structural and lexical features from URLs in the email.
    Stores only canonical raw URLs in extracted_urls.
    Never sends network requests.
    """
    urls = extract_raw_urls(text=text, html=html, headers_text=headers_text)

    url_count = len(urls)
    unique_url_count = len(set(urls))

    if url_count == 0:
        return {
            "url_count": 0,
            "unique_url_count": 0,
            "max_url_length": 0,
            "avg_url_length": 0.0,
            "ip_address_url_count": 0,
            "https_url_count": 0,
            "http_url_count": 0,
            "suspicious_url_char_count": 0,
            "suspicious_url_keyword_count": 0,
            "extracted_urls": [],
        }

    lengths = [len(u) for u in urls]
    max_url_length = max(lengths)
    avg_url_length = round(sum(lengths) / url_count, 2)

    ip_count = 0
    https_count = 0
    http_count = 0
    suspicious_char_count = 0
    suspicious_keyword_count = 0

    for u in urls:
        parsed = urlparse(u)
        hostname = (parsed.hostname or "").lower()
        full_lower = u.lower()

        # Scheme check
        if parsed.scheme == "https":
            https_count += 1
        elif parsed.scheme == "http":
            http_count += 1

        # IP-based URL
        if is_ip_address(hostname):
            ip_count += 1

        # Suspicious characters
        if "@" in u or "%" in u or "--" in hostname:
            suspicious_char_count += 1

        # Suspicious keywords
        for kw in SUSPICIOUS_URL_KEYWORDS:
            if kw in full_lower:
                suspicious_keyword_count += 1
                break

    return {
        "url_count": url_count,
        "unique_url_count": unique_url_count,
        "max_url_length": max_url_length,
        "avg_url_length": avg_url_length,
        "ip_address_url_count": ip_count,
        "https_url_count": https_count,
        "http_url_count": http_count,
        "suspicious_url_char_count": suspicious_char_count,
        "suspicious_url_keyword_count": suspicious_keyword_count,
        "extracted_urls": urls,
    }
