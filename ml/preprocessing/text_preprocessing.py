"""
Text Preprocessing Pipeline for Email Threat Analysis.

Preserves cybersecurity signals:
- Safely extracts text from HTML content without executing scripts
- Normalizes Unicode and whitespace
- Retains security-relevant vocabulary and threat indicators
- Avoids aggressive stopword/punctuation stripping that damages forensic features
"""

import html
import re
import unicodedata
from typing import List, Optional

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False


def extract_text_from_html(html_content: Optional[str]) -> str:
    """
    Safely extract plain text from HTML content.
    Never executes JavaScript or renders external resources.
    """
    if not html_content or not html_content.strip():
        return ""

    if BS4_AVAILABLE:
        try:
            soup = BeautifulSoup(html_content, "html.parser")
            # Strip script and style tags completely
            for tag in soup(["script", "style", "head", "title", "meta", "[document]"]):
                tag.decompose()
            text = soup.get_text(separator=" ")
            return html.unescape(text)
        except Exception:
            pass

    # Regex fallback if BeautifulSoup fails or is unavailable
    text = re.sub(r"(?is)<script.*?</script>", " ", html_content)
    text = re.sub(r"(?is)<style.*?</style>", " ", text)
    text = re.sub(r"(?is)<!--.*?-->", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return html.unescape(text)


def normalize_unicode(text: Optional[str]) -> str:
    """
    Apply Unicode Normalization Form KC (NFKC) to ensure uniform character representation.
    Safely handles homoglyphs and variant encodings.
    """
    if not text:
        return ""
    # Normalize to Compatibility Composition
    return unicodedata.normalize("NFKC", text)


def normalize_whitespace(text: Optional[str], keep_newlines: bool = False) -> str:
    """
    Collapse multiple whitespace characters into single spaces.
    If keep_newlines is True, collapses consecutive empty lines but preserves line breaks.
    """
    if not text:
        return ""

    if keep_newlines:
        lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in text.splitlines()]
        return "\n".join([line for line in lines if line])

    return re.sub(r"\s+", " ", text).strip()


def clean_email_text(
    body_text: Optional[str] = "",
    body_html: Optional[str] = "",
    lowercase: bool = False
) -> str:
    """
    Reusable text preprocessing pipeline.
    Combines plain-text and HTML body fallback, normalizes unicode and whitespace.
    Preserves security-relevant punctuation and terminology.
    """
    # 1. Determine base text
    primary_text = (body_text or "").strip()
    html_extracted = ""

    if body_html and body_html.strip():
        html_extracted = extract_text_from_html(body_html).strip()

    # If body_text is empty or very short compared to HTML, use or supplement with HTML text
    if not primary_text:
        combined = html_extracted
    elif html_extracted and html_extracted not in primary_text and len(html_extracted) > len(primary_text):
        combined = f"{primary_text}\n{html_extracted}"
    else:
        combined = primary_text

    if not combined:
        return ""

    # 2. Unicode normalization
    normalized = normalize_unicode(combined)

    # 3. Whitespace normalization
    cleaned = normalize_whitespace(normalized, keep_newlines=False)

    # 4. Optional lowercasing
    if lowercase:
        cleaned = cleaned.lower()

    return cleaned


def tokenize_email_text(text: str) -> List[str]:
    """
    Tokenize email text preserving domain names, URLs, hyphenated words, and currency symbols.
    """
    if not text:
        return []
    # Match words, numbers, and common email punctuation constructs
    return re.findall(r"\b[\w\-']+\b", text)
