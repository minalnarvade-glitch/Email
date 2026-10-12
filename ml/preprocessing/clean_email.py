"""
Clean Email Preprocessor for RFC-compliant raw email messages (.eml / .txt).

Adheres strictly to forensic security standards:
- Uses Python standard email library
- Never executes attachments
- Never visits or resolves URLs
- Preserves raw email evidence for forensic audit
- Handles encoding variations, multipart messages, and malformed inputs gracefully
"""

import email
from email import policy
from email.message import EmailMessage
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


def read_raw_email_file(file_path: Union[str, Path]) -> bytes:
    """
    Read raw bytes from an email file (.eml or .txt).
    Preserves original byte content without modification.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Email file not found: {file_path}")
    with open(path, "rb") as f:
        return f.read()


def _decode_bytes(content: bytes, preferred_charset: Optional[str] = None) -> str:
    """
    Safely decode raw bytes with fallback encodings.
    """
    charsets_to_try = []
    if preferred_charset:
        charsets_to_try.append(preferred_charset)
    charsets_to_try.extend(["utf-8", "iso-8859-1", "windows-1252", "ascii"])

    for enc in charsets_to_try:
        try:
            return content.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue

    # Fallback with replacement characters to avoid crashing on malformed bytes
    return content.decode("utf-8", errors="replace")


def parse_raw_email(raw_input: Union[str, bytes, Path]) -> Dict[str, Any]:
    """
    Parse an RFC-style email message from a file path, bytes, or string.

    Returns a structured dictionary:
    {
        "from": "...",
        "to": "...",
        "cc": "...",
        "reply_to": "...",
        "subject": "...",
        "date": "...",
        "message_id": "...",
        "return_path": "...",
        "sender": "...",
        "delivered_to": "...",
        "received_headers": [...],
        "content_type": "...",
        "mime_version": "...",
        "authentication_results": "...",
        "dkim_signature": "...",
        "received_spf": "...",
        "x_spam_status": "...",
        "list_headers": {...},
        "attachments": [...],
        "body_text": "...",
        "body_html": "...",
        "raw_email": "...",
        "parsing_status": "success" | "warning" | "error"
    }
    """
    raw_bytes: bytes = b""
    raw_str: str = ""

    # 1. Determine input type and normalize to bytes and raw_str
    if isinstance(raw_input, (str, Path)) and os.path.exists(str(raw_input)):
        raw_bytes = read_raw_email_file(raw_input)
        raw_str = _decode_bytes(raw_bytes)
    elif isinstance(raw_input, bytes):
        raw_bytes = raw_input
        raw_str = _decode_bytes(raw_bytes)
    elif isinstance(raw_input, str):
        raw_str = raw_input
        raw_bytes = raw_input.encode("utf-8", errors="replace")
    else:
        # Fallback if given a path that doesn't exist
        raise FileNotFoundError(f"Input is neither an existing file path nor raw email bytes/string: {raw_input}")

    # 2. Parse using Python standard email library
    parsing_status = "success"
    try:
        msg = email.message_from_bytes(raw_bytes, policy=policy.default)
    except Exception:
        # Fallback to compat32 policy if default policy encounters issues
        try:
            msg = email.message_from_bytes(raw_bytes, policy=policy.compat32)
            parsing_status = "warning"
        except Exception as e:
            return {
                "from": "",
                "to": "",
                "cc": "",
                "reply_to": "",
                "subject": "",
                "date": "",
                "message_id": "",
                "return_path": "",
                "sender": "",
                "delivered_to": "",
                "received_headers": [],
                "content_type": "text/plain",
                "mime_version": "",
                "authentication_results": "",
                "dkim_signature": "",
                "received_spf": "",
                "x_spam_status": "",
                "list_headers": {},
                "attachments": [],
                "body_text": raw_str,
                "body_html": "",
                "raw_email": raw_str,
                "parsing_status": "error",
                "parsing_error": str(e),
            }

    # 3. Extract RFC Headers safely (never crash on missing headers)
    def get_header(hdr_name: str) -> str:
        val = msg.get(hdr_name)
        if val is None:
            return ""
        return str(val).strip()

    def get_all_headers(hdr_name: str) -> List[str]:
        headers = msg.get_all(hdr_name)
        if not headers:
            return []
        return [str(h).strip() for h in headers if h is not None]

    from_header = get_header("from")
    to_header = get_header("to")
    cc_header = get_header("cc")
    reply_to_header = get_header("reply-to")
    subject_header = get_header("subject")
    date_header = get_header("date")
    message_id_header = get_header("message-id")
    return_path_header = get_header("return-path")
    sender_header = get_header("sender")
    delivered_to_header = get_header("delivered-to")
    content_type_header = get_header("content-type") or msg.get_content_type()
    mime_version_header = get_header("mime-version")
    auth_results_header = get_header("authentication-results")
    dkim_sig_header = get_header("dkim-signature")
    received_spf_header = get_header("received-spf")
    x_spam_status_header = get_header("x-spam-status")

    received_headers = get_all_headers("received")

    # Extract all List-* headers
    list_headers: Dict[str, str] = {}
    for key, val in msg.items():
        if key.lower().startswith("list-"):
            list_headers[key] = str(val).strip()

    # 4. Extract Body and Attachment metadata
    body_text_parts: List[str] = []
    body_html_parts: List[str] = []
    attachments: List[Dict[str, Any]] = []

    if msg.is_multipart():
        for part in msg.walk():
            # Check content disposition for attachments
            content_disposition = part.get_content_disposition()
            filename = part.get_filename()

            if content_disposition == "attachment" or filename:
                # Security rule: Never execute attachments, only inspect metadata
                payload = part.get_payload(decode=True) or b""
                attachments.append({
                    "filename": filename or "unnamed_attachment",
                    "content_type": part.get_content_type(),
                    "size_bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest() if payload else "",
                })
                continue

            # Skip multipart container parts
            if part.is_multipart():
                continue

            ctype = part.get_content_type()
            charset = part.get_content_charset()

            try:
                payload_bytes = part.get_payload(decode=True)
            except Exception:
                payload_bytes = None

            if payload_bytes is not None:
                decoded_part = _decode_bytes(payload_bytes, charset)
            else:
                raw_payload = part.get_payload()
                decoded_part = str(raw_payload) if raw_payload is not None else ""

            if ctype == "text/plain":
                body_text_parts.append(decoded_part)
            elif ctype == "text/html":
                body_html_parts.append(decoded_part)
    else:
        # Non-multipart single message
        ctype = msg.get_content_type()
        charset = msg.get_content_charset()
        try:
            payload_bytes = msg.get_payload(decode=True)
        except Exception:
            payload_bytes = None

        if payload_bytes is not None:
            decoded_body = _decode_bytes(payload_bytes, charset)
        else:
            raw_payload = msg.get_payload()
            decoded_body = str(raw_payload) if raw_payload is not None else ""

        if ctype == "text/html":
            body_html_parts.append(decoded_body)
        else:
            body_text_parts.append(decoded_body)

    body_text = "\n".join(body_text_parts).strip()
    body_html = "\n".join(body_html_parts).strip()

    return {
        "from": from_header,
        "to": to_header,
        "cc": cc_header,
        "reply_to": reply_to_header,
        "subject": subject_header,
        "date": date_header,
        "message_id": message_id_header,
        "return_path": return_path_header,
        "sender": sender_header,
        "delivered_to": delivered_to_header,
        "received_headers": received_headers,
        "content_type": content_type_header,
        "mime_version": mime_version_header,
        "authentication_results": auth_results_header,
        "dkim_signature": dkim_sig_header,
        "received_spf": received_spf_header,
        "x_spam_status": x_spam_status_header,
        "list_headers": list_headers,
        "attachments": attachments,
        "body_text": body_text,
        "body_html": body_html,
        "raw_email": raw_str,
        "parsing_status": parsing_status,
    }
