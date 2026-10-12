"""
Comprehensive Unit & Pipeline Tests for Email Threat Analysis.

Validates all Phase 14 criteria:
1. Valid raw email (.eml file)
2. .txt file containing raw email
3. Missing Subject
4. Missing From
5. Missing Reply-To
6. Multipart email
7. HTML email
8. Email containing URLs
9. Multiple Received headers
10. Malformed email
11. Empty body
12. Missing authentication headers
13. Attachment presence (safe metadata extraction without execution)
14. Insufficient data refusal in training
15. Predictor handling when model is not trained
16. Plain URLs extraction (raw strings only)
17. URLs inside HTML extraction (raw strings only)
18. URLs inside relevant headers extraction (raw strings only)
19. Markdown-wrapped URLs extraction (strips markdown, returns canonical raw strings)
20. Explainability rule observations
"""

import email
from email.message import EmailMessage
import os
from pathlib import Path
import sys
import unittest

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.explainability.explain_prediction import explain_email, generate_rule_observations
from ml.features.domain_features import extract_domain_features
from ml.features.header_features import extract_header_features
from ml.features.text_features import extract_text_features
from ml.features.url_features import extract_raw_urls, extract_url_features, sanitize_canonical_url
from ml.inference.predictor import predict_email
from ml.preprocessing.clean_email import parse_raw_email
from ml.preprocessing.feature_extraction import extract_features
from ml.preprocessing.text_preprocessing import clean_email_text
from ml.training.train_baseline import train_baseline


class TestEmailThreatPipeline(unittest.TestCase):

    def setUp(self):
        self.eml_path = Path("ml/data/raw/test/email_0001.eml")
        self.txt_path = Path("ml/data/raw/test/email_0001.txt")

    def test_01_valid_raw_email_eml(self):
        """Test parsing and feature extraction on valid .eml raw email file."""
        self.assertTrue(self.eml_path.is_file(), f"File missing: {self.eml_path}")
        features = extract_features(str(self.eml_path))

        meta = features["metadata"]
        self.assertEqual(meta["subject"], "Re: Optical analog computing?")
        self.assertIn("mad.scientist.com", meta["from"])
        self.assertEqual(meta["parsing_status"], "success")

        # Received headers check
        self.assertEqual(features["header_features"]["received_count"], 6)

    def test_02_valid_raw_email_txt(self):
        """Test that .txt raw email file is parsed equivalently to .eml file."""
        self.assertTrue(self.txt_path.is_file(), f"File missing: {self.txt_path}")
        eml_feat = extract_features(str(self.eml_path))
        txt_feat = extract_features(str(self.txt_path))

        self.assertEqual(eml_feat["metadata"]["subject"], txt_feat["metadata"]["subject"])
        self.assertEqual(eml_feat["metadata"]["from"], txt_feat["metadata"]["from"])
        self.assertEqual(
            eml_feat["flattened_features"]["received_count"],
            txt_feat["flattened_features"]["received_count"]
        )

    def test_03_missing_subject(self):
        """Test handling of email with missing Subject header."""
        raw = (
            "From: alice@company.com\r\n"
            "To: bob@company.com\r\n"
            "Date: Mon, 20 Jan 2026 10:00:00 +0000\r\n"
            "\r\n"
            "Hello, this is a plain message with no subject line."
        )
        parsed = parse_raw_email(raw)
        self.assertEqual(parsed["subject"], "")

        feat = extract_features(raw)
        self.assertEqual(feat["metadata"]["subject"], "")
        self.assertEqual(feat["text_features"]["subject_length"], 0)

    def test_04_missing_from(self):
        """Test handling of email with missing From header."""
        raw = (
            "To: victim@target.com\r\n"
            "Subject: Important Update\r\n"
            "\r\n"
            "Notice of policy update."
        )
        parsed = parse_raw_email(raw)
        self.assertEqual(parsed["from"], "")

        feat = extract_features(raw)
        self.assertEqual(feat["domain_features"]["sender_domain"], "")
        self.assertEqual(feat["header_features"]["from_domain"], "")

    def test_05_missing_reply_to(self):
        """Test handling of email with missing Reply-To header."""
        raw = (
            "From: sender@trusted.org\r\n"
            "To: receiver@trusted.org\r\n"
            "Subject: Meeting Notes\r\n"
            "\r\n"
            "Here are the meeting notes from yesterday."
        )
        parsed = parse_raw_email(raw)
        self.assertEqual(parsed["reply_to"], "")

        hf = extract_header_features(parsed)
        self.assertEqual(hf["reply_to_domain"], "")
        self.assertEqual(hf["from_reply_to_mismatch"], 0)

    def test_06_multipart_email(self):
        """Test parsing of multipart email containing both plain text and HTML."""
        msg = EmailMessage()
        msg["From"] = "newsletter@source.com"
        msg["To"] = "subscriber@domain.com"
        msg["Subject"] = "Weekly Digest"
        msg.set_content("Plain text body version.")
        msg.add_alternative("<p>HTML <b>rich text</b> version.</p>", subtype="html")

        raw_bytes = msg.as_bytes()
        parsed = parse_raw_email(raw_bytes)

        self.assertIn("Plain text body version.", parsed["body_text"])
        self.assertIn("<p>HTML <b>rich text</b> version.</p>", parsed["body_html"])

        feat = extract_features(raw_bytes)
        self.assertIn("Plain text body version.", feat["cleaned_text"])

    def test_07_html_email(self):
        """Test HTML body text extraction, script removal, and entity decoding."""
        raw = (
            "From: notify@service.com\r\n"
            "To: user@service.com\r\n"
            "Subject: Notification\r\n"
            "Content-Type: text/html; charset=utf-8\r\n"
            "\r\n"
            "<html><body>"
            "<script>alert('malicious script');</script>"
            "<h1>Welcome &amp; Support</h1>"
            "<p>Click <a href='https://secure.service.com/login'>here</a> to login.</p>"
            "</body></html>"
        )
        parsed = parse_raw_email(raw)
        cleaned = clean_email_text(body_text=parsed["body_text"], body_html=parsed["body_html"])

        # Script contents must be cleanly stripped
        self.assertNotIn("alert('malicious script')", cleaned)
        # HTML entities unescaped
        self.assertIn("Welcome & Support", cleaned)
        self.assertIn("login", cleaned)

    def test_08_email_containing_urls(self):
        """Test extraction of URLs (HTTP, HTTPS, and IP-based) without making network requests."""
        text = (
            "Visit our site at https://secure.bank.com/login now.\n"
            "Also check http://192.168.1.100/admin for router access.\n"
            "Documentation at http://portal.org/docs."
        )
        uf = extract_url_features(text=text)

        self.assertEqual(uf["url_count"], 3)
        self.assertEqual(uf["https_url_count"], 1)
        self.assertEqual(uf["http_url_count"], 2)
        self.assertEqual(uf["ip_address_url_count"], 1)
        self.assertGreaterEqual(uf["suspicious_url_keyword_count"], 1)

    def test_09_multiple_received_headers(self):
        """Test extraction and count of multiple Received hops."""
        raw = (
            "Received: from mx1.upstream.net by mx.dest.net with ESMTP; Mon, 01 Jan 2026 00:00:01\r\n"
            "Received: from relay.corp.net by mx1.upstream.net with ESMTP; Mon, 01 Jan 2026 00:00:02\r\n"
            "Received: from mail.internal.net by relay.corp.net with SMTP; Mon, 01 Jan 2026 00:00:03\r\n"
            "From: sender@corp.net\r\n"
            "To: target@dest.net\r\n"
            "Subject: Routing Test\r\n"
            "\r\n"
            "Relay test body."
        )
        parsed = parse_raw_email(raw)
        self.assertEqual(len(parsed["received_headers"]), 3)

        hf = extract_header_features(parsed)
        self.assertEqual(hf["received_count"], 3)

    def test_10_malformed_email(self):
        """Test parser resilience against malformed headers and corrupted data."""
        malformed = (
            b"\xff\xfe\x00\x00Random Garbage Data Without RFC Structure\r\n"
            b"Header-Without-Value:\r\n"
            b":Value-Without-Header\r\n"
        )
        parsed = parse_raw_email(malformed)
        self.assertIn("parsing_status", parsed)
        # Must not raise exceptions
        feat = extract_features(malformed)
        self.assertIsInstance(feat, dict)

    def test_11_empty_body(self):
        """Test handling of email with headers but zero body content."""
        raw = (
            "From: admin@org.com\r\n"
            "To: staff@org.com\r\n"
            "Subject: No Body Test\r\n"
            "\r\n"
        )
        feat = extract_features(raw)
        self.assertEqual(feat["text_features"]["email_length"], 0)
        self.assertEqual(feat["text_features"]["word_count"], 0)
        self.assertEqual(feat["cleaned_text"], "")

    def test_12_missing_authentication_headers(self):
        """Test that missing SPF, DKIM, DMARC returns 'unknown' and does NOT assume fail."""
        raw = (
            "From: friend@domain.com\r\n"
            "To: buddy@domain.com\r\n"
            "Subject: Quick Chat\r\n"
            "\r\n"
            "Hey, let's catch up later today."
        )
        parsed = parse_raw_email(raw)
        hf = extract_header_features(parsed)

        self.assertEqual(hf["authentication_headers_present"], 0)
        self.assertEqual(hf["spf_result"], "unknown")
        self.assertEqual(hf["dkim_result"], "unknown")
        self.assertEqual(hf["dmarc_result"], "unknown")

    def test_13_attachment_presence_safe_metadata(self):
        """Test attachment detection extracts metadata without executing payload."""
        msg = EmailMessage()
        msg["From"] = "billing@vendor.com"
        msg["To"] = "accounting@client.com"
        msg["Subject"] = "Invoice Attached"
        msg.set_content("Please find attached your invoice.")

        # Attach simulated binary data (never executed)
        fake_attachment_bytes = b"%PDF-1.4 simulated pdf invoice content"
        msg.add_attachment(
            fake_attachment_bytes,
            maintype="application",
            subtype="pdf",
            filename="invoice_2026.pdf"
        )

        raw_bytes = msg.as_bytes()
        parsed = parse_raw_email(raw_bytes)

        self.assertEqual(len(parsed["attachments"]), 1)
        att = parsed["attachments"][0]
        self.assertEqual(att["filename"], "invoice_2026.pdf")
        self.assertEqual(att["content_type"], "application/pdf")
        self.assertEqual(att["size_bytes"], len(fake_attachment_bytes))
        self.assertTrue(len(att["sha256"]) == 64)

    def test_14_train_baseline_insufficient_data(self):
        """Test that train_baseline refuses to train and creates no model files when data is insufficient."""
        insufficient_dir = Path("tests/fixtures/insufficient_data")
        insufficient_dir.mkdir(parents=True, exist_ok=True)
        insufficient_models = Path("tests/fixtures/insufficient_models")

        result = train_baseline(raw_data_dir=str(insufficient_dir), models_dir=str(insufficient_models), force=False)
        self.assertIsNone(result)

        model_file = insufficient_models / "model.joblib"
        self.assertFalse(model_file.exists(), "Model file should not exist when training is skipped!")

    def test_15_predictor_model_not_trained(self):
        """Test that predictor returns 'model_not_trained' when no model exists."""
        no_model_dir = "tests/fixtures/no_model"
        result = predict_email(str(self.eml_path), model_dir=no_model_dir)
        self.assertEqual(result["status"], "model_not_trained")
        self.assertIsNone(result["classification"])
        self.assertIsNone(result["probability"])
        self.assertIn("features", result)

    def test_16_explainability_rules(self):
        """Test that explainability returns factual observations without fabricating ML reasons."""
        no_model_dir = "tests/fixtures/no_model"
        exp = explain_email(str(self.eml_path), model_dir=no_model_dir)
        self.assertEqual(exp["ml_model_status"], "model_not_trained")
        self.assertIsNone(exp["ml_prediction_explanation"])
        self.assertIsInstance(exp["rule_observations"], list)
        self.assertGreater(len(exp["rule_observations"]), 0)

    # --- Specific URL Extraction Modality Tests ---

    def test_17_plain_urls(self):
        """Test extraction of standalone plain URLs returns raw strings only."""
        body = (
            "Please review the update at http://example.com/advisory/2026\n"
            "Our homepage is https://www.example.org/."
        )
        uf = extract_url_features(text=body)
        urls = uf["extracted_urls"]

        self.assertIn("http://example.com/advisory/2026", urls)
        self.assertIn("https://www.example.org/", urls)
        for u in urls:
            self.assertFalse(u.startswith("[") or u.startswith("(") or u.startswith("<"))
            self.assertFalse(u.endswith("]") or u.endswith(")") or u.endswith(">"))
            self.assertNotIn("](", u)

    def test_18_urls_inside_html(self):
        """Test extraction of URLs inside HTML tags returns raw canonical URLs only."""
        html_content = (
            "<div>"
            "<a href='https://secure.service.com/login?redirect=true'>Click to Login</a>"
            "<img src='http://images.service.com/banner.png' alt='banner'>"
            "</div>"
        )
        uf = extract_url_features(html=html_content)
        urls = uf["extracted_urls"]

        self.assertEqual(len(urls), 2)
        self.assertIn("https://secure.service.com/login?redirect=true", urls)
        self.assertIn("http://images.service.com/banner.png", urls)
        for u in urls:
            self.assertTrue(u.startswith(("http://", "https://")))
            self.assertNotIn("href", u)
            self.assertNotIn("src", u)
            self.assertNotIn(">", u)

    def test_19_urls_inside_relevant_headers(self):
        """Test extraction of URLs inside relevant headers (e.g. List-*, Link)."""
        headers_str = (
            "<http://xent.com/mailman/listinfo/fork>, <mailto:fork-request@xent.com?subject=subscribe> "
            "<http://xent.com/pipermail/fork/>"
        )
        uf = extract_url_features(headers_text=headers_str)
        urls = uf["extracted_urls"]

        self.assertEqual(len(urls), 2)
        self.assertIn("http://xent.com/mailman/listinfo/fork", urls)
        self.assertIn("http://xent.com/pipermail/fork/", urls)
        for u in urls:
            self.assertFalse(u.startswith("<"))
            self.assertFalse(u.endswith(">"))
            self.assertFalse(u.endswith(","))

    def test_20_markdown_wrapped_urls(self):
        """Test extraction of Markdown-wrapped URLs removes all Markdown syntax and stores canonical raw URLs only."""
        text = (
            "Check this link: [http://xent.com/mailman/listinfo/fork](http://xent.com/mailman/listinfo/fork)\n"
            "Archive: [http://xent.com/pipermail/fork/](http://xent.com/pipermail/fork/)\n"
            "Action required: [Verify Account](https://auth.company.com/verify-identity)\n"
            "Auto-link: <http://reference.com/docs>\n"
        )
        uf = extract_url_features(text=text)
        urls = uf["extracted_urls"]

        expected_urls = [
            "http://xent.com/mailman/listinfo/fork",
            "http://xent.com/pipermail/fork/",
            "https://auth.company.com/verify-identity",
            "http://reference.com/docs",
        ]

        self.assertEqual(len(urls), len(expected_urls))
        for expected in expected_urls:
            self.assertIn(expected, urls)

        # Strictly verify zero Markdown artifacts exist in extracted_urls
        for u in urls:
            self.assertFalse(u.startswith("["), f"URL has leading bracket: {u}")
            self.assertFalse(u.endswith(")"), f"URL has trailing paren: {u}")
            self.assertNotIn("](", u, f"URL contains Markdown transition: {u}")
            self.assertTrue(u.startswith(("http://", "https://")), f"Invalid URL scheme: {u}")


if __name__ == "__main__":
    unittest.main()
