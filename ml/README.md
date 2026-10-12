# AI-Powered Email Threat Detection: ML & Forensic Intelligence Module

## Overview

This module provides the machine learning and forensic feature extraction pipeline for the **AI-Powered Email Threat Detection, GeoLocation and Forensic Intelligence Platform**.

---

## 1. Current Stage: Single-Email Parsing & Feature Extraction

### Operational Capabilities:
- **Dual Format Support**: Safely ingests raw email files formatted as either `.eml` or `.txt`.
- **RFC Header Parsing**: Uses Python standard `email` package to parse RFC 2822/5322 headers:
  - `From`, `To`, `CC`, `Reply-To`, `Subject`, `Date`, `Message-ID`, `Return-Path`, `Sender`
  - Multi-hop `Received` headers for relay inspection
  - Authentication headers (`Authentication-Results`, `Received-SPF`, `DKIM-Signature`)
  - Spam filter metrics (`X-Spam-Status`)
  - Mailing list headers (`List-Unsubscribe`, `List-Subscribe`, `List-Archive`, etc.)
- **Defensive Preprocessing**:
  - Multipart MIME traversal (`text/plain`, `text/html`)
  - Safe HTML text extraction and entity unescaping with zero script execution
  - Unicode NFKC normalization and whitespace standardization
  - Preservation of forensic signals (case distribution, punctuation ratios, security vocabulary)
- **Static Multi-Dimensional Feature Extraction**:
  - `text_features.py`: Body length, subject length, uppercase ratio, digit ratio, punctuation ratio, urgency keywords, financial keywords, credential harvesting terms, CTA phrases.
  - `url_features.py`: Static URL extraction from text, HTML, and headers without making external network calls; checks for IP addresses, HTTPS vs. HTTP, and suspicious URL tokens.
  - `domain_features.py`: Structural domain metrics (length, subdomains, digits, hyphens, TLD) across sender, reply-to, message-id, and URLs without biased TLD assumptions.
  - `header_features.py`: Domain mismatch analysis (From vs. Reply-To, From vs. Return-Path), hop count, SPF/DKIM/DMARC verdicts (`unknown` if absent, never assuming `unknown = fail`).
- **Explainability**:
  - `explain_prediction.py`: Generates factual, deterministic rule and feature observations for the current stage.

---

## 2. Currently Not Available: Trained ML Classification

> [!IMPORTANT]
> **No Fake Models or Fabricated Predictions:**
> There is currently **only ONE raw email** available in the repository (`email_0001.eml`).
> - **We DO NOT train an ML model on one email.**
> - **We DO NOT fabricate training data.**
> - **We DO NOT generate fake accuracy, precision, recall, F1, or confusion matrix values.**
> - **We DO NOT hardcode fake probabilities (e.g. 0.97).**
>
> If `inference/predictor.py` is invoked before a real model is trained, it deterministically returns status `model_not_trained`.

---

## 3. Future Stage: Real Labeled Dataset to Production Model

When a labeled dataset is provided, the pipeline executes the following workflow:

```
Real Labeled Raw Emails
         │
         ▼
   clean_email.py (RFC Parser)
         │
         ▼
 text_preprocessing.py (Text Normalizer)
         │
         ▼
 Stratified Split (Train 70% / Val 15% / Test 15%)
         │
         ▼
 TfidfVectorizer (Fit ONLY on Train Partition - No Leakage)
         │
         ▼
 Logistic Regression (class_weight='balanced')
         │
         ▼
 evaluate.py (Evaluation on Unseen Test Partition)
   - Accuracy, Precision, Recall, F1
   - False Negative Rate (Critical Threat Metric)
   - Confusion Matrix (TN, FP, FN, TP)
         │
         ▼
 Artifact Persistence (model.joblib, vectorizer.joblib, metadata.json)
         │
         ▼
 explainability/explain_prediction.py
   - Feature explanations derived strictly from actual model coefficients
```

---

## 4. How to Add Real Training Data Later

To enable baseline model training, populate the following directories with labeled `.eml` or `.txt` files:

```
ml/data/raw/
├── legitimate/
│   ├── email_0001.eml
│   ├── email_0002.eml
│   └── ...
│
├── phishing/
│   ├── email_0001.eml
│   ├── email_0002.eml
│   └── ...
│
└── bec/
    ├── email_0001.eml
    └── ...
```

### Requirements for Training:
- Minimum **10 samples per class**
- Minimum **20 total samples** across classes
- Both legitimate and threat classes must be populated

---

## 5. Available Commands

### Test Single Email Pipeline
Run feature extraction and inspection on the test email:
```powershell
python ml/test_single_email.py
```
Or test a specific file (`.eml` or `.txt`):
```powershell
python ml/test_single_email.py ml/data/raw/test/email_0001.txt
```

### Run Model Training (Guarded)
Checks dataset sufficiency and trains only when adequate labeled samples exist:
```powershell
python ml/training/train_baseline.py
```

### Run Inference
Runs inference pipeline (returns `model_not_trained` if no model has been trained yet):
```powershell
python ml/inference/predictor.py ml/data/raw/test/email_0001.eml
```

### Run Explainability
Generates factual rule and feature observations:
```powershell
python ml/explainability/explain_prediction.py ml/data/raw/test/email_0001.eml
```

### Run Comprehensive Test Suite
Executes all 16 pipeline, parsing, security, and integrity unit tests:
```powershell
python -m unittest tests/ml/test_single_email_pipeline.py -v
```

---

## 6. Security Standards Adhered To

1. **Attachment Safety**: Attachments are never executed; only metadata (filename, content type, size, SHA-256 hash) is extracted.
2. **URL Isolation**: URLs are extracted statically using regular expressions and HTML parsing. No HTTP/DNS requests are ever issued.
3. **HTML Sanitization**: HTML is treated as untrusted data; scripts and styling tags are stripped.
4. **Deterministic Analysis**: Grounded strictly in observable header and text evidence.
5. **Attribution Guardrails**: Uses forensic terminology (`probable source infrastructure`, `estimated infrastructure location`, `attribution support`) rather than claiming exact attacker identity or location.
