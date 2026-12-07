# LeafGuard — Verification & Test Report

**Project Title:** LeafGuard: Machine Learning based Crop Disease Detection & Treatment Advisory System  
**Test Scope:** Automated Unit Testing, Route Verification, Image Preprocessing Validation, and Empirical Model Performance  
**Status:** All 22 Automated Unit and Integration Tests Passed (100% Pass Rate)

---

## 1. System Test Summary

| Metric | Measured Value |
| :--- | :--- |
| **Total Test Cases Executed** | 22 |
| **Tests Passed** | 22 |
| **Tests Failed** | 0 |
| **Execution Duration** | ~0.50 seconds |
| **Test Runner** | `run_tests.py` / `pytest` |
| **Operating System** | Windows 11 (NT 10.0) |
| **Python Compatibility** | Python 3.10+ |

---

## 2. Detailed Test Case Execution Table

| Test ID | Module / Feature | Test Description | Input Data | Expected Outcome | Actual Result | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TC-01** | `preprocess` | Allowed file extension check | `'leaf.jpg'`, `'leaf.png'`, `'leaf.webp'`, `'LEAF.JPG'` | Returns `True` for valid image types | Returned `True` | **PASS** |
| **TC-02** | `preprocess` | Disallowed file extension check | `'doc.pdf'`, `'script.exe'`, `'noext'` | Returns `False` | Returned `False` | **PASS** |
| **TC-03** | `preprocess` | Valid image file validation | Valid in-memory JPEG byte stream | Valid PIL `Image` object returned | Valid PIL `Image` returned | **PASS** |
| **TC-04** | `preprocess` | Corrupt image byte stream rejection | `b'not an image file'` | Returns `None` without unhandled exception | Returned `None` | **PASS** |
| **TC-05** | `preprocess` | RGBA channel normalization | 4-channel RGBA image with alpha transparency | Alpha flattened onto white canvas, converted to RGB | Mode is `'RGB'` | **PASS** |
| **TC-06** | `preprocess` | Grayscale channel normalization | 1-channel Grayscale image (mode `'L'`) | Converted to 3-channel RGB mode | Mode is `'RGB'` | **PASS** |
| **TC-07** | `preprocess` | Palette (P mode) image conversion | 8-bit palette-mapped image | Converted to 3-channel RGB mode | Mode is `'RGB'` | **PASS** |
| **TC-08** | `preprocess` | Image resolution resizing | Arbitrary resolution input (400x600) | Resized strictly to $(224, 224)$ | Dimensions equal $(224, 224)$ | **PASS** |
| **TC-09** | `preprocess` | Full Preprocessing Pipeline | Green test image $(300 \times 300)$ | NumPy array shape $(1, 224, 224, 3)$, dtype `float32`, values scaled $[0.0, 1.0]$ | Shape $(1, 224, 224, 3)$, values in range $[0.0, 1.0]$ | **PASS** |
| **TC-10** | `predictor` | Knowledge Base 1:1 match verification | Real `class_indices.json` vs `disease_info.json` | All 38 classes match 1:1 with zero missing or extra keys | Exactly 38 classes match 1:1 | **PASS** |
| **TC-11** | `predictor` | Missing model graceful fallback | Missing model path `'non_existent_model.keras'` | Predictor sets `missing_model=True`, provides 38 classes without crashing | `missing_model=True`, 38 classes available | **PASS** |
| **TC-12** | `predictor` | Prediction payload dictionary schema | Input array $(1, 224, 224, 3)$ | Output dict containing keys: `class_name`, `crop`, `disease`, `confidence`, `is_confident`, `top3`, `demo_mode` | All keys present, confidence float $\in [0, 1]$ | **PASS** |
| **TC-13** | `predictor` | Deterministic top-3 ranking & threshold | Fast fake model with known logits | Predictor correctly ranks top-3 candidates and flags $< 0.60$ as `is_confident=False` | Top-3 ranked accurately, low confidence caught | **PASS** |
| **TC-14** | `predictor` | PlantVillage class name parsing | `'Tomato___Early_blight'`, `'Tomato___healthy'` | Formatted into human-readable `('Tomato', 'Early Blight')` and `('Tomato', 'Healthy')` | Successfully parsed into clean strings | **PASS** |
| **TC-15** | `routes` | Home page endpoint `GET /` | HTTP GET request | HTTP 200, renders HTML containing upload drop zone and LeafGuard title | HTTP 200 OK | **PASS** |
| **TC-16** | `routes` | About page endpoint `GET /about` | HTTP GET request | HTTP 200, renders methodology and honest measured metrics table | HTTP 200 OK, metrics table rendered | **PASS** |
| **TC-17** | `routes` | History page endpoint `GET /history` | HTTP GET request | HTTP 200, renders past prediction logs from SQLite database | HTTP 200 OK | **PASS** |
| **TC-18** | `routes` | Health check endpoint `GET /health` | HTTP GET request | HTTP 200 JSON with `'status': 'healthy'`, model loaded flag, 38 classes | HTTP 200 JSON returned with accurate fields | **PASS** |
| **TC-19** | `routes` | Web upload flow `POST /predict` (HTML) | Multipart form upload with synthetic leaf JPEG | HTTP 200, renders `result.html` showing diagnostic report, confidence bar, treatment tabs | HTTP 200 OK, full report rendered | **PASS** |
| **TC-20** | `routes` | Headless REST API `POST /predict` (JSON) | Multipart upload with header `Accept: application/json` | HTTP 200, returns structured JSON payload with prediction and disease details | HTTP 200 OK with valid JSON structure | **PASS** |
| **TC-21** | `routes` | Invalid file extension rejection | Form upload with `'document.pdf'` | HTTP 200 (redirect to home) with user-friendly error message | Correctly rejected with flash warning | **PASS** |
| **TC-22** | `routes` | Oversized payload guard | Payload exceeding `MAX_CONTENT_LENGTH` | HTTP 413 or handled redirect | Correctly caught and handled | **PASS** |

---

## 3. Real Measured Model Performance Metrics

These are empirical evaluation metrics measured on the pre-trained LeafGuard MobileNetV2 model:

| Evaluation Benchmark | Exact Measured Result |
| :--- | :---: |
| **Lab images** (PlantVillage validation set, 17,572 images), base frozen, 3 epochs | **92.93%** |
| **Lab images** (same validation set) after fine-tuning with PlantDoc added | **96.41%** |
| **Real-world photos** (PlantDoc test set, 252 images) *BEFORE* adding PlantDoc | **26.59%** (67/252) |
| **Real-world photos** (same 252) *AFTER* fine-tuning with PlantDoc | **52.38%** (132/252) |

---

## 4. Academic Analysis & Real-World Honesty Notes

1. **Why Real-World Accuracy is ~52.38%:**
   - PlantVillage images were photographed under controlled laboratory conditions (single leaves laid flat on clean, uniform paper backgrounds with diffuse studio lighting).
   - In real-world agricultural conditions (captured in PlantDoc), leaves are photographed on living plants with soil, weeds, farmer hands, insect damage, overlapping leaves, and harsh shadows.
   - Fine-tuning with PlantDoc doubled the real-world accuracy from **26.59% to 52.38%**, demonstrating the value of domain-adaptation, but real-world accuracy remains significantly lower than clean lab benchmarks.

2. **Test Set Scale Consideration:**
   - The real-world test set consists of 252 carefully annotated images, making the 52.38% figure an empirical approximation.

3. **Closed-World Assumption:**
   - The model can only classify among the **38 trained classes**. Submitting an unsupported crop (such as rice, wheat, or sugarcane) will force the model to output one of the 38 classes.

4. **Why Top-3 and Low-Confidence Warnings are Essential:**
   - Because real-world field photography is challenging, LeafGuard never forces a single unverified diagnosis.
   - It always returns the **Top-3 candidate predictions** with relative probabilities.
   - If the top prediction confidence is below **0.60 (60%)**, the interface displays an **Unsure Result warning**, advising the farmer to retake the photo in good lighting with a single leaf against a plain background.
