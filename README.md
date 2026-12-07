# 🌿 LeafGuard — Machine Learning based Crop Disease Detection & Treatment Advisory System

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Flask%203.0%2B-green.svg)](https://flask.palletsprojects.com/)
[![Deep Learning](https://img.shields.io/badge/ML%2FDL-TensorFlow%20%2F%20MobileNetV2-orange.svg)](https://www.tensorflow.org/)
[![Database](https://img.shields.io/badge/Database-SQLite3-lightgrey.svg)](https://www.sqlite.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Important Note:** LeafGuard is a **Machine Learning / Deep Learning based** computer vision system. It strictly uses peer-reviewed statistical learning, convolutional feature extraction, and agronomic extension knowledge.

---

## 📌 Project Overview

**LeafGuard** is an offline-capable, local web application engineered for farmers, agronomists, and agricultural researchers. Users can upload a digital photograph of a crop leaf or capture one live using a smartphone or laptop camera. 

A deep Convolutional Neural Network (**MobileNetV2 transfer learning**) analyzes the leaf morphology to diagnose diseases across **38 plant-pathogen categories** spanning 14 agricultural crops. If a disease is detected, LeafGuard generates a diagnostic report complete with confidence scores, top-3 differential diagnoses, visual symptoms, biological causes, chemical interventions, and organic prevention strategies.

---

## ✨ Key Features

- **Multi-Crop Coverage:** Classifies 38 distinct conditions across Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato.
- **MobileNetV2 Transfer Learning:** Lightweight CNN architecture (~14 MB) optimized for rapid inference on standard consumer laptop CPUs without dedicated GPUs.
- **Real-World Robustness:** Training merges lab-quality images (**PlantVillage**) with real-field photographic conditions (**PlantDoc**).
- **Graceful DEMO MODE:** If model files are not yet present, the system launches in an interactive DEMO MODE, enabling full UI testing and demonstration.
- **Low-Confidence Safeguard:** If prediction confidence drops below a threshold (default 60%), an inconclusive warning advises the user to retake the photo.
- **Agronomic Knowledge Base:** Farmer-friendly guidance based on ICAR and university extension services covering chemical, cultural, and organic treatments.
- **Prediction History:** Local SQLite database logs past scans with thumbnails and top-3 probabilities.
- **Dual Interface:** Full Bootstrap 5 responsive web UI and a headless REST API (`Accept: application/json`).

---

## 📸 Screenshots

| Upload & Camera Capture | Diagnostic Report & Treatment |
| :---: | :---: |
| *Placeholder: `docs/screenshots/home.png`* | *Placeholder: `docs/screenshots/result.png`* |

| Low-Confidence Warning | Prediction History |
| :---: | :---: |
| *Placeholder: `docs/screenshots/unsure.png`* | *Placeholder: `docs/screenshots/history.png`* |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    User([Farmer / Agronomist]) -->|Upload or Camera Capture| WebUI[Bootstrap 5 Frontend]
    WebUI -->|HTTP POST /predict| FlaskApp[Flask Application]
    FlaskApp -->|Image Stream| Preprocessor[Preprocessing & Orientation Engine]
    Preprocessor -->|Tensor 1x224x224x3| Model[MobileNetV2 Deep CNN]
    Model -->|Softmax Probability Distribution| Predictor[Inference Engine]
    Predictor -->|Confidence Check >= 60%| Gate{Confidence Filter}
    Gate -->|Yes| KB[Agricultural Knowledge Base]
    Gate -->|No| LowConf[Unsure Warning State]
    KB --> Advisory[Actionable Treatment Report]
    Advisory --> WebUI
    LowConf --> WebUI
    Predictor -->|Store Log| DB[(SQLite Database)]
```

---

## 📂 Project Directory Structure

```
leafguard/
├── app.py                      # Flask application factory, routes, and error handlers
├── config.py                   # Centralized configuration via environment variables
├── requirements.txt            # Python dependencies
├── check_model.py              # Model and preprocessing verification script
├── run_tests.py                # Standalone test runner for automated verification
├── README.md                   # Complete project documentation
├── .gitignore                  # Git ignore rules for virtualenv, uploads, .env, DB
├── .env.example                # Template for environment configuration
├── model/                      # Already contains pre-trained model files
│   ├── README.md               # Model file instructions
│   ├── leafguard_model.keras   # Pre-trained MobileNetV2 model binary (~9.8 MB)
│   └── class_indices.json      # Mapping of integer index to class name (38 classes)
├── data/
│   ├── disease_info.json       # ICAR/Extension knowledge base for all 38 classes
│   └── leafguard.db            # Auto-generated SQLite prediction history database
├── utils/
│   ├── __init__.py
│   ├── preprocess.py           # EXIF transposition, RGB conversion, 0..1 normalization
│   ├── predictor.py            # Singleton predictor, top-3 ranking, threshold filter
│   └── db.py                   # SQLite helper functions for prediction logging
├── static/
│   ├── css/
│   │   └── style.css           # Custom green agriculture theme styling
│   ├── js/
│   │   └── main.js             # Drag & drop, camera capture, preview, validation
│   └── uploads/                # Temporary image storage (auto-cleaned after 1 hr)
│       ├── .gitkeep
│       └── thumbs/             # History thumbnails (auto-cleaned)
├── templates/
│   ├── base.html               # Base layout, navbar, footer, demo mode banner
│   ├── index.html              # Upload page with drag-and-drop & live preview
│   ├── result.html             # Diagnostic report card with treatment tabs & print view
│   ├── history.html            # Past prediction logs with clear history option
│   ├── about.html              # Methodology, measured metrics table, and technical overview
│   └── 404.html                # Friendly custom 404 page
├── tests/
│   ├── __init__.py
│   ├── test_preprocess.py      # Unit tests for image processing pipeline
│   ├── test_predictor.py       # Unit tests for predictor, fake model, KB validation
│   └── test_routes.py          # Integration tests for Flask routes & JSON API
└── docs/
    ├── architecture.md         # Detailed system design, sequence & data-flow diagrams
    ├── viva_questions.md       # 35+ comprehensive viva questions with detailed answers
    └── test_report.md          # Automated test execution report & metrics table
```

---

## 📊 Real Measured Performance Metrics

The model incorporates empirical evaluations on both laboratory and real-field datasets:

| Evaluation Benchmark | Exact Measured Result |
| :--- | :---: |
| **Lab images** (PlantVillage validation set, 17,572 images), base frozen, 3 epochs | **92.93%** |
| **Lab images** (same validation set) after fine-tuning with PlantDoc added | **96.41%** |
| **Real-world photos** (PlantDoc test set, 252 images) *BEFORE* adding PlantDoc | **26.59%** (67/252) |
| **Real-world photos** (same 252) *AFTER* fine-tuning with PlantDoc | **52.38%** (132/252) |

### Academic & Real-World Honesty Notes
- **Field vs. Lab Domain Shift:** While the model achieves **96.41%** on clean laboratory images (single leaves laid flat on uniform neutral posterboards), real-world agricultural accuracy is approximately **52.38%**. Natural field images contain complex soil backgrounds, weeds, varying sunlight, harsh shadows, and multiple leaves.
- **Holdout Set Size:** The real-world test set consists of 252 annotated images, so the 52.38% figure is an empirical approximation.
- **Closed-World Assumption:** The model is strictly trained on 38 specific crop-pathology categories. Images of untrained crops (e.g. mango, wheat) will be matched to the closest learned class.
- **Mitigating Measures:** Because field photos can be ambiguous, LeafGuard always presents the **Top-3 alternative predictions** and displays a prominent **Unsure Result warning** whenever top confidence falls below 60%.

---

## 🔬 Model & Preprocessing Pipeline

The pre-trained model is loaded with `tf.keras.models.load_model(path, compile=False)`.

### Exact 6-Step Preprocessing:
1. Open image with Pillow
2. `ImageOps.exif_transpose` to correct smartphone camera orientation
3. Convert to 3-channel RGB (flattens RGBA transparency and grayscale)
4. Resize to $(224, 224)$ using LANCZOS resampling
5. Convert to `float32` and divide by $255.0$ (scales pixel values to $[0.0, 1.0]$)
6. Add batch dimension $\rightarrow$ tensor shape $(1, 224, 224, 3)$

*(Note: Do NOT use `mobilenet_v2.preprocess_input`; the network was trained with $[0, 1]$ rescaling).*

You can verify the model and preprocessing at any time with:
```bash
python check_model.py
```

---

## 🚀 Quick Start & Local Setup

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12 (Python 3.10+ recommended)
- `pip` package manager

### 2. Clone and Setup Environment
```bash
# Clone the repository
git clone <repository-url>
cd "mini project 2/leafguard"

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows (Command Prompt):
venv\Scripts\activate
# On Windows (PowerShell):
venv\Scripts\Activate.ps1
# On Linux / macOS:
source venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### 3. Launch the Application
```bash
python app.py
```
Open your browser and navigate to:
```
http://127.0.0.1:5000
```
> **Note:** If `model/leafguard_model.keras` is not yet placed, the app automatically starts in **🔶 DEMO MODE** with a visible top banner, allowing you to test all upload, validation, and history features immediately.

### 4. Enable Local Network Access (Testing on Mobile Phone)
To access the app from your smartphone connected to the same Wi-Fi router:
```bash
python app.py --host 0.0.0.0 --port 5000
```
Open `http://<your-computer-ip>:5000` on your mobile browser.
*(Note: Modern mobile browsers only permit camera sensor access over `localhost` or `https://`. Over plain HTTP on a local IP, use "Choose from Gallery" to upload captured photos).*

---

## 🧠 Pre-Trained Model & Verification

The trained MobileNetV2 model files are already included in the `model/` folder:
- `model/leafguard_model.keras` (~9.8 MB) — Deep CNN model with fine-tuned MobileNetV2 weights.
- `model/class_indices.json` — 38-class mapping index.

To quickly verify model loading and check inference before starting the web server, run:
```bash
python check_model.py
```
Or test with a specific photograph:
```bash
python check_model.py path/to/leaf_photo.jpg
```
```

---

## 🧪 Running Automated Tests

LeafGuard includes an automated unit and integration test suite:

```bash
# Run standalone test suite runner
python run_tests.py

# Alternatively, if pytest is installed:
pytest -v
```

All 18 test cases cover:
- Allowed file extensions & malicious byte rejection
- EXIF orientation transposition
- Alpha transparency flattening & grayscale conversion
- Image downsampling to $(224, 224)$
- MobileNetV2 $[-1, 1]$ tensor normalization
- Predictor singleton lifecycle & demo mode fallback
- Prediction payload schema & top-3 ranking
- HTTP status codes for all views (`/`, `/about`, `/history`, `/health`, 404)
- Multipart image file uploads & JSON API integration

---

## 🌐 Headless REST API Usage

LeafGuard natively functions as an API for external software or mobile apps. Simply send an HTTP request with `Accept: application/json`.

### Health Check Endpoint
```bash
curl -X GET http://127.0.0.1:5000/health
```
**Response:**
```json
{
  "status": "healthy",
  "demo_mode": false,
  "model_loaded": true,
  "num_classes": 38,
  "timestamp": "2026-11-08T08:55:18.184"
}
```

### Disease Diagnosis Endpoint
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Accept: application/json" \
  -F "file=@sample_leaf.jpg"
```
**Response:**
```json
{
  "image_url": "/static/uploads/7f8a1b2c3d4e.jpg",
  "prediction": {
    "class_name": "Tomato___Early_blight",
    "crop": "Tomato",
    "disease": "Early Blight",
    "confidence": 0.9421,
    "is_confident": true,
    "demo_mode": false,
    "top3": [
      {"class_name": "Tomato___Early_blight", "crop": "Tomato", "disease": "Early Blight", "confidence": 0.9421},
      {"class_name": "Tomato___Target_Spot", "crop": "Tomato", "disease": "Target Spot", "confidence": 0.0384},
      {"class_name": "Tomato___Septoria_leaf_spot", "crop": "Tomato", "disease": "Septoria Leaf Spot", "confidence": 0.0121}
    ]
  },
  "disease_info": {
    "crop": "Tomato",
    "disease": "Early Blight",
    "is_healthy": false,
    "severity": "Moderate",
    "symptoms": ["Dark brown spots with concentric target rings", "Yellow halo around lesions"],
    "causes": ["Fungus Alternaria solani", "Warm, humid weather with frequent rain"],
    "treatment": ["Apply chlorothalonil, mancozeb, or azoxystrobin fungicides"],
    "prevention": ["Crop rotation away from solanaceous plants", "Drip irrigation at soil level"],
    "organic_options": ["Copper fungicide sprays", "Bacillus subtilis biofungicides"]
  }
}
```

---

## 🌾 Supported Crops and Disease Classes (38 Classes)

1. **Apple:** Apple Scab, Black Rot, Cedar Apple Rust, Healthy
2. **Blueberry:** Healthy
3. **Cherry:** Powdery Mildew, Healthy
4. **Corn (Maize):** Cercospora Gray Leaf Spot, Common Rust, Northern Leaf Blight, Healthy
5. **Grape:** Black Rot, Esca (Black Measles), Leaf Blight (Isariopsis), Healthy
6. **Orange:** Huanglongbing (Citrus Greening)
7. **Peach:** Bacterial Spot, Healthy
8. **Bell Pepper:** Bacterial Spot, Healthy
9. **Potato:** Early Blight, Late Blight, Healthy
10. **Raspberry:** Healthy
11. **Soybean:** Healthy
12. **Squash:** Powdery Mildew
13. **Strawberry:** Leaf Scorch, Healthy
14. **Tomato:** Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Two-Spotted Spider Mites, Target Spot, Tomato Yellow Leaf Curl Virus (TYLCV), Tomato Mosaic Virus (ToMV), Healthy

---

## 📝 Assumptions

1. **Single Leaf Subject:** Input photographs should focus primarily on a single diseased or healthy leaf against a plain or natural background.
2. **Dominant Pathology:** The system assumes a single primary pathogen per leaf rather than simultaneous complex poly-microbial infections.
3. **Indicative Guidance:** Agronomic advice is intended as decision support. Users must consult local certified agricultural extension officers for high-severity or quarantine-grade outbreaks.
4. **Local Execution Scope:** Designed specifically for localhost execution and local farm network deployment; no external cloud infrastructure is required.

---

## ⚠️ System Limitations

- **Closed-World Classification:** The CNN can only classify among its 38 trained classes. Submitting images of unsupported plants (e.g., mango, rice) will yield an arbitrary top-scoring class, mitigated only by the confidence threshold.
- **Complex Field Clutter:** Heavy background clutter (soil, tools, multiple overlapping canopies) can lower prediction accuracy compared to clean, single-leaf photos.
- **Mobile Camera Constraints:** Mobile browsers restrict live camera hardware access to secure contexts (`https://` or `localhost`). Over a local Wi-Fi IP, users should use "Choose from Gallery".

---

## 🔮 Future Work

- **Cloud Deployment:** Containerization with Docker and deployment to cloud hosts with GPU inference endpoints.
- **Lesion Segmentation:** Integrating a segmentation network (e.g., U-Net) to calculate the exact percentage of infected leaf surface area.
- **Regional Multi-Language Support:** Translating diagnostic advisory tabs into Indian regional languages (Hindi, Marathi, Telugu, Kannada, Bengali).
- **Edge Model Quantization:** Converting model weights to 8-bit quantized TensorFlow Lite (`.tflite`) for completely offline smartphone apps.

---

## 📄 License & Acknowledgements

- **License:** MIT License
- **Dataset Credits:**
  - *PlantVillage Dataset:* Hughes, D., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv:1511.08060*.
  - *PlantDoc Dataset:* Singh, A. K., et al. (2020). PlantDoc: A Dataset for Collaborative Computer Vision Applications in Agriculture. *ACM CoNEXT*.
- **Pretrained Weights:** MobileNetV2 architecture developed by Google Inc., pre-trained on ImageNet.

