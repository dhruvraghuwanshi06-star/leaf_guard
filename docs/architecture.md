# LeafGuard — System Architecture Documentation

**System Title:** LeafGuard: Machine Learning based Crop Disease Detection & Treatment Advisory System  
**Classification:** Deep Learning / Convolutional Neural Network (CNN) based Computer Vision System  
**Scope:** Local Execution & Agricultural Diagnostic Advisory  

---

## 1. High-Level System Overview

LeafGuard is an end-to-end Machine Learning based application engineered to assist farmers and agronomists in diagnosing foliar crop diseases. The system accepts leaf images via web upload or direct mobile camera capture, processes the visual inputs through a deep Convolutional Neural Network (MobileNetV2 with transfer learning), classifies the disease state across 38 distinct plant-pathogen categories, and maps the diagnosis to an agronomic knowledge base delivering actionable symptoms, causes, chemical treatments, and organic prevention strategies.

```mermaid
flowchart TD
    User([Farmer / Agronomist]) -->|Upload or Camera Capture| WebUI[Bootstrap 5 Frontend]
    WebUI -->|HTTP POST /predict| FlaskApp[Flask Backend Application]
    FlaskApp -->|Image Stream| Validator[Validation & Security Guard]
    Validator -->|Orientation & Resizing| Preprocessor[Preprocessing Engine]
    Preprocessor -->|NumPy Tensor: 1x224x224x3| CNN[MobileNetV2 Deep CNN Model]
    CNN -->|Softmax Probability Distribution| Predictor[Inference Engine]
    Predictor -->|Check Threshold: tau >= 0.60| Gate{Confidence >= 60%?}
    Gate -->|No| Fallback[Low-Confidence Advisory Warning]
    Gate -->|Yes| KB[Agricultural Knowledge Base]
    KB -->|Query Class Name| Advisory[Treatment & Prevention Advisory]
    Predictor -->|Record Transaction| DB[(SQLite Database)]
    Advisory -->|HTML / JSON Payload| WebUI
    Fallback -->|HTML / JSON Payload| WebUI
```

---

## 2. Sequence Diagram (Inference Pipeline)

The sequence diagram below details the operational control and data lifecycle during a leaf analysis transaction.

```mermaid
sequenceDiagram
    autonumber
    actor U as User (Farmer / Browser)
    participant F as Flask Server (app.py)
    participant V as Image Validator & Preprocessor (preprocess.py)
    participant M as Inference Engine (predictor.py)
    participant CNN as MobileNetV2 Model (.keras)
    participant K as Disease Knowledge Base (disease_info.json)
    participant D as SQLite DB (leafguard.db)

    U->>F: POST /predict (Multipart Image)
    activate F
    F->>V: validate_image(file_bytes)
    activate V
    V-->>F: Image verified (PIL object)
    F->>V: preprocess_image(PIL object)
    V->>V: fix_orientation() via EXIF transpose
    V->>V: convert_to_rgb() (RGBA / L to RGB)
    V->>V: resize_image(224, 224)
    V->>V: MobileNetV2 preprocess_input() [-1, 1]
    V-->>F: Tensor [1, 224, 224, 3]
    deactivate V

    F->>M: predict(tensor)
    activate M
    alt Model Binary Present
        M->>CNN: forward_pass(tensor)
        CNN-->>M: Logits / Softmax probabilities (38 classes)
    else Model Missing (Demo Mode)
        M->>M: generate_mock_prediction()
    end
    M->>M: Extract Top-3 predictions & sort
    M->>M: Evaluate confidence against threshold (0.60)
    M-->>F: Prediction Result Dictionary
    deactivate M

    F->>K: Lookup disease information (class_name)
    activate K
    K-->>F: Agricultural profile (symptoms, causes, remedies)
    deactivate K

    F->>D: save_prediction(crop, disease, conf, thumbnail, top3)
    activate D
    D-->>F: Record ID confirmed
    deactivate D

    F-->>U: Render result.html (or return JSON response)
    deactivate F
```

---

## 3. Data Flow Diagram (DFD)

The data flow diagram depicts the transformation of unstructured visual inputs into structured diagnostic intelligence.

```mermaid
flowchart LR
    subgraph Data Sources
        ImgRaw[Raw Leaf Image File]
        ExifMeta[EXIF Tag Metadata]
    end

    subgraph Data Ingestion & Sanitization
        SecCheck[Security Validation & Extension Filter]
        OrientFix[EXIF Orientation Correction]
        ModeConv[Color Space Normalization: RGB]
        ScaleRes[Downsampling: Lanczos 224x224]
        NormPix[Scale Tensor: 0.0 to 1.0 (/ 255.0)]
    end

    subgraph Feature Extraction & Classification
        ConvBase[MobileNetV2 Inverted Residual Blocks]
        AvgPool[GlobalAveragePooling2D Layer]
        FC1[Dense Layer: 128 ReLU + Dropout 0.3]
        SoftmaxOut[Softmax Classification Layer: 38 Neurons]
    end

    subgraph Diagnostic Assembly & Persistence
        TopK[Rank Top-3 Candidate Diseases]
        ConfThresh{Confidence >= 60%}
        KBMap[(JSON Knowledge Base)]
        DBStore[(SQLite Database)]
        ClientView[Diagnostic Report Card]
    end

    ImgRaw --> SecCheck
    ExifMeta --> OrientFix
    SecCheck --> OrientFix --> ModeConv --> ScaleRes --> NormPix
    NormPix --> ConvBase --> AvgPool --> FC1 --> SoftmaxOut
    SoftmaxOut --> TopK --> ConfThresh
    ConfThresh -->|Confident| KBMap
    ConfThresh -->|Unsure| ClientView
    KBMap --> ClientView
    TopK --> DBStore
```

---

## 4. Architectural Components Detail

### 4.1 Flask Application Server (`app.py`)
- **Factory Architecture:** Initialized via `create_app()` with decoupled configuration via `config.py`.
- **Request Lifecycle:** Enforces payload constraint (`MAX_CONTENT_LENGTH = 8 MB`), sanitizes file names via `secure_filename`, and auto-cleans transient uploads older than 1 hour.
- **Dual-Mode Response:** Provides standard responsive HTML templating for web users, and auto-detects `Accept: application/json` headers to operate as a headless REST API for external integrations.

### 4.2 Image Preprocessing Subsystem (`utils/preprocess.py`)
- **EXIF Transposition:** Corrects smartphone sensor rotation (e.g., orientation tag 6) using `ImageOps.exif_transpose` to avoid spatial distortion during inference.
- **Channel Normalization:** Translates transparent RGBA or monochrome grayscale inputs to 3-channel RGB.
- **Normalization Consistency:** Employs the exact scaling formula matching model training:
  $$x_{\text{norm}} = \frac{x}{255.0} \quad \in [0.0, 1.0]$$
  Do NOT use `mobilenet_v2.preprocess_input`. Pixel values are scaled to $[0.0, 1.0]$ before adding the batch dimension $(1, 224, 224, 3)$.

### 4.3 Inference Engine (`utils/predictor.py`)
- **Singleton Lifecycle:** Encapsulates the loaded Keras model in memory, eliminating redundant disk I/O on repeated requests.
- **Low-Confidence Safeguard:** If the maximum class probability falls below the configurable threshold ($\tau = 0.60$), the system alerts the farmer that the result is inconclusive and advises retaking the photograph under proper lighting.
- **Graceful Demo Mode:** In the absence of model binary files, the engine launches in labeled Demo Mode, generating realistic diagnostic scenarios to facilitate frontend verification.

### 4.4 Agricultural Knowledge Base (`data/disease_info.json`)
- Comprehensive structured repository detailing all 38 supported crop-disease conditions.
- Adheres to Indian Council of Agricultural Research (ICAR) and university extension service guidelines.
- Provides tiered guidance: primary symptoms, fungal/bacterial causes, chemical fungicide/bactericide interventions, cultural prevention practices, and certified organic alternatives.

### 4.5 Persistence Layer (`utils/db.py`)
- Light-footprint local relational database utilizing SQLite3.
- Tracks prediction history, timestamps, crop species, disease entity, confidence metrics, thumbnail image references, and serialized top-3 probability vectors.

---

## 5. Neural Network Architecture

The diagnostic engine is built upon **MobileNetV2**, an architecture designed for high classification accuracy with low computational latency.

```
Input Tensor: (None, 224, 224, 3)
      │
      ▼
┌───────────────────────────────────────────────┐
│ MobileNetV2 Preprocessing Layer [-1, +1]      │
└───────────────────────────────────────────────┘
      │
      ▼
┌───────────────────────────────────────────────┐
│ MobileNetV2 Feature Extractor (ImageNet Init) │
│ - 53 Convolutional Layers                     │
│ - Inverted Residual Blocks & Linear Bottlenecks│
│ - Depthwise Separable Convolutions            │
└───────────────────────────────────────────────┘
      │
      ▼
┌───────────────────────────────────────────────┐
│ GlobalAveragePooling2D (Output: 1280 features)│
└───────────────────────────────────────────────┘
      │
      ▼
┌───────────────────────────────────────────────┐
│ Dense (128 units, Activation: ReLU)           │
└───────────────────────────────────────────────┘
      │
      ▼
┌───────────────────────────────────────────────┐
│ Dropout (Rate: 0.30 - Regularization)         │
└───────────────────────────────────────────────┘
      │
      ▼
┌───────────────────────────────────────────────┐
│ Dense (38 units, Activation: Softmax)         │
└───────────────────────────────────────────────┘
      │
      ▼
Output Tensor: (None, 38) Probability Distribution
```

---

## 6. Database Schema

The SQLite persistence model consists of the `predictions` entity:

```sql
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    crop TEXT NOT NULL,
    disease TEXT NOT NULL,
    confidence REAL NOT NULL,
    class_name TEXT NOT NULL,
    thumbnail_path TEXT,
    top3_json TEXT,
    demo_mode INTEGER DEFAULT 0
);
```

