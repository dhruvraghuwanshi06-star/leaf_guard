"""
LeafGuard Model & Preprocessing Verification Script
Loads leafguard_model.keras with tf.keras.models.load_model(..., compile=False)
and verifies inference using the exact 6-step preprocessing pipeline.

Usage:
    python check_model.py                  # runs inference on a synthetic test leaf
    python check_model.py path/to/leaf.jpg  # runs inference on a real photo
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# Default paths relative to this script
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "model" / "leafguard_model.keras"
INDICES_PATH = SCRIPT_DIR / "model" / "class_indices.json"

# Target input dimensions
IMAGE_SIZE = (224, 224)


def preprocess_image(image_input) -> np.ndarray:
    """
    Exact preprocessing pipeline matching training:
    1. Open the image with Pillow (if path or bytes)
    2. ImageOps.exif_transpose (correct smartphone photo rotation)
    3. Convert to RGB (handles RGBA, grayscale, etc.)
    4. Resize to 224x224
    5. Convert to float32 and divide by 255.0 (normalize to [0.0, 1.0])
    6. Add batch dimension -> shape (1, 224, 224, 3)

    NOTE: Do NOT use mobilenet_v2.preprocess_input.
    """
    if isinstance(image_input, (str, Path)):
        img = Image.open(image_input)
    elif isinstance(image_input, Image.Image):
        img = image_input
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    # 2. Fix orientation based on camera EXIF tags
    img = ImageOps.exif_transpose(img)

    # 3. Convert to 3-channel RGB
    img = img.convert("RGB")

    # 4. Resize to model input resolution
    img = img.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)

    # 5. Convert to float32 and divide by 255.0 (scale to [0, 1])
    img_array = np.array(img, dtype=np.float32) / 255.0

    # 6. Add batch dimension -> (1, 224, 224, 3)
    img_tensor = np.expand_dims(img_array, axis=0)

    return img_tensor


def load_model_and_classes(model_path: Path, indices_path: Path):
    """Load model with compile=False and class indices dictionary."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    if not indices_path.exists():
        raise FileNotFoundError(f"Class indices file not found at: {indices_path}")

    # Load class index mapping
    with open(indices_path, "r", encoding="utf-8") as f:
        raw_indices = json.load(f)
        # Convert keys to int indices
        class_map = {int(k): v for k, v in raw_indices.items()}

    print(f"Loaded {len(class_map)} classes from {indices_path.name}")

    try:
        import tensorflow as tf
        print(f"Loading Keras model from {model_path.name} (TensorFlow {tf.__version__})...")
        model = tf.keras.models.load_model(str(model_path), compile=False)
        print("Model loaded successfully!")
        return model, class_map
    except ImportError:
        print("Notice: TensorFlow is not installed in this Python environment.")
        print("Please install TensorFlow 2.15+ (or run in Python 3.10/3.11 with pip install -r requirements.txt)")
        return None, class_map


def main():
    parser = argparse.ArgumentParser(description="Check LeafGuard model and inference pipeline.")
    parser.add_argument("image_path", nargs="?", default=None, help="Optional path to a test leaf image.")
    args = parser.parse_args()

    print("=" * 60)
    print("  LeafGuard — Model & Preprocessing Verification")
    print("=" * 60)

    # Check image input
    if args.image_path:
        test_path = Path(args.image_path)
        if not test_path.exists():
            print(f"Error: Specified image file not found: {test_path}")
            sys.exit(1)
        print(f"Using provided image: {test_path}")
        tensor = preprocess_image(test_path)
    else:
        print("No image provided; generating a synthetic green test leaf image...")
        test_img = Image.new("RGB", (300, 300), color=(46, 125, 50))
        tensor = preprocess_image(test_img)

    print(f"Preprocessed tensor shape: {tensor.shape}, dtype: {tensor.dtype}")
    print(f"Tensor value range: min={tensor.min():.4f}, max={tensor.max():.4f} (expected: 0.0 to 1.0)")

    model, class_map = load_model_and_classes(MODEL_PATH, INDICES_PATH)

    if model is not None:
        preds = model.predict(tensor, verbose=0)[0]
        top3_indices = np.argsort(preds)[-3:][::-1]

        print("\nTop-3 Predictions:")
        print("-" * 60)
        for rank, idx in enumerate(top3_indices, start=1):
            class_name = class_map.get(idx, f"Class_{idx}")
            confidence = float(preds[idx])
            print(f"  {rank}. {class_name:<45} {confidence * 100:6.2f}%")
        print("-" * 60)
    else:
        print("\nModel file is present on disk, but TensorFlow is required to run inference.")
        print(f"Model file size: {MODEL_PATH.stat().st_size / (1024*1024):.2f} MB")

    print("\nVerification complete.")


if __name__ == "__main__":
    main()

