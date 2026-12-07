"""
LeafGuard Predictor Module

Loads the pre-trained MobileNetV2 CNN model and provides inference capabilities.
Implements the Singleton pattern to load model weights and class definitions
once at application startup.

Features:
- Loads model using tf.keras.models.load_model(path, compile=False)
- Reads class definitions strictly from class_indices.json (never hardcoded)
- Computes top-3 predictions with confidence scores
- Flags predictions below the confidence threshold (default 0.60) as "Unsure"
- Startup validation ensuring exact 1:1 match between class_indices and disease_info
- Graceful missing-model handling providing actionable UI guidance
"""

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set

import numpy as np

logger = logging.getLogger(__name__)


def validate_knowledge_base_match(class_indices: Dict[int, str],
                                  disease_info: Dict[str, Any]) -> Tuple[bool, Set[str], Set[str]]:
    """
    Validate that every class in class_indices has an exact entry in disease_info,
    and that disease_info contains no unmatched classes.

    Args:
        class_indices: Dictionary of {index: class_name}
        disease_info: Dictionary from disease_info.json

    Returns:
        Tuple of (is_valid, missing_in_info, extra_in_info)
    """
    classes_in_indices = set(class_indices.values())
    classes_in_info = set(k for k in disease_info.keys() if k != "_disclaimer")

    missing_in_info = classes_in_indices - classes_in_info
    extra_in_info = classes_in_info - classes_in_indices

    is_valid = (len(missing_in_info) == 0 and len(extra_in_info) == 0)
    return is_valid, missing_in_info, extra_in_info


class LeafGuardPredictor:
    """
    Singleton inference engine for the LeafGuard CNN model.
    Loads model once and provides real-time top-3 disease diagnoses.
    """

    _instance: Optional['LeafGuardPredictor'] = None

    def __new__(cls, *args, **kwargs):
        """Ensure only one instance exists across the Flask application."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self,
                 model_path: Optional[str] = None,
                 class_indices_path: Optional[str] = None,
                 confidence_threshold: float = 0.60):
        """
        Initialize the predictor singleton.

        Args:
            model_path: Path to leafguard_model.keras
            class_indices_path: Path to class_indices.json
            confidence_threshold: Cutoff probability for confident diagnosis (default 0.60)
        """
        if self._initialized:
            return

        self.model_path = model_path
        self.class_indices_path = class_indices_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.class_indices: Dict[int, str] = {}
        self.model_loaded = False
        self.missing_model = False
        self.load_error_message: Optional[str] = None
        self.demo_mode = False
        self._initialized = True

        self._load_model_and_classes()

    def _load_model_and_classes(self) -> None:
        """
        Load class indices and the pre-trained Keras model.
        """
        model_file = Path(self.model_path) if self.model_path else None
        indices_file = Path(self.class_indices_path) if self.class_indices_path else None

        # 1. Load class definitions from class_indices.json
        if indices_file and indices_file.exists():
            try:
                with open(indices_file, "r", encoding="utf-8") as f:
                    raw_data = json.load(f)
                    self.class_indices = {int(k): v for k, v in raw_data.items()}
                logger.info(f"Loaded {len(self.class_indices)} class definitions from {indices_file.name}")
            except Exception as e:
                logger.error(f"Failed to read class indices from '{indices_file}': {e}")
                self.load_error_message = f"Error reading class_indices.json: {e}"
        else:
            logger.warning(f"Class indices file not found at '{indices_file}'.")
            self.load_error_message = f"Class indices file not found at: {indices_file}"

        # 2. Check if model file exists
        if model_file is None or not model_file.exists():
            self.missing_model = True
            self.model_loaded = False
            msg = f"Model file not found at '{self.model_path}'. Please place 'leafguard_model.keras' in 'model/' directory."
            logger.warning(msg)
            self.load_error_message = msg
            self.demo_mode = True
            return

        # 3. Load the Keras model with compile=False
        try:
            import tensorflow as tf
            logger.info(f"Loading Keras model from '{model_file}' with compile=False...")
            self.model = tf.keras.models.load_model(str(model_file), compile=False)
            self.model_loaded = True
            self.missing_model = False
            self.demo_mode = False
            logger.info("LeafGuard MobileNetV2 model loaded successfully!")
        except ImportError:
            logger.warning("TensorFlow not installed in current environment. Running in DEMO MODE fallback.")
            self.demo_mode = True
            self.load_error_message = "TensorFlow is not installed in the active environment. Running in Demo Mode."
        except Exception as e:
            logger.error(f"Error loading model from '{model_file}': {e}")
            self.model_loaded = False
            self.load_error_message = f"Failed to load model file: {e}"
            self.demo_mode = True

    def predict(self, img_tensor: np.ndarray) -> Dict[str, Any]:
        """
        Run inference on a preprocessed image tensor.

        Args:
            img_tensor: NumPy array of shape (1, 224, 224, 3), float32 in [0, 1].

        Returns:
            Dictionary containing prediction metadata, top-3 candidates, and confidence assessment.
        """
        if self.model_loaded and self.model is not None:
            return self._model_predict(img_tensor)

        # Fallback if model binary is missing or running in demo mode
        return self._demo_predict()

    def _model_predict(self, img_tensor: np.ndarray) -> Dict[str, Any]:
        """Execute real model forward pass."""
        try:
            raw_predictions = self.model.predict(img_tensor, verbose=0)
            probabilities = raw_predictions[0]

            # Sort indices by probability descending
            top3_idx = np.argsort(probabilities)[-3:][::-1]

            top3 = []
            for idx in top3_idx:
                class_key = self.class_indices.get(idx, f"Class_{idx}")
                crop, disease = self._parse_class_name(class_key)
                top3.append({
                    "class_name": class_key,
                    "crop": crop,
                    "disease": disease,
                    "confidence": float(probabilities[idx])
                })

            top_candidate = top3[0]
            top_confidence = top_candidate["confidence"]
            is_confident = (top_confidence >= self.confidence_threshold)

            return {
                "class_name": top_candidate["class_name"],
                "crop": top_candidate["crop"],
                "disease": top_candidate["disease"],
                "confidence": top_confidence,
                "is_confident": is_confident,
                "top3": top3,
                "model_loaded": True,
                "missing_model": False,
                "demo_mode": False
            }
        except Exception as e:
            logger.error(f"Prediction execution failed: {e}", exc_info=True)
            return self._error_payload(str(e))

    def _demo_predict(self) -> Dict[str, Any]:
        """Generate a structured simulated prediction when model binary is not loaded."""
        if not self.class_indices:
            # Fallback 38 standard names
            return self._error_payload("No class indices available.")

        # Pick a realistic sample class
        available_indices = list(self.class_indices.keys())
        chosen_idx = random.choice(available_indices)
        chosen_class = self.class_indices[chosen_idx]
        chosen_conf = round(random.uniform(0.70, 0.96), 4)

        other_indices = [i for i in available_indices if i != chosen_idx]
        random.shuffle(other_indices)
        rem = round(1.0 - chosen_conf, 4)
        c2 = round(rem * random.uniform(0.4, 0.7), 4)
        c3 = round(rem - c2, 4)

        top3 = []
        for cidx, conf in [(chosen_idx, chosen_conf),
                           (other_indices[0], c2),
                           (other_indices[1], c3)]:
            class_name = self.class_indices[cidx]
            crop, disease = self._parse_class_name(class_name)
            top3.append({
                "class_name": class_name,
                "crop": crop,
                "disease": disease,
                "confidence": conf
            })

        crop, disease = self._parse_class_name(chosen_class)
        return {
            "class_name": chosen_class,
            "crop": crop,
            "disease": disease,
            "confidence": chosen_conf,
            "is_confident": chosen_conf >= self.confidence_threshold,
            "top3": top3,
            "model_loaded": self.model_loaded,
            "missing_model": self.missing_model,
            "demo_mode": True
        }

    def _error_payload(self, message: str) -> Dict[str, Any]:
        """Generate structured error response."""
        return {
            "class_name": "Unknown",
            "crop": "Unknown",
            "disease": "Diagnosis Unavailable",
            "confidence": 0.0,
            "is_confident": False,
            "top3": [],
            "model_loaded": self.model_loaded,
            "missing_model": self.missing_model,
            "demo_mode": self.demo_mode,
            "error": message
        }

    @staticmethod
    def _parse_class_name(class_name: str) -> Tuple[str, str]:
        """
        Parse raw PlantVillage class key into human-readable crop and disease strings.

        Examples:
            "Tomato___Early_blight" -> ("Tomato", "Early Blight")
            "Tomato___Spider_mites Two-spotted_spider_mite" -> ("Tomato", "Two-Spotted Spider Mites")
            "Corn_(maize)___Common_rust_" -> ("Corn (Maize)", "Common Rust")
            "Pepper,_bell___Bacterial_spot" -> ("Bell Pepper", "Bacterial Spot")
        """
        if "___" in class_name:
            crop_part, disease_part = class_name.split("___", 1)
        else:
            crop_part, disease_part = class_name, "Unknown"

        # Format crop
        crop = crop_part.replace("_", " ").strip()
        if "Pepper, bell" in crop or "Pepper,bell" in crop:
            crop = "Bell Pepper"
        elif "Cherry (including sour)" in crop or "Cherry_(including_sour)" in crop:
            crop = "Cherry"
        elif "Corn (maize)" in crop or "Corn_(maize)" in crop:
            crop = "Corn (Maize)"
        else:
            crop = crop.title()

        # Format disease
        disease = disease_part.replace("_", " ").strip()
        if "Spider mites Two-spotted spider mite" in disease:
            disease = "Two-Spotted Spider Mites"
        elif "Cercospora leaf spot Gray leaf spot" in disease:
            disease = "Gray Leaf Spot"
        elif "Leaf blight (Isariopsis Leaf Spot)" in disease:
            disease = "Leaf Blight (Isariopsis)"
        elif "Esca (Black Measles)" in disease:
            disease = "Esca (Black Measles)"
        elif "Haunglongbing (Citrus greening)" in disease:
            disease = "Citrus Greening (Huanglongbing)"
        elif disease.lower() == "healthy":
            disease = "Healthy"
        else:
            disease = disease.title()

        return crop, disease

    @classmethod
    def reset(cls) -> None:
        """Reset singleton instance (used in unit tests)."""
        cls._instance = None
