"""
Tests for the predictor module.

Tests cover:
- Singleton pattern
- DEMO MODE behavior (when no model file exists)
- Prediction output structure
- Top-3 predictions format
- Low-confidence detection
- Class name parsing
- Singleton reset for test isolation
"""

import numpy as np
import pytest

# Add project root to path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.predictor import LeafGuardPredictor


# ──────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_predictor():
    """Reset the singleton before each test for isolation."""
    LeafGuardPredictor.reset()
    yield
    LeafGuardPredictor.reset()


@pytest.fixture
def demo_predictor():
    """Create a predictor in DEMO MODE (no model file)."""
    return LeafGuardPredictor(
        model_path='nonexistent_model.keras',
        class_indices_path='nonexistent_indices.json',
        confidence_threshold=0.60
    )


@pytest.fixture
def dummy_input():
    """Create a dummy preprocessed image array."""
    return np.random.randn(1, 224, 224, 3).astype(np.float32)


# ──────────────────────────────────────────────────────────────
# Tests: Singleton Pattern
# ──────────────────────────────────────────────────────────────

class TestSingletonPattern:
    """Tests for the singleton pattern."""

    def test_singleton_same_instance(self):
        """Two calls should return the same instance."""
        p1 = LeafGuardPredictor(model_path='nonexistent.keras')
        p2 = LeafGuardPredictor(model_path='different.keras')
        assert p1 is p2

    def test_reset_creates_new_instance(self):
        """After reset, a new instance should be created."""
        p1 = LeafGuardPredictor(model_path='nonexistent.keras')
        LeafGuardPredictor.reset()
        p2 = LeafGuardPredictor(model_path='nonexistent.keras')
        assert p1 is not p2


# ──────────────────────────────────────────────────────────────
# Tests: DEMO MODE
# ──────────────────────────────────────────────────────────────

class TestDemoMode:
    """Tests for DEMO MODE behavior."""

    def test_demo_mode_enabled(self, demo_predictor):
        """Predictor should be in demo mode when model is missing."""
        assert demo_predictor.demo_mode is True

    def test_demo_mode_has_classes(self, demo_predictor):
        """Demo mode should have 38 class indices."""
        assert len(demo_predictor.class_indices) == 38

    def test_demo_mode_model_is_none(self, demo_predictor):
        """Model should be None in demo mode."""
        assert demo_predictor.model is None


# ──────────────────────────────────────────────────────────────
# Tests: Prediction Output Structure
# ──────────────────────────────────────────────────────────────

class TestPredictionOutput:
    """Tests for the prediction output dictionary structure."""

    def test_output_has_required_keys(self, demo_predictor, dummy_input):
        """Prediction should contain all required keys."""
        result = demo_predictor.predict(dummy_input)
        required_keys = {'class_name', 'crop', 'disease', 'confidence',
                         'is_confident', 'top3', 'demo_mode'}
        assert required_keys.issubset(result.keys())

    def test_confidence_is_float(self, demo_predictor, dummy_input):
        """Confidence should be a float between 0 and 1."""
        result = demo_predictor.predict(dummy_input)
        assert isinstance(result['confidence'], float)
        assert 0.0 <= result['confidence'] <= 1.0

    def test_top3_length(self, demo_predictor, dummy_input):
        """Top-3 should have exactly 3 entries."""
        result = demo_predictor.predict(dummy_input)
        assert len(result['top3']) == 3

    def test_top3_structure(self, demo_predictor, dummy_input):
        """Each top-3 entry should have class_name, crop, disease, confidence."""
        result = demo_predictor.predict(dummy_input)
        for entry in result['top3']:
            assert 'class_name' in entry
            assert 'crop' in entry
            assert 'disease' in entry
            assert 'confidence' in entry

    def test_demo_mode_flag_in_result(self, demo_predictor, dummy_input):
        """Result should indicate demo mode."""
        result = demo_predictor.predict(dummy_input)
        assert result['demo_mode'] is True

    def test_crop_and_disease_are_strings(self, demo_predictor, dummy_input):
        """Crop and disease names should be non-empty strings."""
        result = demo_predictor.predict(dummy_input)
        assert isinstance(result['crop'], str)
        assert isinstance(result['disease'], str)
        assert len(result['crop']) > 0
        assert len(result['disease']) > 0


# ──────────────────────────────────────────────────────────────
# Tests: Low Confidence Detection
# ──────────────────────────────────────────────────────────────

class TestLowConfidence:
    """Tests for low-confidence detection."""

    def test_is_confident_type(self, demo_predictor, dummy_input):
        """is_confident should be a boolean."""
        result = demo_predictor.predict(dummy_input)
        assert isinstance(result['is_confident'], bool)

    def test_confidence_threshold_logic(self):
        """Test that confidence threshold correctly determines is_confident."""
        predictor = LeafGuardPredictor(
            model_path='nonexistent.keras',
            confidence_threshold=0.95  # Very high threshold
        )
        # In demo mode, confidence is random, so we run multiple times
        # and check that the logic is consistent
        dummy = np.random.randn(1, 224, 224, 3).astype(np.float32)
        for _ in range(10):
            result = predictor.predict(dummy)
            if result['confidence'] >= 0.95:
                assert result['is_confident'] is True
            else:
                assert result['is_confident'] is False


# ──────────────────────────────────────────────────────────────
# Tests: Class Name Parsing
# ──────────────────────────────────────────────────────────────

class TestClassNameParsing:
    """Tests for the class name parsing utility."""

    def test_standard_class(self):
        crop, disease = LeafGuardPredictor._parse_class_name("Tomato___Early_blight")
        assert crop == "Tomato"
        assert "Early" in disease and "Blight" in disease

    def test_healthy_class(self):
        crop, disease = LeafGuardPredictor._parse_class_name("Tomato___healthy")
        assert crop == "Tomato"
        assert disease == "Healthy"

    def test_class_with_parentheses(self):
        crop, disease = LeafGuardPredictor._parse_class_name(
            "Cherry_(including_sour)___Powdery_mildew"
        )
        assert "Cherry" in crop
        assert "Powdery" in disease

    def test_class_with_comma(self):
        crop, disease = LeafGuardPredictor._parse_class_name(
            "Pepper,_bell___Bacterial_spot"
        )
        assert "Pepper" in crop
        assert "Bacterial" in disease

# ──────────────────────────────────────────────────────────────
# Tests: Knowledge Base 1:1 Match Check
# ──────────────────────────────────────────────────────────────

class TestKnowledgeBaseVerification:
    """Tests that all classes in class_indices match disease_info exactly."""

    def test_all_classes_have_disease_info(self):
        import json
        from utils.predictor import validate_knowledge_base_match

        indices_path = Path(__file__).resolve().parent.parent / 'model' / 'class_indices.json'
        info_path = Path(__file__).resolve().parent.parent / 'data' / 'disease_info.json'

        assert indices_path.exists(), f"Missing {indices_path}"
        assert info_path.exists(), f"Missing {info_path}"

        with open(indices_path, 'r', encoding='utf-8') as f:
            raw_indices = json.load(f)
            class_indices = {int(k): v for k, v in raw_indices.items()}

        with open(info_path, 'r', encoding='utf-8') as f:
            disease_info = json.load(f)

        is_valid, missing, extra = validate_knowledge_base_match(class_indices, disease_info)
        assert is_valid, f"Knowledge base mismatch! Missing: {missing}, Extra: {extra}"
        assert len(missing) == 0
        assert len(extra) == 0

    def test_missing_class_detected(self):
        from utils.predictor import validate_knowledge_base_match

        mock_indices = {0: "Apple___Apple_scab", 1: "FakeCrop___FakeDisease"}
        mock_info = {
            "Apple___Apple_scab": {"crop": "Apple", "disease": "Apple Scab"},
            "_disclaimer": "test"
        }
        is_valid, missing, extra = validate_knowledge_base_match(mock_indices, mock_info)
        assert not is_valid
        assert "FakeCrop___FakeDisease" in missing


# ──────────────────────────────────────────────────────────────
# Tests: Fake Model Fast Inference & Real Model Integration
# ──────────────────────────────────────────────────────────────

class TestFakeModelAndIntegration:
    """Tests using a lightweight fake model and optional real-model integration."""

    def test_missing_model_behavior(self):
        """When model file is missing, predictor should flag missing_model without crashing."""
        predictor = LeafGuardPredictor(
            model_path='nonexistent_path_to_model.keras',
            class_indices_path=str(Path(__file__).resolve().parent.parent / 'model' / 'class_indices.json')
        )
        assert predictor.missing_model is True
        assert predictor.model_loaded is False
        res = predictor.predict(np.zeros((1, 224, 224, 3), dtype=np.float32))
        assert 'class_name' in res
        assert 'confidence' in res

    def test_fake_model_top3_output(self):
        """Use a fake model returning predetermined logits to test top-3 ranking."""
        class FakeKerasModel:
            def predict(self, tensor, verbose=0):
                # 38 classes, make index 5 highest (0.80), index 12 second (0.15), index 0 third (0.05)
                probs = np.zeros((1, 38), dtype=np.float32)
                probs[0, 5] = 0.80
                probs[0, 12] = 0.15
                probs[0, 0] = 0.05
                return probs

        predictor = LeafGuardPredictor()
        predictor.model = FakeKerasModel()
        predictor.model_loaded = True
        predictor.missing_model = False
        predictor.demo_mode = False
        predictor.class_indices = {i: f"Class_{i}" for i in range(38)}
        predictor.class_indices[5] = "Tomato___Early_blight"
        predictor.class_indices[12] = "Tomato___Target_Spot"
        predictor.class_indices[0] = "Apple___Apple_scab"

        res = predictor.predict(np.zeros((1, 224, 224, 3), dtype=np.float32))
        assert res['class_name'] == "Tomato___Early_blight"
        assert res['is_confident'] is True
        assert len(res['top3']) == 3
        assert res['top3'][0]['class_name'] == "Tomato___Early_blight"
        assert round(res['top3'][0]['confidence'], 2) == 0.80
        assert res['top3'][1]['class_name'] == "Tomato___Target_Spot"
        assert round(res['top3'][1]['confidence'], 2) == 0.15

    def test_real_model_integration(self):
        """Integration test with real leafguard_model.keras (skips if TensorFlow or model absent)."""
        real_model_path = Path(__file__).resolve().parent.parent / 'model' / 'leafguard_model.keras'
        real_indices_path = Path(__file__).resolve().parent.parent / 'model' / 'class_indices.json'

        if not real_model_path.exists() or not real_indices_path.exists():
            pytest.skip("Real model file not found in model/ folder; skipping integration test.")

        try:
            import tensorflow as tf
        except ImportError:
            pytest.skip("TensorFlow not installed in current environment; skipping real model integration test.")

        from PIL import Image
        from utils.preprocess import preprocess_image

        LeafGuardPredictor.reset()
        predictor = LeafGuardPredictor(
            model_path=str(real_model_path),
            class_indices_path=str(real_indices_path)
        )
        assert predictor.model_loaded is True

        # Generate a test image programmatically with Pillow
        test_img = Image.new('RGB', (250, 250), color=(46, 125, 50))
        tensor = preprocess_image(test_img)

        result = predictor.predict(tensor)
        assert result['model_loaded'] is True
        assert result['demo_mode'] is False
        assert len(result['top3']) == 3
        assert result['confidence'] > 0.0


