"""
LeafGuard Standalone Test Suite Runner
Runs unit tests for preprocessing, predictor, and Flask routes.
Compatible with standard library (no external pytest CLI dependency required).
"""

import io
import json
import os
import sys
import unittest
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image

import werkzeug
if not hasattr(werkzeug, '__version__'):
    try:  
        import importlib.metadata
        werkzeug.__version__ = importlib.metadata.version('werkzeug')
    except Exception:
        werkzeug.__version__ = '3.0.0'

from config import Config
from app import create_app
from utils.preprocess import (
    allowed_file, validate_image, fix_orientation,
    convert_to_rgb, resize_image, preprocess_image, TARGET_SIZE
)
from utils.predictor import LeafGuardPredictor, validate_knowledge_base_match
from utils.db import init_db, save_prediction, get_predictions, clear_predictions


class TestPreprocess(unittest.TestCase):
    """Unit tests for image preprocessing module."""

    def test_allowed_extensions(self):
        self.assertTrue(allowed_file('leaf.jpg'))
        self.assertTrue(allowed_file('leaf.jpeg'))
        self.assertTrue(allowed_file('leaf.png'))
        self.assertTrue(allowed_file('leaf.webp'))
        self.assertTrue(allowed_file('LEAF.JPG'))
        self.assertFalse(allowed_file('leaf.pdf'))
        self.assertFalse(allowed_file('leaf.exe'))
        self.assertFalse(allowed_file('noext'))

    def test_image_validation(self):
        img = Image.new('RGB', (100, 100), color=(34, 139, 34))
        buf = io.BytesIO()
        img.save(buf, format='JPEG')
        valid_img = validate_image(buf.getvalue())
        self.assertIsNotNone(valid_img)
        self.assertIsInstance(valid_img, Image.Image)

        # Corrupted bytes
        invalid_img = validate_image(b'not an image file')
        self.assertIsNone(invalid_img)

    def test_rgba_to_rgb_conversion(self):
        rgba = Image.new('RGBA', (50, 50), color=(255, 0, 0, 128))
        rgb = convert_to_rgb(rgba)
        self.assertEqual(rgb.mode, 'RGB')

    def test_grayscale_to_rgb_conversion(self):
        gray = Image.new('L', (50, 50), color=128)
        rgb = convert_to_rgb(gray)
        self.assertEqual(rgb.mode, 'RGB')

    def test_palette_to_rgb_conversion(self):
        pal = Image.new('RGB', (50, 50), color=(10, 150, 40)).convert('P')
        rgb = convert_to_rgb(pal)
        self.assertEqual(rgb.mode, 'RGB')

    def test_resize_image(self):
        img = Image.new('RGB', (400, 600), color='green')
        resized = resize_image(img, TARGET_SIZE)
        self.assertEqual(resized.size, TARGET_SIZE)

    def test_full_preprocessing_pipeline_values_and_shape(self):
        img = Image.new('RGB', (300, 300), color=(40, 180, 99))
        arr = preprocess_image(img)
        self.assertEqual(arr.shape, (1, 224, 224, 3))
        self.assertEqual(arr.dtype, np.float32)
        # Preprocessing divides by 255.0 -> range is 0.0 to 1.0
        self.assertTrue(arr.min() >= 0.0 - 0.001)
        self.assertTrue(arr.max() <= 1.0 + 0.001)


class TestPredictor(unittest.TestCase):
    """Unit tests for LeafGuard predictor and knowledge base matching."""

    def setUp(self):
        LeafGuardPredictor.reset()

    def tearDown(self):
        LeafGuardPredictor.reset()

    def test_knowledge_base_match(self):
        """Verify that all classes in class_indices have a 1:1 match in disease_info."""
        indices_path = PROJECT_ROOT / 'model' / 'class_indices.json'
        info_path = PROJECT_ROOT / 'data' / 'disease_info.json'

        with open(indices_path, 'r', encoding='utf-8') as f:
            indices = {int(k): v for k, v in json.load(f).items()}

        with open(info_path, 'r', encoding='utf-8') as f:
            info = json.load(f)

        is_valid, missing, extra = validate_knowledge_base_match(indices, info)
        self.assertTrue(is_valid, f"Missing: {missing}, Extra: {extra}")
        self.assertEqual(len(missing), 0)
        self.assertEqual(len(extra), 0)

    def test_missing_model_fallback(self):
        predictor = LeafGuardPredictor(
            model_path='non_existent_model.keras',
            class_indices_path=str(PROJECT_ROOT / 'model' / 'class_indices.json')
        )
        self.assertTrue(predictor.missing_model)
        self.assertFalse(predictor.model_loaded)
        self.assertEqual(len(predictor.class_indices), 38)

    def test_prediction_structure(self):
        predictor = LeafGuardPredictor(
            model_path=str(PROJECT_ROOT / 'model' / 'leafguard_model.keras'),
            class_indices_path=str(PROJECT_ROOT / 'model' / 'class_indices.json')
        )
        dummy_input = np.zeros((1, 224, 224, 3), dtype=np.float32)
        res = predictor.predict(dummy_input)

        required_keys = ['class_name', 'crop', 'disease', 'confidence', 'is_confident', 'top3', 'demo_mode']
        for k in required_keys:
            self.assertIn(k, res)

        self.assertIsInstance(res['confidence'], float)
        self.assertGreaterEqual(res['confidence'], 0.0)
        self.assertLessEqual(res['confidence'], 1.0)
        self.assertEqual(len(res['top3']), 3)

    def test_fake_model_top3_ranking(self):
        """Use a fake model to verify deterministic top-3 ranking and low-confidence logic."""
        class FastFakeModel:
            def predict(self, tensor, verbose=0):
                p = np.zeros((1, 38), dtype=np.float32)
                p[0, 2] = 0.55  # Below threshold 0.60
                p[0, 10] = 0.30
                p[0, 1] = 0.15
                return p

        predictor = LeafGuardPredictor()
        predictor.model = FastFakeModel()
        predictor.model_loaded = True
        predictor.missing_model = False
        predictor.demo_mode = False
        predictor.confidence_threshold = 0.60
        predictor.class_indices = {i: f"Crop_{i}___Disease_{i}" for i in range(38)}

        res = predictor.predict(np.zeros((1, 224, 224, 3), dtype=np.float32))
        self.assertEqual(res['class_name'], 'Crop_2___Disease_2')
        self.assertFalse(res['is_confident'])  # 0.55 < 0.60
        self.assertEqual(len(res['top3']), 3)
        self.assertAlmostEqual(res['top3'][0]['confidence'], 0.55, places=2)
        self.assertAlmostEqual(res['top3'][1]['confidence'], 0.30, places=2)
        self.assertAlmostEqual(res['top3'][2]['confidence'], 0.15, places=2)

    def test_parse_class_name(self):
        crop, disease = LeafGuardPredictor._parse_class_name('Tomato___Early_blight')
        self.assertEqual(crop, 'Tomato')
        self.assertIn('Early', disease)

        crop, disease = LeafGuardPredictor._parse_class_name('Tomato___healthy')
        self.assertEqual(crop, 'Tomato')
        self.assertEqual(disease, 'Healthy')


class TestFlaskRoutes(unittest.TestCase):
    """Integration tests for web routes and API endpoints."""

    def setUp(self):
        LeafGuardPredictor.reset()
        test_config = Config()
        test_config.DATABASE_PATH = str(PROJECT_ROOT / 'data' / 'test_leafguard.db')
        test_config.UPLOAD_FOLDER = str(PROJECT_ROOT / 'static' / 'uploads')
        test_config.CONFIDENCE_THRESHOLD = 0.60
        self.app = create_app(test_config)
        self.app.config['TESTING'] = True
        self.client = self.app.test_client()

    def tearDown(self):
        test_db = PROJECT_ROOT / 'data' / 'test_leafguard.db'
        if test_db.exists():
            try:
                test_db.unlink()
            except Exception:
                pass

    def test_index_route(self):
        res = self.client.get('/')
        self.assertEqual(res.status_code, 200)
        self.assertIn(b'LeafGuard', res.data)

    def test_about_route(self):
        res = self.client.get('/about')
        self.assertEqual(res.status_code, 200)
        self.assertIn(b'About', res.data)
        # Check that honest metrics table is present
        self.assertIn(b'96.41%', res.data)
        self.assertIn(b'52.38%', res.data)

    def test_history_route(self):
        res = self.client.get('/history')
        self.assertEqual(res.status_code, 200)

    def test_health_route(self):
        res = self.client.get('/health')
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data.get('status'), 'healthy')
        self.assertIn('model_loaded', data)
        self.assertIn('num_classes', data)
        self.assertEqual(data['num_classes'], 38)

    def test_predict_html(self):
        img = Image.new('RGB', (250, 250), color='green')
        buf = io.BytesIO()
        img.save(buf, format='JPEG')
        buf.seek(0)

        res = self.client.post(
            '/predict',
            data={'file': (buf, 'leaf.jpg')},
            content_type='multipart/form-data'
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn(b'Print Report', res.data)

    def test_predict_json_api(self):
        img = Image.new('RGB', (250, 250), color='green')
        buf = io.BytesIO()
        img.save(buf, format='JPEG')
        buf.seek(0)

        res = self.client.post(
            '/predict',
            data={'file': (buf, 'leaf.jpg')},
            content_type='multipart/form-data',
            headers={'Accept': 'application/json'}
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn('prediction', data)
        self.assertIn('disease_info', data)
        self.assertIn('image_url', data)

    def test_predict_invalid_extension(self):
        fake_file = io.BytesIO(b'not an image')
        res = self.client.post(
            '/predict',
            data={'file': (fake_file, 'document.pdf')},
            content_type='multipart/form-data',
            follow_redirects=True
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn(b'Invalid file type', res.data)

    def test_clear_history(self):
        res = self.client.post('/history/clear', follow_redirects=True)
        self.assertEqual(res.status_code, 200)
        self.assertIn(b'Cleared', res.data)

    def test_404_handler(self):
        res = self.client.get('/non_existent_page_123')
        self.assertEqual(res.status_code, 404)

    def test_oversized_file_handled(self):
        self.app.config['MAX_CONTENT_LENGTH'] = 100
        big_data = io.BytesIO(b'x' * 500)
        res = self.client.post(
            '/predict',
            data={'file': (big_data, 'big.jpg')},
            content_type='multipart/form-data',
            follow_redirects=True
        )
        self.assertIn(res.status_code, (200, 413))


if __name__ == '__main__':
    runner = unittest.TextTestRunner(verbosity=2)
    suite = unittest.TestSuite()
    for test_cls in [TestPreprocess, TestPredictor, TestFlaskRoutes]:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(test_cls))
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
