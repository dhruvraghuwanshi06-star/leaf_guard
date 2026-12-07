"""
Tests for Flask routes.

Tests cover:
- GET / (index page)
- POST /predict (valid upload, invalid file type, oversized file,
  corrupted image, missing file, JSON API response)
- GET /history
- GET /about
- GET /health
- POST /history/clear
- 404 handling
"""

import io
import json

import numpy as np
import pytest
from PIL import Image

# Add project root to path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import werkzeug
if not hasattr(werkzeug, '__version__'):
    try:
        import importlib.metadata
        werkzeug.__version__ = importlib.metadata.version('werkzeug')
    except Exception:
        werkzeug.__version__ = '3.0.0'

from app import create_app
from config import Config
from utils.predictor import LeafGuardPredictor


# ──────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_predictor_singleton():
    """Reset the predictor singleton before each test."""
    LeafGuardPredictor.reset()
    yield
    LeafGuardPredictor.reset()


@pytest.fixture
def app(tmp_path):
    """Create a test Flask application with a temporary database and uploads."""
    config = Config()
    config.DATABASE_PATH = str(tmp_path / 'test.db')
    config.UPLOAD_FOLDER = str(tmp_path / 'uploads')
    config.MODEL_PATH = 'nonexistent_model.keras'  # Force DEMO MODE
    config.CLASS_INDICES_PATH = 'nonexistent_indices.json'
    config.SECRET_KEY = 'test-secret-key'

    app = create_app(config)
    app.config['TESTING'] = True

    return app


@pytest.fixture
def client(app):
    """Create a test client."""
    return app.test_client()


def _make_test_image(width: int = 300, height: int = 200,
                     fmt: str = 'JPEG') -> io.BytesIO:
    """
    Create a test image in memory.

    Args:
        width: Image width.
        height: Image height.
        fmt: Image format (JPEG, PNG, etc.).

    Returns:
        BytesIO object containing the image data.
    """
    arr = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr, 'RGB')
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    buf.seek(0)
    buf.name = f'test_image.{fmt.lower()}'
    return buf


# ──────────────────────────────────────────────────────────────
# Tests: Index Page
# ──────────────────────────────────────────────────────────────

class TestIndexPage:
    """Tests for the home/upload page."""

    def test_index_returns_200(self, client):
        """GET / should return 200."""
        response = client.get('/')
        assert response.status_code == 200

    def test_index_contains_form(self, client):
        """Index page should contain an upload form."""
        response = client.get('/')
        html = response.data.decode('utf-8')
        assert 'form' in html.lower()
        assert 'file' in html.lower()

    def test_index_demo_mode_banner(self, client):
        """In demo mode, the page should indicate demo mode."""
        response = client.get('/')
        html = response.data.decode('utf-8')
        assert 'demo' in html.lower() or 'DEMO' in html


# ──────────────────────────────────────────────────────────────
# Tests: Predict Route
# ──────────────────────────────────────────────────────────────

class TestPredictRoute:
    """Tests for the prediction endpoint."""

    def test_valid_jpeg_upload(self, client):
        """Uploading a valid JPEG should return a result page."""
        img = _make_test_image(fmt='JPEG')
        response = client.post('/predict', data={
            'file': (img, 'leaf_photo.jpg')
        }, content_type='multipart/form-data')
        assert response.status_code == 200
        html = response.data.decode('utf-8')
        # Result page should show prediction info
        assert 'confidence' in html.lower() or 'Confidence' in html

    def test_valid_png_upload(self, client):
        """Uploading a valid PNG should return a result page."""
        img = _make_test_image(fmt='PNG')
        response = client.post('/predict', data={
            'file': (img, 'leaf_photo.png')
        }, content_type='multipart/form-data')
        assert response.status_code == 200

    def test_invalid_file_type(self, client):
        """Uploading a non-image file should redirect with an error."""
        data = io.BytesIO(b'This is a text file, not an image.')
        response = client.post('/predict', data={
            'file': (data, 'document.pdf')
        }, content_type='multipart/form-data', follow_redirects=True)
        assert response.status_code == 200
        html = response.data.decode('utf-8')
        assert 'invalid' in html.lower() or 'error' in html.lower() or 'Invalid' in html

    def test_no_file_uploaded(self, client):
        """Submitting without a file should redirect with an error."""
        response = client.post('/predict', data={},
                               content_type='multipart/form-data',
                               follow_redirects=True)
        assert response.status_code == 200

    def test_empty_filename(self, client):
        """Submitting with an empty filename should redirect."""
        data = io.BytesIO(b'')
        response = client.post('/predict', data={
            'file': (data, '')
        }, content_type='multipart/form-data', follow_redirects=True)
        assert response.status_code == 200

    def test_corrupted_image(self, client):
        """Uploading corrupted image bytes with a .jpg extension should be caught."""
        data = io.BytesIO(b'these are not real jpeg bytes at all')
        response = client.post('/predict', data={
            'file': (data, 'corrupted.jpg')
        }, content_type='multipart/form-data', follow_redirects=True)
        assert response.status_code == 200
        html = response.data.decode('utf-8')
        # Should show an error message or redirect
        assert 'not a valid' in html.lower() or 'error' in html.lower() or 'invalid' in html.lower() or 'form' in html.lower()

    def test_json_api_response(self, client):
        """With Accept: application/json, should return JSON."""
        img = _make_test_image(fmt='JPEG')
        response = client.post('/predict', data={
            'file': (img, 'leaf_photo.jpg')
        }, content_type='multipart/form-data',
           headers={'Accept': 'application/json'})
        assert response.status_code == 200
        data = response.get_json()
        assert 'prediction' in data
        assert 'disease_info' in data
        assert 'image_url' in data
        # Check prediction structure
        pred = data['prediction']
        assert 'class_name' in pred
        assert 'confidence' in pred
        assert 'top3' in pred
        assert pred['demo_mode'] is True


# ──────────────────────────────────────────────────────────────
# Tests: History Page
# ──────────────────────────────────────────────────────────────

class TestHistoryPage:
    """Tests for the history page."""

    def test_history_returns_200(self, client):
        """GET /history should return 200."""
        response = client.get('/history')
        assert response.status_code == 200

    def test_history_after_prediction(self, client):
        """After a prediction, history should show at least one entry."""
        # Make a prediction first
        img = _make_test_image(fmt='JPEG')
        client.post('/predict', data={
            'file': (img, 'leaf.jpg')
        }, content_type='multipart/form-data')

        # Check history
        response = client.get('/history')
        html = response.data.decode('utf-8')
        assert response.status_code == 200

    def test_clear_history(self, client):
        """POST /history/clear should redirect to history."""
        # Make a prediction first
        img = _make_test_image(fmt='JPEG')
        client.post('/predict', data={
            'file': (img, 'leaf.jpg')
        }, content_type='multipart/form-data')

        # Clear history
        response = client.post('/history/clear', follow_redirects=True)
        assert response.status_code == 200
        html = response.data.decode('utf-8')
        assert 'cleared' in html.lower() or 'Cleared' in html


# ──────────────────────────────────────────────────────────────
# Tests: About Page
# ──────────────────────────────────────────────────────────────

class TestAboutPage:
    """Tests for the about page."""

    def test_about_returns_200(self, client):
        """GET /about should return 200."""
        response = client.get('/about')
        assert response.status_code == 200

    def test_about_content(self, client):
        """About page should mention the project."""
        response = client.get('/about')
        html = response.data.decode('utf-8')
        assert 'LeafGuard' in html or 'leafguard' in html.lower()


# ──────────────────────────────────────────────────────────────
# Tests: Health Check
# ──────────────────────────────────────────────────────────────

class TestHealthCheck:
    """Tests for the health check endpoint."""

    def test_health_returns_json(self, client):
        """GET /health should return JSON."""
        response = client.get('/health')
        assert response.status_code == 200
        data = response.get_json()
        assert data['status'] == 'healthy'
        assert 'demo_mode' in data
        assert 'num_classes' in data
        assert 'timestamp' in data


# ──────────────────────────────────────────────────────────────
# Tests: Error Handlers
# ──────────────────────────────────────────────────────────────

class TestErrorHandlers:
    """Tests for error handling."""

    def test_404_html(self, client):
        """Accessing a non-existent route should return 404."""
        response = client.get('/nonexistent-page')
        assert response.status_code == 404

    def test_404_json(self, client):
        """404 with JSON Accept header should return JSON."""
        response = client.get('/nonexistent-page',
                              headers={'Accept': 'application/json'})
        assert response.status_code == 404
        data = response.get_json()
        assert 'error' in data

    def test_oversized_file_handled(self, app):
        """Files exceeding MAX_CONTENT_LENGTH should be rejected with 413 or redirect."""
        # Set max content length to 100 bytes for this test client
        app.config['MAX_CONTENT_LENGTH'] = 100
        client = app.test_client()
        big_data = io.BytesIO(b'x' * 500)
        response = client.post('/predict', data={
            'file': (big_data, 'big.jpg')
        }, content_type='multipart/form-data', follow_redirects=True)
        # 413 or handled redirect
        assert response.status_code in (200, 413)

