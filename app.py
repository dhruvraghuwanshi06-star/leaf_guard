"""
LeafGuard - Machine Learning Based Crop Disease Detection & Treatment Advisory System

Main Flask application module. Handles routes, file uploads, predictions,
and serves the web interface. Runs on localhost with Flask's built-in
development server.

Usage:
    python app.py                    # Start on localhost:5000
    python app.py --host 0.0.0.0     # Allow LAN access (e.g., from phone)
    python app.py --port 8080        # Use a different port
"""

import argparse
import json
import logging
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, jsonify, send_from_directory
)
import werkzeug
if not hasattr(werkzeug, '__version__'):
    try:
        import importlib.metadata
        werkzeug.__version__ = importlib.metadata.version('werkzeug')
    except Exception:
        werkzeug.__version__ = '3.0.0'
from werkzeug.utils import secure_filename
from PIL import Image, ImageOps

# Load environment variables from .env file (if python-dotenv is installed)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from config import Config, BASE_DIR
from utils.db import init_db, save_prediction, get_predictions, clear_predictions, get_prediction_count
from utils.preprocess import (
    allowed_file, validate_image, preprocess_image,
    fix_orientation, convert_to_rgb, resize_image
)
from utils.predictor import LeafGuardPredictor, validate_knowledge_base_match

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Flask app factory
# ---------------------------------------------------------------------------

def create_app(config: Optional[Config] = None) -> Flask:
    """
    Create and configure the Flask application.

    Args:
        config: Optional Config object. Uses default Config if not provided.

    Returns:
        A configured Flask application instance.
    """
    app = Flask(__name__)

    if config is None:
        config = Config()

    # Apply configuration
    app.config['SECRET_KEY'] = config.SECRET_KEY
    app.config['MAX_CONTENT_LENGTH'] = config.MAX_CONTENT_LENGTH
    app.config['UPLOAD_FOLDER'] = config.UPLOAD_FOLDER

    # Store our custom config on the app for easy access
    app.leaf_config = config

    # Ensure upload directory and thumbs directory exist
    upload_dir = Path(config.UPLOAD_FOLDER)
    upload_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir = upload_dir / 'thumbs'
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    # Initialize database
    init_db(config.DATABASE_PATH)

    # Load disease info knowledge base
    disease_info = _load_disease_info(config.DISEASE_INFO_PATH)
    app.disease_info = disease_info

    # Initialize the predictor (singleton, loaded once)
    predictor = LeafGuardPredictor(
        model_path=config.MODEL_PATH,
        class_indices_path=config.CLASS_INDICES_PATH,
        confidence_threshold=config.CONFIDENCE_THRESHOLD
    )
    app.predictor = predictor

    # Startup verification: check 1:1 match between class_indices and disease_info
    if predictor.class_indices and disease_info:
        is_valid, missing, extra = validate_knowledge_base_match(predictor.class_indices, disease_info)
        if not is_valid:
            error_msg = f"Knowledge base startup check failed! Missing in disease_info: {missing}, Extra in disease_info: {extra}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        logger.info(f"Knowledge base validation passed: all {len(predictor.class_indices)} classes match 1:1.")

    # Make globals available to all templates
    @app.context_processor
    def inject_globals():
        return {
            'demo_mode': predictor.demo_mode,
            'model_loaded': predictor.model_loaded,
            'missing_model': predictor.missing_model,
            'year': datetime.now().year
        }

    # -----------------------------------------------------------------------
    # Routes
    # -----------------------------------------------------------------------

    @app.route('/')
    def index():
        """Home page with the upload form."""
        count = get_prediction_count(config.DATABASE_PATH)
        return render_template('index.html', prediction_count=count)

    @app.route('/predict', methods=['POST'])
    def predict():
        """
        Handle image upload and run disease prediction.

        Accepts multipart/form-data with a 'file' field.
        Returns HTML result page or JSON if Accept header requests it.
        """
        # Check if a file was uploaded
        if 'file' not in request.files:
            flash('No file uploaded. Please select an image.', 'error')
            return redirect(url_for('index'))

        file = request.files['file']

        if file.filename == '':
            flash('No file selected. Please choose an image.', 'error')
            return redirect(url_for('index'))

        # Validate file extension
        if not allowed_file(file.filename):
            flash('Invalid file type. Please upload a JPG, PNG, or WebP image.', 'error')
            return redirect(url_for('index'))

        try:
            # Read file bytes
            file_bytes = file.read()

            # Validate it's a real image
            img = validate_image(file_bytes)
            if img is None:
                flash('The uploaded file is not a valid image. Please try another file.', 'error')
                return redirect(url_for('index'))

            # Save the uploaded file with a unique name
            original_ext = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else 'jpg'
            unique_filename = f"{uuid.uuid4().hex}.{original_ext}"
            safe_name = secure_filename(unique_filename)
            upload_path = os.path.join(config.UPLOAD_FOLDER, safe_name)

            # Fix orientation and save for display
            img = fix_orientation(img)
            img = convert_to_rgb(img)
            display_img = img.copy()
            display_img.thumbnail((800, 800), Image.LANCZOS)  # Reasonable display size
            display_img.save(upload_path, quality=85)

            # Preprocess for model prediction
            img_array = preprocess_image(img)

            # Run prediction
            prediction = predictor.predict(img_array)

            # Look up disease info from knowledge base
            class_name = prediction.get('class_name', '')
            info = disease_info.get(class_name, None)

            # Save a thumbnail in static/uploads/thumbs/ for history
            thumb_filename = f"thumb_{safe_name}"
            thumb_path = os.path.join(config.UPLOAD_FOLDER, 'thumbs', thumb_filename)
            thumb = img.copy()
            thumb.thumbnail((150, 150), Image.LANCZOS)
            thumb.save(thumb_path, quality=70)

            # Save prediction to database
            save_prediction(
                config.DATABASE_PATH,
                prediction,
                thumbnail_path=f"uploads/thumbs/{thumb_filename}"
            )

            # Build image URL for template
            uploaded_image_url = url_for('static', filename=f'uploads/{safe_name}')

            # Return JSON if requested
            if request.accept_mimetypes.best == 'application/json':
                return jsonify({
                    'prediction': prediction,
                    'disease_info': info,
                    'image_url': uploaded_image_url
                })

            # Render HTML result page
            return render_template(
                'result.html',
                prediction=prediction,
                disease_info=info,
                uploaded_image=uploaded_image_url
            )

        except Exception as e:
            logger.error(f"Prediction error: {e}", exc_info=True)
            flash(f'An error occurred during prediction. Please try again.', 'error')
            return redirect(url_for('index'))

    @app.route('/history')
    def history():
        """Show prediction history from the database."""
        predictions = get_predictions(config.DATABASE_PATH, limit=config.HISTORY_LIMIT)
        return render_template('history.html', predictions=predictions)

    @app.route('/history/clear', methods=['POST'])
    def history_clear():
        """Clear all prediction history."""
        try:
            deleted = clear_predictions(config.DATABASE_PATH)
            flash(f'Cleared {deleted} predictions from history.', 'success')
        except Exception as e:
            logger.error(f"Failed to clear history: {e}")
            flash('Failed to clear history. Please try again.', 'error')
        return redirect(url_for('history'))

    @app.route('/about')
    def about():
        """About page with project information."""
        return render_template('about.html')

    @app.route('/health')
    def health():
        """Health check endpoint for monitoring."""
        return jsonify({
            'status': 'healthy',
            'model_loaded': predictor.model_loaded,
            'missing_model': predictor.missing_model,
            'demo_mode': predictor.demo_mode,
            'num_classes': len(predictor.class_indices),
            'timestamp': datetime.now().isoformat()
        })

    # -----------------------------------------------------------------------
    # Error handlers
    # -----------------------------------------------------------------------

    @app.errorhandler(404)
    def not_found(error):
        """Custom 404 page."""
        if request.accept_mimetypes.best == 'application/json':
            return jsonify({'error': 'Not found'}), 404
        return render_template('404.html'), 404

    @app.errorhandler(413)
    def request_entity_too_large(error):
        """Handle file too large errors."""
        if request.accept_mimetypes.best == 'application/json':
            return jsonify({'error': 'File too large. Maximum size is 8 MB.'}), 413
        flash('File too large. Maximum size is 8 MB.', 'error')
        return redirect(url_for('index'))

    # -----------------------------------------------------------------------
    # Cleanup old uploads
    # -----------------------------------------------------------------------

    @app.before_request
    def cleanup_old_uploads():
        """Delete uploaded files older than the configured max age."""
        try:
            upload_dir = Path(config.UPLOAD_FOLDER)
            if not upload_dir.exists():
                return
            now = time.time()
            for f in upload_dir.iterdir():
                if f.is_file() and f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'):
                    age = now - f.stat().st_mtime
                    if age > config.UPLOAD_MAX_AGE_SECONDS:
                        f.unlink()
                        logger.debug(f"Cleaned up old upload: {f.name}")
        except Exception as e:
            logger.debug(f"Upload cleanup error: {e}")

    return app


def _load_disease_info(path: str) -> dict:
    """
    Load the disease information knowledge base from JSON.

    Args:
        path: Path to disease_info.json.

    Returns:
        Dictionary of disease information, keyed by class name.
        Returns an empty dict if the file is not found.
    """
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            logger.info(f"Loaded disease info for {len(data)} classes.")
            return data
    except FileNotFoundError:
        logger.warning(f"Disease info file not found at '{path}'. "
                       "Disease details will not be available.")
        return {}
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in disease info file: {e}")
        return {}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='LeafGuard - Machine Learning Based Crop Disease Detection'
    )
    parser.add_argument(
        '--host', type=str, default='127.0.0.1',
        help='Host to bind to. Use 0.0.0.0 for LAN access (default: 127.0.0.1)'
    )
    parser.add_argument(
        '--port', type=int, default=5000,
        help='Port to listen on (default: 5000)'
    )
    parser.add_argument(
        '--no-debug', action='store_true',
        help='Disable debug mode'
    )

    args = parser.parse_args()

    app = create_app()

    debug_mode = not args.no_debug

    print("\n" + "=" * 60)
    print("  🌿 LeafGuard - Crop Disease Detection System")
    print("  Machine Learning Based Disease Detection & Advisory")
    print("=" * 60)
    print(f"  Server:  http://{args.host}:{args.port}")
    if args.host == '0.0.0.0':
        print(f"  LAN:     http://<your-ip>:{args.port}")
        print("  ⚠️  Note: Mobile camera capture requires HTTPS or localhost.")
        print("       Camera may not work over plain HTTP on LAN.")
    print(f"  Debug:   {'ON' if debug_mode else 'OFF'}")
    if app.predictor.demo_mode:
        print("  Mode:    🔶 DEMO MODE (no trained model loaded)")
    else:
        print("  Mode:    ✅ PRODUCTION (model loaded)")
    print("=" * 60 + "\n")

    app.run(host=args.host, port=args.port, debug=debug_mode)

