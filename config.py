"""
LeafGuard Configuration Module

Reads settings from environment variables with sensible defaults.
All paths are relative to the project root directory.
"""

import os
from pathlib import Path

# Project root directory (where app.py lives)
BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Application configuration loaded from environment variables."""

    # Flask settings
    SECRET_KEY: str = os.environ.get('SECRET_KEY', 'leafguard-dev-secret-key-change-me')
    DEBUG: bool = os.environ.get('FLASK_DEBUG', 'true').lower() in ('true', '1', 'yes')

    # File upload settings
    MAX_CONTENT_LENGTH: int = int(os.environ.get('MAX_CONTENT_LENGTH', 8 * 1024 * 1024))  # 8 MB
    UPLOAD_FOLDER: str = os.environ.get('UPLOAD_FOLDER', str(BASE_DIR / 'static' / 'uploads'))
    ALLOWED_EXTENSIONS: set = {'jpg', 'jpeg', 'png', 'webp'}

    # Model settings
    MODEL_PATH: str = os.environ.get('MODEL_PATH', str(BASE_DIR / 'model' / 'leafguard_model.keras'))
    CLASS_INDICES_PATH: str = os.environ.get('CLASS_INDICES_PATH', str(BASE_DIR / 'model' / 'class_indices.json'))
    CONFIDENCE_THRESHOLD: float = float(os.environ.get('CONFIDENCE_THRESHOLD', '0.60'))
    IMAGE_SIZE: tuple = (224, 224)

    # Database settings
    DATABASE_PATH: str = os.environ.get('DATABASE_PATH', str(BASE_DIR / 'data' / 'leafguard.db'))

    # Disease info path
    DISEASE_INFO_PATH: str = os.environ.get('DISEASE_INFO_PATH', str(BASE_DIR / 'data' / 'disease_info.json'))

    # Upload cleanup: delete files older than this many seconds
    UPLOAD_MAX_AGE_SECONDS: int = 3600  # 1 hour

    # History page: max predictions to show
    HISTORY_LIMIT: int = 50

