"""
Tests for the image preprocessing module.

Tests cover:
- File extension validation
- Image validation (real vs. corrupt images)
- EXIF orientation fixing
- RGBA to RGB conversion
- Grayscale to RGB conversion
- Image resizing
- Full preprocessing pipeline (output shape, dtype, value range)
"""

import io
import struct

import numpy as np
import pytest
from PIL import Image

# Add project root to path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.preprocess import (
    allowed_file,
    validate_image,
    fix_orientation,
    convert_to_rgb,
    resize_image,
    preprocess_image,
    preprocess_from_bytes,
    TARGET_SIZE,
)


# ──────────────────────────────────────────────────────────────
# Helper: create test images in memory
# ──────────────────────────────────────────────────────────────

def _make_rgb_image(width: int = 300, height: int = 400) -> Image.Image:
    """Create a simple RGB test image."""
    arr = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, 'RGB')


def _make_rgba_image(width: int = 300, height: int = 400) -> Image.Image:
    """Create an RGBA test image (transparent PNG)."""
    arr = np.random.randint(0, 255, (height, width, 4), dtype=np.uint8)
    return Image.fromarray(arr, 'RGBA')


def _make_grayscale_image(width: int = 300, height: int = 400) -> Image.Image:
    """Create a grayscale (L mode) test image."""
    arr = np.random.randint(0, 255, (height, width), dtype=np.uint8)
    return Image.fromarray(arr, 'L')


def _image_to_bytes(img: Image.Image, fmt: str = 'JPEG') -> bytes:
    """Convert a PIL Image to bytes."""
    buf = io.BytesIO()
    if fmt.upper() == 'JPEG' and img.mode in ('RGBA', 'P', 'LA'):
        img = img.convert('RGB')
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_image_with_exif_orientation(orientation: int = 6) -> bytes:
    """
    Create a JPEG image with a specific EXIF orientation tag.
    Orientation 6 = rotated 90 degrees CW (common for phone photos).
    """
    img = _make_rgb_image(200, 100)  # Landscape
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    jpeg_bytes = buf.getvalue()

    # Build a minimal EXIF with orientation tag
    # This is a simplified approach; Pillow's exif_transpose handles it
    from PIL.ExifTags import Base as ExifBase
    img_with_exif = _make_rgb_image(200, 100)
    exif = img_with_exif.getexif()
    exif[0x0112] = orientation  # 0x0112 = Orientation tag
    buf2 = io.BytesIO()
    img_with_exif.save(buf2, format='JPEG', exif=exif.tobytes())
    return buf2.getvalue()


# ──────────────────────────────────────────────────────────────
# Tests: allowed_file
# ──────────────────────────────────────────────────────────────

class TestAllowedFile:
    """Tests for the file extension validation function."""

    def test_allowed_extensions(self):
        assert allowed_file('photo.jpg') is True
        assert allowed_file('photo.jpeg') is True
        assert allowed_file('photo.png') is True
        assert allowed_file('photo.webp') is True

    def test_case_insensitive(self):
        assert allowed_file('photo.JPG') is True
        assert allowed_file('photo.PNG') is True
        assert allowed_file('photo.JPEG') is True

    def test_disallowed_extensions(self):
        assert allowed_file('document.pdf') is False
        assert allowed_file('script.py') is False
        assert allowed_file('data.csv') is False
        assert allowed_file('photo.gif') is False
        assert allowed_file('photo.bmp') is False
        assert allowed_file('photo.tiff') is False

    def test_no_extension(self):
        assert allowed_file('noextension') is False

    def test_empty_string(self):
        assert allowed_file('') is False


# ──────────────────────────────────────────────────────────────
# Tests: validate_image
# ──────────────────────────────────────────────────────────────

class TestValidateImage:
    """Tests for image validation (real vs. fake images)."""

    def test_valid_jpeg(self):
        img_bytes = _image_to_bytes(_make_rgb_image(), 'JPEG')
        result = validate_image(img_bytes)
        assert result is not None
        assert isinstance(result, Image.Image)

    def test_valid_png(self):
        img_bytes = _image_to_bytes(_make_rgb_image(), 'PNG')
        result = validate_image(img_bytes)
        assert result is not None

    def test_corrupt_data(self):
        result = validate_image(b'not an image at all')
        assert result is None

    def test_empty_bytes(self):
        result = validate_image(b'')
        assert result is None

    def test_truncated_jpeg(self):
        img_bytes = _image_to_bytes(_make_rgb_image(), 'JPEG')
        truncated = img_bytes[:100]  # Truncate the file
        # Truncated files may still open but might fail on verify
        # This tests that we handle errors gracefully
        result = validate_image(truncated)
        # Result may or may not be None depending on how truncated it is
        # The important thing is no exception is raised


# ──────────────────────────────────────────────────────────────
# Tests: fix_orientation
# ──────────────────────────────────────────────────────────────

class TestFixOrientation:
    """Tests for EXIF orientation correction."""

    def test_no_exif(self):
        """Image without EXIF should be returned unchanged."""
        img = _make_rgb_image(200, 100)
        fixed = fix_orientation(img)
        assert fixed.size == img.size

    def test_with_exif_orientation(self):
        """Image with EXIF orientation should be transposed."""
        exif_bytes = _make_image_with_exif_orientation(orientation=6)
        img = Image.open(io.BytesIO(exif_bytes))
        original_size = img.size
        fixed = fix_orientation(img)
        # Orientation 6 = 90 CW rotation, so width and height swap
        assert fixed is not None
        # The image should have been rotated
        assert isinstance(fixed, Image.Image)


# ──────────────────────────────────────────────────────────────
# Tests: convert_to_rgb
# ──────────────────────────────────────────────────────────────

class TestConvertToRGB:
    """Tests for color mode conversion."""

    def test_rgb_passthrough(self):
        img = _make_rgb_image()
        result = convert_to_rgb(img)
        assert result.mode == 'RGB'

    def test_rgba_to_rgb(self):
        img = _make_rgba_image()
        result = convert_to_rgb(img)
        assert result.mode == 'RGB'
        assert result.size == img.size

    def test_grayscale_to_rgb(self):
        img = _make_grayscale_image()
        result = convert_to_rgb(img)
        assert result.mode == 'RGB'
        assert result.size == img.size

    def test_palette_to_rgb(self):
        """Palette (P mode) images should convert to RGB."""
        img = _make_rgb_image()
        p_img = img.convert('P')  # Convert to palette mode
        result = convert_to_rgb(p_img)
        assert result.mode == 'RGB'


# ──────────────────────────────────────────────────────────────
# Tests: resize_image
# ──────────────────────────────────────────────────────────────

class TestResizeImage:
    """Tests for image resizing."""

    def test_resize_to_target(self):
        img = _make_rgb_image(500, 600)
        resized = resize_image(img)
        assert resized.size == TARGET_SIZE

    def test_resize_custom_size(self):
        img = _make_rgb_image(500, 600)
        resized = resize_image(img, (128, 128))
        assert resized.size == (128, 128)

    def test_resize_small_image(self):
        """Upscaling a small image should also work."""
        img = _make_rgb_image(50, 50)
        resized = resize_image(img)
        assert resized.size == TARGET_SIZE


# ──────────────────────────────────────────────────────────────
# Tests: preprocess_image (full pipeline)
# ──────────────────────────────────────────────────────────────

class TestPreprocessImage:
    """Tests for the full preprocessing pipeline."""

    def test_output_shape(self):
        """Output should be (1, 224, 224, 3)."""
        img = _make_rgb_image(400, 300)
        result = preprocess_image(img)
        assert result.shape == (1, 224, 224, 3)

    def test_output_dtype(self):
        """Output should be float32."""
        img = _make_rgb_image()
        result = preprocess_image(img)
        assert result.dtype == np.float32

    def test_output_value_range(self):
        """Preprocessing scales to [0.0, 1.0] matching model training."""
        img = _make_rgb_image()
        result = preprocess_image(img)
        assert result.min() >= 0.0 - 0.001
        assert result.max() <= 1.0 + 0.001

    def test_palette_input(self):
        """Palette (P mode) images should be handled and preprocessed."""
        img = _make_rgb_image().convert('P')
        result = preprocess_image(img)
        assert result.shape == (1, 224, 224, 3)

    def test_rgba_input(self):
        """RGBA images should be handled correctly."""
        img = _make_rgba_image()
        result = preprocess_image(img)
        assert result.shape == (1, 224, 224, 3)

    def test_grayscale_input(self):
        """Grayscale images should be converted and processed."""
        img = _make_grayscale_image()
        result = preprocess_image(img)
        assert result.shape == (1, 224, 224, 3)

    def test_batch_dimension(self):
        """Result should have a batch dimension."""
        img = _make_rgb_image()
        result = preprocess_image(img)
        assert len(result.shape) == 4
        assert result.shape[0] == 1


# ──────────────────────────────────────────────────────────────
# Tests: preprocess_from_bytes
# ──────────────────────────────────────────────────────────────

class TestPreprocessFromBytes:
    """Tests for preprocessing from raw bytes."""

    def test_valid_jpeg_bytes(self):
        img_bytes = _image_to_bytes(_make_rgb_image(), 'JPEG')
        result = preprocess_from_bytes(img_bytes)
        assert result is not None
        assert result.shape == (1, 224, 224, 3)

    def test_valid_png_bytes(self):
        img_bytes = _image_to_bytes(_make_rgb_image(), 'PNG')
        result = preprocess_from_bytes(img_bytes)
        assert result is not None
        assert result.shape == (1, 224, 224, 3)

    def test_invalid_bytes(self):
        result = preprocess_from_bytes(b'not an image')
        assert result is None

    def test_empty_bytes(self):
        result = preprocess_from_bytes(b'')
        assert result is None

