"""
LeafGuard Image Preprocessing Module

Handles image validation, EXIF orientation fixing, and resizing
for the CNN model input. Ensures consistent preprocessing between
training and inference by using MobileNetV2's preprocessing function.
"""

import io
import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

# Target image size for MobileNetV2
TARGET_SIZE: Tuple[int, int] = (224, 224)

# Allowed file extensions
ALLOWED_EXTENSIONS: set = {'jpg', 'jpeg', 'png', 'webp'}


def allowed_file(filename: str) -> bool:
    """
    Check if the file has an allowed extension.

    Args:
        filename: The original filename from the upload.

    Returns:
        True if the extension is in the allowed set.
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_image(file_bytes: bytes) -> Optional[Image.Image]:
    """
    Validate that the bytes represent a real image file.

    Opens the image with Pillow and verifies it can be decoded.
    This catches cases where a non-image file has been renamed
    with an image extension.

    Args:
        file_bytes: Raw bytes of the uploaded file.

    Returns:
        A PIL Image object if valid, None otherwise.
    """
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.verify()  # Verify it's a real image
        # Re-open because verify() can close the image data
        img = Image.open(io.BytesIO(file_bytes))
        return img
    except (UnidentifiedImageError, Exception) as e:
        logger.warning(f"Image validation failed: {e}")
        return None


def fix_orientation(img: Image.Image) -> Image.Image:
    """
    Fix image orientation based on EXIF data.

    Phone cameras often store images rotated with an EXIF orientation
    tag. This function applies the EXIF rotation so the image displays
    correctly, which is important for consistent CNN predictions.

    Args:
        img: A PIL Image that may have EXIF orientation data.

    Returns:
        The image with correct orientation applied.
    """
    try:
        img = ImageOps.exif_transpose(img)
    except Exception as e:
        logger.warning(f"Could not fix EXIF orientation: {e}")
    return img


def convert_to_rgb(img: Image.Image) -> Image.Image:
    """
    Convert image to RGB mode.

    Handles RGBA (transparent PNGs), grayscale (L mode), palette mode
    (P mode), and CMYK images by converting them to standard RGB.

    Args:
        img: A PIL Image in any color mode.

    Returns:
        The image converted to RGB mode.
    """
    if img.mode == 'RGBA':
        # Create a white background and paste the image onto it
        background = Image.new('RGB', img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])  # Use alpha as mask
        return background
    elif img.mode != 'RGB':
        return img.convert('RGB')
    return img


def resize_image(img: Image.Image, size: Tuple[int, int] = TARGET_SIZE) -> Image.Image:
    """
    Resize image to the target size for the CNN model.

    Uses LANCZOS resampling for high-quality downscaling.

    Args:
        img: A PIL Image to resize.
        size: Target (width, height) tuple. Default is (224, 224).

    Returns:
        The resized image.
    """
    return img.resize(size, Image.LANCZOS)


def preprocess_image(img: Image.Image, size: Tuple[int, int] = TARGET_SIZE) -> np.ndarray:
    """
    Full preprocessing pipeline strictly matching model training:
    1. Open image with Pillow (done prior to this or via helpers)
    2. ImageOps.exif_transpose
    3. Convert to RGB (handles RGBA, grayscale, palette, etc.)
    4. Resize to 224x224 using LANCZOS resampling
    5. Convert to float32 and divide by 255.0 (normalize to [0.0, 1.0])
    6. Add batch dimension -> shape (1, 224, 224, 3)

    NOTE: Do NOT use mobilenet_v2.preprocess_input.

    Args:
        img: A PIL Image (from upload or file).
        size: Target (width, height) tuple. Default is (224, 224).

    Returns:
        A NumPy array of shape (1, 224, 224, 3), float32, normalized to [0, 1].
    """
    # Step 1 & 2: Fix EXIF orientation (handles phone camera photos)
    img = fix_orientation(img)

    # Step 3: Convert to 3-channel RGB (handles RGBA, grayscale, palette)
    img = convert_to_rgb(img)

    # Step 4: Resize to model input size (224x224)
    img = resize_image(img, size)

    # Step 5: Convert to float32 and divide by 255.0 (scale to [0.0, 1.0])
    img_array = np.array(img, dtype=np.float32) / 255.0

    # Step 6: Add batch dimension -> (1, 224, 224, 3)
    img_tensor = np.expand_dims(img_array, axis=0)

    return img_tensor


def preprocess_from_path(image_path: str, size: Tuple[int, int] = TARGET_SIZE) -> Optional[np.ndarray]:
    """
    Load and preprocess an image from a file path.

    Convenience function that combines loading and preprocessing.

    Args:
        image_path: Path to the image file.
        size: Target (width, height) tuple.

    Returns:
        Preprocessed NumPy array, or None if the file is invalid.
    """
    try:
        img = Image.open(image_path)
        return preprocess_image(img, size)
    except Exception as e:
        logger.error(f"Failed to preprocess image from path {image_path}: {e}")
        return None


def preprocess_from_bytes(file_bytes: bytes, size: Tuple[int, int] = TARGET_SIZE) -> Optional[np.ndarray]:
    """
    Validate and preprocess an image from raw bytes.

    Used for processing uploaded files before prediction.

    Args:
        file_bytes: Raw bytes of the image file.
        size: Target (width, height) tuple.

    Returns:
        Preprocessed NumPy array, or None if the bytes are not a valid image.
    """
    img = validate_image(file_bytes)
    if img is None:
        return None
    return preprocess_image(img, size)

