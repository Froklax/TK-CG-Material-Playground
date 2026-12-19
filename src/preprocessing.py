from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps


def load_image(
    path: str | Path, size: int = 512, crop: tuple[int, int, int, int] | None = None
) -> np.ndarray:
    """Load an RGB photo, crop a square, and return float pixels in [0, 1]."""
    if size < 16:
        raise ValueError("Texture size must be at least 16.")

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    width, height = image.size
    if crop is None:
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        crop = (left, top, left + side, top + side)
    left, top, right, bottom = crop
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Crop rectangle must be inside the image.")
    if right - left != bottom - top:
        raise ValueError("Crop must be square.")

    image = image.crop(crop).resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255.0


def luminance(image: np.ndarray) -> np.ndarray:
    return image @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def normalize_lighting(image: np.ndarray) -> np.ndarray:
    """Reduce uneven illumination while preserving texture details."""
    gray = luminance(image)

    gray_image = Image.fromarray(np.rint(gray * 255).astype(np.uint8))

    # Estimate local illumination.
    radius = max(3.0, min(gray.shape) * 0.04)

    blurred = gray_image.filter(ImageFilter.GaussianBlur(radius=radius))

    illumination = np.asarray(blurred, dtype=np.float32) / 255.0

    # Use median illumination as a robust reference.
    reference = float(np.median(illumination))

    gain = np.clip(reference / np.maximum(illumination, 0.04), 0.4, 3.0)

    corrected = image * gain[..., None]

    return np.clip(corrected, 0.0, 1.0)
