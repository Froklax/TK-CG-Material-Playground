import numpy as np
from PIL import Image, ImageFilter

from .preprocessing import luminance


def generate_albedo(image: np.ndarray) -> np.ndarray:
    """Use the corrected RGB photo as an approximate base-color map."""
    return image.copy()


def generate_height(image: np.ndarray) -> np.ndarray:
    """Estimate height using high-pass filtering."""
    gray = luminance(image)

    gray_image = Image.fromarray(
        np.rint(gray * 255).astype(np.uint8)
    )

    # Reduce fine image noise.
    smoothed = gray_image.filter(
        ImageFilter.GaussianBlur(radius=0.7)
    )

    # Estimate low-frequency lighting variations.
    blurred = smoothed.filter(
        ImageFilter.GaussianBlur(
            radius=max(3.0, min(gray.shape) * 0.025)
        )
    )

    smoothed_array = np.asarray(smoothed, dtype=np.float32) / 255.0
    blurred_array = np.asarray(blurred, dtype=np.float32) / 255.0

    # Retain local surface details.
    detail = smoothed_array - blurred_array

    scale = max(float(np.percentile(np.abs(detail), 98)), 0.03)

    height = 0.5 + 0.5 * np.tanh(detail / scale)

    return height.astype(np.float32)


def generate_normal(
    height: np.ndarray, strength: float = 8.0, tileable: bool = True
) -> np.ndarray:
    """Apply Sobel gradients and encode unit normals in RGB (OpenGL +Y)."""
    if strength < 0:
        raise ValueError("Normal strength must be non-negative.")

    rows, cols = height.shape
    padded = np.pad(height, 1, mode="wrap" if tileable else "edge")

    def shift(dy: int, dx: int) -> np.ndarray:
        return padded[1 + dy : 1 + dy + rows, 1 + dx : 1 + dx + cols]

    gx = (
        shift(-1, 1)
        + 2 * shift(0, 1)
        + shift(1, 1)
        - shift(-1, -1)
        - 2 * shift(0, -1)
        - shift(1, -1)
    ) / 8
    gy = (
        shift(1, -1)
        + 2 * shift(1, 0)
        + shift(1, 1)
        - shift(-1, -1)
        - 2 * shift(-1, 0)
        - shift(-1, 1)
    ) / 8

    normals = np.stack((-strength * gx, strength * gy, np.ones_like(height)), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    return (normals + 1.0) / 2.0


def generate_roughness(image: np.ndarray, tileable: bool = True) -> np.ndarray:
    """Approximate roughness from local intensity variation (3x3 window)."""
    gray = luminance(image)
    mean = np.zeros_like(gray)
    mean_square = np.zeros_like(gray)

    rows, cols = gray.shape
    padded = np.pad(gray, 1, mode="wrap" if tileable else "edge")
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            sample = padded[1 + dy : 1 + dy + rows, 1 + dx : 1 + dx + cols]
            mean += sample / 9
            mean_square += sample**2 / 9

    local_std = np.sqrt(np.maximum(mean_square - mean**2, 0))
    return 0.35 + 0.5 * np.clip(local_std / 0.12, 0, 1)
