import numpy as np


def make_seamless(image: np.ndarray, blend_fraction: float = 0.10) -> np.ndarray:
    """Blend opposite edges using a cosine falloff."""
    if not 0 < blend_fraction <= 0.5:
        raise ValueError("blend_fraction must be in (0, 0.5].")

    result = image.copy()
    for axis in (0, 1):
        view = np.swapaxes(result, 0, axis)
        length = view.shape[0]
        band = max(1, min(length // 2, int(length * blend_fraction)))
        # At the outer edge both sides receive the same average.
        for i in range(band):
            weight = 0.25 * (1.0 + np.cos(np.pi * i / band))
            a = view[i].copy()
            b = view[-1 - i].copy()
            view[i] = (1 - weight) * a + weight * b
            view[-1 - i] = (1 - weight) * b + weight * a
    return result
