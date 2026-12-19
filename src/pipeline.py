from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .preprocessing import load_image, normalize_lighting
from .seamless import make_seamless
from .texture_maps import (
    generate_albedo,
    generate_height,
    generate_normal,
    generate_roughness,
)


def generate_texture_maps(
    input_path: str | Path,
    size: int = 512,
    crop: tuple[int, int, int, int] | None = None,
    correct_lighting: bool = True,
    seamless: bool = True,
    normal_strength: float = 8.0,
) -> dict[str, np.ndarray]:
    """Return four uint8 arrays that can be passed to the renderer."""
    image = load_image(input_path, size, crop)
    if correct_lighting:
        image = normalize_lighting(image)
    if seamless:
        image = make_seamless(image)

    height = generate_height(image)
    maps = {
        "albedo": generate_albedo(image),
        "height": height,
        "normal": generate_normal(height, normal_strength, tileable=seamless),
        "roughness": generate_roughness(image, tileable=seamless),
    }
    return {
        name: np.rint(np.clip(data, 0, 1) * 255).astype(np.uint8)
        for name, data in maps.items()
    }


def export_texture_maps(maps: dict[str, np.ndarray], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, data in maps.items():
        Image.fromarray(data).save(output_dir / f"{name}.png")

    # A compact comparison image for inspection and reporting.
    side, label = 256, 24
    preview = Image.new("RGB", (2 * side, 2 * (side + label)), "#202020")
    draw = ImageDraw.Draw(preview)
    for i, (name, data) in enumerate(maps.items()):
        x = (i % 2) * side
        y = (i // 2) * (side + label)
        thumbnail = (
            Image.fromarray(data)
            .convert("RGB")
            .resize((side, side), Image.Resampling.LANCZOS)
        )
        draw.text((x + 8, y + 5), name.upper(), fill="white")
        preview.paste(thumbnail, (x, y + label))
    preview.save(output_dir / "preview.png")
