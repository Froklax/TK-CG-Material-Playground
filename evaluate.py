import argparse
import csv
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.pipeline import generate_texture_maps
from src.preprocessing import load_image, normalize_lighting
from src.seamless import make_seamless
from src.texture_maps import generate_normal, generate_roughness


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def to_image(array):
    return Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8))


def comparison(path, panels, side=320):
    label_height = 30

    canvas = Image.new(
        "RGB",
        (side * len(panels), side + label_height),
        "#222222",
    )

    draw = ImageDraw.Draw(canvas)

    for i, (label, array) in enumerate(panels):
        x = i * side
        draw.text((x + 8, 8), label, fill="white")

        image = (
            to_image(array)
            .convert("RGB")
            .resize((side, side), Image.Resampling.LANCZOS)
        )

        canvas.paste(image, (x, label_height))

    canvas.save(path)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def edge_mae(image):
    """Mean absolute RGB difference between opposite borders."""
    horizontal = np.abs(image[:, 0] - image[:, -1]).mean()
    vertical = np.abs(image[0] - image[-1]).mean()

    return float((horizontal + vertical) / 2)


def angular_errors(estimated, reference):
    dot = np.sum(estimated * reference, axis=-1)
    return np.degrees(np.arccos(np.clip(dot, -1, 1)))


def synthetic_reference(output, size):
    """Validate algorithms using known synthetic references."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)

    phase_x = 2 * np.pi * 12 * x / size
    phase_y = 2 * np.pi * 8 * y / size

    # Synthetic reflectance and illumination.
    pattern = 0.55 + 0.07 * np.sin(phase_x) + 0.04 * np.cos(phase_y)

    reference = np.stack(
        (pattern, pattern * 0.82, pattern * 0.67),
        axis=-1,
    )

    light = (
        1.0 + 0.40 * np.cos(2 * np.pi * x / size) + 0.10 * np.sin(2 * np.pi * y / size)
    )

    observed = np.clip(reference * light[..., None], 0, 1).astype(np.float32)

    corrected = normalize_lighting(observed)

    before = rmse(observed, reference)
    after = rmse(corrected, reference)

    comparison(
        output / "lighting.png",
        [
            ("Reference (known)", reference),
            (f"Uneven lighting | RMSE {before:.4f}", observed),
            (f"Corrected | RMSE {after:.4f}", corrected),
        ],
    )

    synthetic_path = output / "input.png"
    to_image(observed).save(synthetic_path)

    # Analytical height and normal references.
    height = 0.5 + 0.20 * np.sin(phase_x) + 0.15 * np.cos(phase_y)

    dx = 0.20 * (2 * np.pi * 12 / size) * np.cos(phase_x)

    dy = -0.15 * (2 * np.pi * 8 / size) * np.sin(phase_y)

    strength = 8.0

    truth = np.stack(
        (
            -strength * dx,
            strength * dy,
            np.ones_like(height),
        ),
        axis=-1,
    )

    truth /= np.linalg.norm(truth, axis=-1, keepdims=True)

    estimate = generate_normal(height.astype(np.float32), strength) * 2 - 1

    estimate = estimate.astype(np.float64)

    estimate /= np.linalg.norm(estimate, axis=-1, keepdims=True)

    flat = np.zeros_like(truth)
    flat[..., 2] = 1

    errors = angular_errors(estimate, truth)
    baseline = angular_errors(flat, truth)

    comparison(
        output / "normal.png",
        [
            ("Known height", height),
            ("Analytic normal", (truth + 1) / 2),
            ("Sobel normal", (estimate + 1) / 2),
        ],
    )

    # Roughness heuristic validation.
    uniform = np.full((size, size, 3), 0.5, dtype=np.float32)

    contrast = np.repeat(
        (0.5 + 0.25 * np.where((x + y) % 2 == 0, 1, -1))[..., None],
        3,
        axis=-1,
    ).astype(np.float32)

    rough_flat = float(generate_roughness(uniform).mean())

    rough_contrast = float(generate_roughness(contrast).mean())

    rows = [
        {
            "test": "lighting_rmse",
            "baseline": before,
            "method": after,
            "unit": "normalized RGB",
            "interpretation": "Lower is better",
        },
        {
            "test": "normal_mean_angular_error",
            "baseline": float(baseline.mean()),
            "method": float(errors.mean()),
            "unit": "degrees",
            "interpretation": "Lower is better; known height input",
        },
        {
            "test": "normal_p95_angular_error",
            "baseline": float(np.percentile(baseline, 95)),
            "method": float(np.percentile(errors, 95)),
            "unit": "degrees",
            "interpretation": "Lower is better; known height input",
        },
        {
            "test": "roughness_contrast_response",
            "baseline": rough_flat,
            "method": rough_contrast,
            "unit": "normalized roughness",
            "interpretation": ("Uniform vs checkerboard; sanity check, not accuracy"),
        },
    ]

    write_csv(output / "validation.csv", rows)

    return synthetic_path


def evaluate_photos(paths, output, sizes, repeats, visual_size):
    performance = []
    seams = []

    comparisons = output / "comparisons"
    comparisons.mkdir(parents=True, exist_ok=True)

    for path in paths:
        photo_dir = comparisons / path.stem
        photo_dir.mkdir(exist_ok=True)

        print(f"Evaluating {path} ...")

        for size in sizes:
            original = load_image(path, size)
            corrected = normalize_lighting(original)
            seamless = make_seamless(corrected)

            # Evaluate seamless texture.
            seams.append(
                {
                    "input": str(path),
                    "size_px": size,
                    "edge_mae_before": edge_mae(corrected),
                    "edge_mae_after": edge_mae(seamless),
                    "texture_change_mae": float(np.abs(corrected - seamless).mean()),
                }
            )

            # Warm up before measuring processing time.
            generate_texture_maps(path, size=size)

            durations = []

            for _ in range(repeats):
                start = time.perf_counter()
                generate_texture_maps(path, size=size)

                durations.append((time.perf_counter() - start) * 1000)

            performance.append(
                {
                    "input": str(path),
                    "size_px": size,
                    "repeats": repeats,
                    "median_ms": round(statistics.median(durations), 3),
                    "min_ms": round(min(durations), 3),
                    "max_ms": round(max(durations), 3),
                }
            )

            if size == visual_size:
                comparison(
                    photo_dir / "lighting.png",
                    [
                        ("Original", original),
                        ("Lighting correction", corrected),
                    ],
                )

                tiled_before = np.tile(corrected, (2, 2, 1))

                tiled_after = np.tile(seamless, (2, 2, 1))

                comparison(
                    photo_dir / "tiling.png",
                    [
                        ("2x2 tiles - before", tiled_before),
                        ("2x2 tiles - after", tiled_after),
                    ],
                    side=512,
                )

    write_csv(output / "performance.csv", performance)
    write_csv(output / "seamless.csv", seams)


def main():
    parser = argparse.ArgumentParser(description="Evaluate texture generation pipeline")

    parser.add_argument(
        "--input",
        nargs="+",
        type=Path,
        default=[],
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/evaluation"),
    )

    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[256, 512, 1024],
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if args.repeats < 1 or any(size < 32 for size in args.sizes):
        parser.error("Use at least one repeat and texture sizes >= 32.")

    for path in args.input:
        if not path.is_file():
            parser.error(f"Input not found: {path}")

    sizes = sorted(set(args.sizes))
    visual_size = 512 if 512 in sizes else sizes[0]

    # Synthetic evaluation.
    synthetic_dir = args.output / "synthetic"
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    synthetic = synthetic_reference(synthetic_dir, visual_size)

    # Photo evaluation.
    if args.input:
        evaluate_photos(
            args.input,
            args.output / "photos",
            sizes,
            args.repeats,
            visual_size,
        )
    else:
        evaluate_photos(
            [synthetic],
            synthetic_dir / "benchmark",
            sizes,
            args.repeats,
            visual_size,
        )

    print(f"Evaluation complete: {args.output}")


if __name__ == "__main__":
    main()
