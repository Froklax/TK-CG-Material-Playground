import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.pipeline import export_texture_maps, generate_texture_maps
from src.preprocessing import normalize_lighting
from src.seamless import make_seamless
from src.texture_maps import generate_height, generate_normal, generate_roughness


class TextureTests(unittest.TestCase):
    def test_flat_surface(self):
        image = np.full((32, 32, 3), 0.5, dtype=np.float32)
        height = generate_height(image)
        normal = generate_normal(height)
        self.assertTrue(np.allclose(height, 0.5))
        self.assertTrue(np.allclose(normal, [0.5, 0.5, 1]))
        self.assertTrue(np.allclose(generate_roughness(image), 0.35, atol=0.002))

    def test_normal_gradient(self):
        height = np.tile(np.linspace(0, 1, 32, dtype=np.float32), (32, 1))
        normal = generate_normal(height)
        self.assertTrue(np.all(normal[:, 1:-1, 0] < 0.5))
        self.assertTrue(
            np.allclose(np.linalg.norm(normal * 2 - 1, axis=-1), 1, atol=1e-6)
        )

    def test_seamless_edges(self):
        image = np.random.default_rng(42).random((32, 32, 3)).astype(np.float32)
        result = make_seamless(image)
        self.assertTrue(np.allclose(result[0], result[-1]))
        self.assertTrue(np.allclose(result[:, 0], result[:, -1]))

    def test_lighting_reduces_broad_gradient(self):
        ramp = np.tile(np.linspace(0.25, 0.75, 128), (128, 1))
        image = np.repeat(ramp[..., None], 3, axis=-1).astype(np.float32)
        result = normalize_lighting(image)
        self.assertLess(result.std(), image.std())

    def test_pipeline_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.png"
            image = np.random.default_rng(42).integers(
                0, 256, (64, 80, 3), dtype=np.uint8
            )
            Image.fromarray(image).save(path)
            maps = generate_texture_maps(path, size=32)
            self.assertEqual(set(maps), {"albedo", "height", "normal", "roughness"})
            self.assertEqual(maps["albedo"].shape, (32, 32, 3))
            self.assertEqual(maps["normal"].shape, (32, 32, 3))
            for name in ("height", "roughness"):
                self.assertEqual(maps[name].shape, (32, 32))
            export_texture_maps(maps, Path(directory) / "out")
            for name in (*maps, "preview"):
                with Image.open(Path(directory) / "out" / f"{name}.png") as saved:
                    saved.verify()


if __name__ == "__main__":
    unittest.main()
