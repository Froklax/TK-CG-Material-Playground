import base64
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.pipeline import export_texture_maps, generate_texture_maps
from src.server import create_server


def _make_sample_png_bytes(width: int = 80, height: int = 60) -> bytes:
    rng = np.random.default_rng(7)
    pixels = rng.integers(30, 225, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return buf.getvalue()


class PlaygroundServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(self._tmp.name)
        self.inputs_dir = tmp_path / "inputs"
        self.outputs_dir = tmp_path / "outputs" / "textures"
        self.inputs_dir.mkdir(parents=True)
        self.outputs_dir.mkdir(parents=True)

        # Create a sample input photo and a pre-generated preset material
        sample_path = self.inputs_dir / "sample.png"
        sample_path.write_bytes(_make_sample_png_bytes(96, 64))
        maps = generate_texture_maps(sample_path, size=32)
        export_texture_maps(maps, self.outputs_dir / "sample_preset")

        repo_root = Path(__file__).resolve().parent.parent
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            root_dir=tmp_path,
            web_dir=repo_root / "web",
            inputs_dir=self.inputs_dir,
            outputs_dir=self.outputs_dir,
        )
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self._tmp.cleanup()

    def _get(self, path: str) -> tuple[int, bytes, str]:
        with urllib.request.urlopen(f"{self.base_url}{path}") as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type", "")

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_static_and_health(self) -> None:
        status, body, ctype = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertIn("application/json", ctype)
        self.assertEqual(json.loads(body), {"status": "ok"})

        status, html, ctype = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"Material Playground", html)

    def test_presets_and_texture_serving(self) -> None:
        status, raw, _ = self._get("/api/presets")
        self.assertEqual(status, 200)
        data = json.loads(raw)
        self.assertEqual(len(data["textures"]), 1)
        self.assertEqual(data["textures"][0]["name"], "sample_preset")
        self.assertEqual(len(data["inputs"]), 1)
        self.assertEqual(data["inputs"][0]["filename"], "sample.png")

        # Fetch each map of the preset
        for map_url in data["textures"][0]["maps"].values():
            st, png_bytes, ctype = self._get(map_url)
            self.assertEqual(st, 200)
            self.assertEqual(ctype, "image/png")
            with Image.open(io.BytesIO(png_bytes)) as img:
                self.assertEqual(img.size, (32, 32))

    def test_generate_from_uploaded_photo_crop_and_export(self) -> None:
        raw_png = _make_sample_png_bytes(100, 80)
        b64 = base64.b64encode(raw_png).decode("ascii")

        status, result = self._post_json(
            "/api/generate",
            {
                "image_data": f"data:image/png;base64,{b64}",
                "name": "Uploaded Test!",
                "size": 64,
                "crop": [10, 5, 70, 65],
                "correct_lighting": True,
                "seamless": True,
                "normal_strength": 6.0,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["name"], "Uploaded_Test")
        self.assertEqual(result["size"], 64)
        self.assertEqual(
            set(result["maps"]), {"albedo", "height", "normal", "roughness"}
        )

        # Verify every generated session texture is valid 64x64 PNG
        for url in result["maps"].values():
            st, png_bytes, _ = self._get(url)
            self.assertEqual(st, 200)
            with Image.open(io.BytesIO(png_bytes)) as img:
                self.assertEqual(img.size, (64, 64))

        # Verify ZIP download contains all 4 maps + preview
        st, zip_bytes, ctype = self._get(result["download_url"])
        self.assertEqual(st, 200)
        self.assertEqual(ctype, "application/zip")
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = {Path(n).name for n in zf.namelist()}
            self.assertEqual(
                names,
                {"albedo.png", "height.png", "normal.png", "roughness.png", "preview.png"},
            )

        # Export session to disk and verify output files
        st, exported = self._post_json(
            "/api/export", {"session_id": result["id"], "name": "saved_mat"}
        )
        self.assertEqual(st, 200)
        self.assertEqual(exported["name"], "saved_mat")
        saved_dir = self.outputs_dir / "saved_mat"
        for filename in ("albedo.png", "height.png", "normal.png", "roughness.png", "preview.png"):
            self.assertTrue((saved_dir / filename).is_file())

        # Delete exported material and verify its folder is removed
        del_req = urllib.request.Request(
            f"{self.base_url}/api/textures/saved_mat", method="DELETE"
        )
        with urllib.request.urlopen(del_req) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(json.loads(resp.read()), {"deleted": "saved_mat"})
        self.assertFalse(saved_dir.exists())

    def test_generate_from_sample_input(self) -> None:
        status, result = self._post_json(
            "/api/generate",
            {
                "source_input": "sample.png",
                "size": 32,
                "correct_lighting": False,
                "seamless": False,
                "normal_strength": 4.0,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["size"], 32)

        # Bake shader parameters into the preset and verify baked maps + settings JSON in ZIP
        st, baked = self._post_json(
            "/api/bake",
            {
                "source": "preset",
                "id": "sample_preset",
                "roughness_scale": 2.0,
                "roughness_offset": 0.5,
                "normal_intensity": 0.5,
                "height_intensity": 0.1,
                "white_balance": -0.25,
                "hue": 30,
                "saturation": 1.2,
                "contrast": 1.15,
            },
        )
        self.assertEqual(st, 200)
        self.assertEqual(baked["name"], "sample_preset_baked")
        st, baked_zip, _ = self._get(baked["download_url"])
        self.assertEqual(st, 200)
        with zipfile.ZipFile(io.BytesIO(baked_zip)) as zf:
            names = {Path(n).name for n in zf.namelist()}
            self.assertIn("material_settings.json", names)
            self.assertIn("roughness.png", names)
            self.assertIn("normal.png", names)

    def test_rejects_invalid_requests(self) -> None:
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post_json("/api/generate", {"size": 8})
        self.assertEqual(ctx.exception.code, 400)

        with self.assertRaises(urllib.error.HTTPError) as ctx2:
            self._get("/api/textures/../inputs/sample.png")
        self.assertIn(ctx2.exception.code, (400, 404))


if __name__ == "__main__":
    unittest.main()
