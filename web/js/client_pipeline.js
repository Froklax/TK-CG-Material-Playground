// Pure client-side JavaScript fallback for static hosting (e.g. GitHub Pages).
// Mirrors Person 1's Python pipeline (src/preprocessing.py, src/seamless.py,
// src/texture_maps.py) and src/server.py bake_material_maps() with zero dependencies.

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function sanitizeName(raw, fallback = "material") {
  const cleaned = String(raw || "")
    .trim()
    .replace(/[^A-Za-z0-9_-]+/g, "_")
    .replace(/^[_-]+|[_-]+$/g, "");
  return cleaned.slice(0, 64) || fallback;
}

function luminance(rgb, size) {
  const n = size * size;
  const gray = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const p = i * 3;
    gray[i] = 0.2126 * rgb[p] + 0.7152 * rgb[p + 1] + 0.0722 * rgb[p + 2];
  }
  return gray;
}

function gaussianBlurGray(src, size, radius) {
  const sigma = Math.max(0.2, radius);
  const half = Math.max(1, Math.ceil(sigma * 3));
  const kernel = new Float32Array(half * 2 + 1);
  let sum = 0;
  for (let i = -half; i <= half; i++) {
    const w = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel[i + half] = w;
    sum += w;
  }
  for (let i = 0; i < kernel.length; i++) kernel[i] /= sum;

  const tmp = new Float32Array(size * size);
  const dst = new Float32Array(size * size);

  // Horizontal pass
  for (let y = 0; y < size; y++) {
    const row = y * size;
    for (let x = 0; x < size; x++) {
      let acc = 0;
      for (let k = -half; k <= half; k++) {
        const sx = clamp(x + k, 0, size - 1);
        acc += src[row + sx] * kernel[k + half];
      }
      tmp[row + x] = acc;
    }
  }

  // Vertical pass
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let acc = 0;
      for (let k = -half; k <= half; k++) {
        const sy = clamp(y + k, 0, size - 1);
        acc += tmp[sy * size + x] * kernel[k + half];
      }
      dst[y * size + x] = acc;
    }
  }
  return dst;
}

function percentile(arr, p) {
  const copy = Float32Array.from(arr);
  copy.sort();
  const idx = clamp(Math.floor((p / 100) * (copy.length - 1)), 0, copy.length - 1);
  return copy[idx];
}

function normalizeLighting(rgb, size) {
  const gray = luminance(rgb, size);
  const radius = Math.max(3.0, size * 0.04);
  const illum = gaussianBlurGray(gray, size, radius);
  const ref = percentile(illum, 50);

  const out = new Float32Array(rgb.length);
  const n = size * size;
  for (let i = 0; i < n; i++) {
    const gain = clamp(ref / Math.max(illum[i], 0.04), 0.4, 3.0);
    const p = i * 3;
    out[p] = clamp(rgb[p] * gain, 0, 1);
    out[p + 1] = clamp(rgb[p + 1] * gain, 0, 1);
    out[p + 2] = clamp(rgb[p + 2] * gain, 0, 1);
  }
  return out;
}

function makeSeamless(rgb, size, blendFraction = 0.1) {
  const out = Float32Array.from(rgb);
  const band = Math.max(1, Math.min(Math.floor(size / 2), Math.floor(size * blendFraction)));

  // Vertical edges (rows)
  for (let i = 0; i < band; i++) {
    const w = 0.25 * (1.0 + Math.cos((Math.PI * i) / band));
    const rowA = i * size * 3;
    const rowB = (size - 1 - i) * size * 3;
    for (let c = 0; c < size * 3; c++) {
      const a = out[rowA + c];
      const b = out[rowB + c];
      out[rowA + c] = (1 - w) * a + w * b;
      out[rowB + c] = (1 - w) * b + w * a;
    }
  }

  // Horizontal edges (columns)
  for (let y = 0; y < size; y++) {
    const row = y * size * 3;
    for (let i = 0; i < band; i++) {
      const w = 0.25 * (1.0 + Math.cos((Math.PI * i) / band));
      const idxA = row + i * 3;
      const idxB = row + (size - 1 - i) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const a = out[idxA + ch];
        const b = out[idxB + ch];
        out[idxA + ch] = (1 - w) * a + w * b;
        out[idxB + ch] = (1 - w) * b + w * a;
      }
    }
  }
  return out;
}

function generateHeight(rgb, size) {
  const gray = luminance(rgb, size);
  const smoothed = gaussianBlurGray(gray, size, 0.7);
  const blurred = gaussianBlurGray(smoothed, size, Math.max(3.0, size * 0.025));

  const n = size * size;
  const detail = new Float32Array(n);
  const absDetail = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const d = smoothed[i] - blurred[i];
    detail[i] = d;
    absDetail[i] = Math.abs(d);
  }
  const scale = Math.max(percentile(absDetail, 98), 0.03);
  const height = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    height[i] = 0.5 + 0.5 * Math.tanh(detail[i] / scale);
  }
  return height;
}

function generateNormal(height, size, strength = 8.0, tileable = true) {
  const out = new Float32Array(size * size * 3);
  const sample = (y, x) => {
    const sy = tileable ? (y + size) % size : clamp(y, 0, size - 1);
    const sx = tileable ? (x + size) % size : clamp(x, 0, size - 1);
    return height[sy * size + sx];
  };

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const gx =
        (sample(y - 1, x + 1) +
          2 * sample(y, x + 1) +
          sample(y + 1, x + 1) -
          sample(y - 1, x - 1) -
          2 * sample(y, x - 1) -
          sample(y + 1, x - 1)) /
        8;
      const gy =
        (sample(y + 1, x - 1) +
          2 * sample(y + 1, x) +
          sample(y + 1, x + 1) -
          sample(y - 1, x - 1) -
          2 * sample(y - 1, x) -
          sample(y - 1, x + 1)) /
        8;

      const nx = -strength * gx;
      const ny = strength * gy;
      const nz = 1.0;
      const len = Math.hypot(nx, ny, nz) || 1.0;

      const p = (y * size + x) * 3;
      out[p] = (nx / len) * 0.5 + 0.5;
      out[p + 1] = (ny / len) * 0.5 + 0.5;
      out[p + 2] = (nz / len) * 0.5 + 0.5;
    }
  }
  return out;
}

function generateRoughness(rgb, size, tileable = true) {
  const gray = luminance(rgb, size);
  const out = new Float32Array(size * size);
  const sample = (y, x) => {
    const sy = tileable ? (y + size) % size : clamp(y, 0, size - 1);
    const sx = tileable ? (x + size) % size : clamp(x, 0, size - 1);
    return gray[sy * size + sx];
  };

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let mean = 0;
      let meanSq = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const v = sample(y + dy, x + dx);
          mean += v / 9;
          meanSq += (v * v) / 9;
        }
      }
      const std = Math.sqrt(Math.max(meanSq - mean * mean, 0));
      out[y * size + x] = 0.35 + 0.5 * clamp(std / 0.12, 0, 1);
    }
  }
  return out;
}

function toUint8(floatArr) {
  const out = new Uint8Array(floatArr.length);
  for (let i = 0; i < floatArr.length; i++) {
    out[i] = Math.round(clamp(floatArr[i], 0, 1) * 255);
  }
  return out;
}

function canvasFromMap(u8, size, channels) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(size, size);
  const dst = imgData.data;
  const n = size * size;
  if (channels === 3) {
    for (let i = 0; i < n; i++) {
      dst[i * 4] = u8[i * 3];
      dst[i * 4 + 1] = u8[i * 3 + 1];
      dst[i * 4 + 2] = u8[i * 3 + 2];
      dst[i * 4 + 3] = 255;
    }
  } else {
    for (let i = 0; i < n; i++) {
      const v = u8[i];
      dst[i * 4] = v;
      dst[i * 4 + 1] = v;
      dst[i * 4 + 2] = v;
      dst[i * 4 + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);
  return canvas;
}

function canvasToPngBytes(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(async (blob) => {
      if (!blob) return reject(new Error("PNG encoding failed."));
      resolve(new Uint8Array(await blob.arrayBuffer()));
    }, "image/png");
  });
}

async function buildPreviewPng(canvases) {
  const side = 256;
  const label = 24;
  const preview = document.createElement("canvas");
  preview.width = side * 2;
  preview.height = (side + label) * 2;
  const ctx = preview.getContext("2d");
  ctx.fillStyle = "#202020";
  ctx.fillRect(0, 0, preview.width, preview.height);
  ctx.fillStyle = "#ffffff";
  ctx.font = "12px sans-serif";

  const order = ["albedo", "height", "normal", "roughness"];
  order.forEach((name, i) => {
    const x = (i % 2) * side;
    const y = Math.floor(i / 2) * (side + label);
    ctx.fillText(name.toUpperCase(), x + 8, y + 16);
    ctx.drawImage(canvases[name], x, y + label, side, side);
  });
  return canvasToPngBytes(preview);
}

// Minimal pure-JS uncompressed (STORE) ZIP packer with CRC32
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function buildZipBlob(entries) {
  // entries: Array<{ name: string, bytes: Uint8Array }>
  const encoder = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const { name, bytes } of entries) {
    const nameBytes = encoder.encode(name);
    const crc = crc32(bytes);
    const len = bytes.length;

    const local = new DataView(new ArrayBuffer(30 + nameBytes.length));
    local.setUint32(0, 0x04034b50, true);
    local.setUint16(4, 20, true);
    local.setUint16(6, 0, true);
    local.setUint16(8, 0, true); // STORE
    local.setUint16(10, 0, true);
    local.setUint16(12, 0, true);
    local.setUint32(14, crc, true);
    local.setUint32(18, len, true);
    local.setUint32(22, len, true);
    local.setUint16(26, nameBytes.length, true);
    local.setUint16(28, 0, true);
    new Uint8Array(local.buffer, 30).set(nameBytes);

    localParts.push(new Uint8Array(local.buffer), bytes);

    const central = new DataView(new ArrayBuffer(46 + nameBytes.length));
    central.setUint32(0, 0x02014b50, true);
    central.setUint16(4, 20, true);
    central.setUint16(6, 20, true);
    central.setUint16(8, 0, true);
    central.setUint16(10, 0, true);
    central.setUint16(12, 0, true);
    central.setUint16(14, 0, true);
    central.setUint32(16, crc, true);
    central.setUint32(20, len, true);
    central.setUint32(24, len, true);
    central.setUint16(28, nameBytes.length, true);
    central.setUint16(30, 0, true);
    central.setUint16(32, 0, true);
    central.setUint16(34, 0, true);
    central.setUint16(36, 0, true);
    central.setUint32(38, 0, true);
    central.setUint32(42, offset, true);
    new Uint8Array(central.buffer, 46).set(nameBytes);

    centralParts.push(new Uint8Array(central.buffer));
    offset += 30 + nameBytes.length + len;
  }

  let centralSize = 0;
  for (const part of centralParts) centralSize += part.length;

  const eocd = new DataView(new ArrayBuffer(22));
  eocd.setUint32(0, 0x06054b50, true);
  eocd.setUint16(4, 0, true);
  eocd.setUint16(6, 0, true);
  eocd.setUint16(8, entries.length, true);
  eocd.setUint16(10, entries.length, true);
  eocd.setUint32(12, centralSize, true);
  eocd.setUint32(16, offset, true);
  eocd.setUint16(20, 0, true);

  return new Blob([...localParts, ...centralParts, new Uint8Array(eocd.buffer)], {
    type: "application/zip",
  });
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load image: ${url}`));
    img.src = url;
  });
}

async function packClientMaterial(name, rawMaps, size, elapsedMs, settings = null) {
  const safeName = sanitizeName(name);
  const canvases = {
    albedo: canvasFromMap(rawMaps.albedo, size, 3),
    height: canvasFromMap(rawMaps.height, size, 1),
    normal: canvasFromMap(rawMaps.normal, size, 3),
    roughness: canvasFromMap(rawMaps.roughness, size, 1),
  };

  const pngBytes = {
    albedo: await canvasToPngBytes(canvases.albedo),
    height: await canvasToPngBytes(canvases.height),
    normal: await canvasToPngBytes(canvases.normal),
    roughness: await canvasToPngBytes(canvases.roughness),
    preview: await buildPreviewPng(canvases),
  };

  const mapUrls = {};
  for (const key of ["albedo", "height", "normal", "roughness"]) {
    mapUrls[key] = URL.createObjectURL(
      new Blob([pngBytes[key]], { type: "image/png" })
    );
  }

  const zipEntries = ["albedo", "height", "normal", "roughness", "preview"].map(
    (k) => ({ name: `${safeName}/${k}.png`, bytes: pngBytes[k] })
  );
  if (settings) {
    zipEntries.push({
      name: `${safeName}/material_settings.json`,
      bytes: new TextEncoder().encode(JSON.stringify(settings, null, 2)),
    });
  }
  const zipUrl = URL.createObjectURL(buildZipBlob(zipEntries));

  return {
    id: `local_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
    name: safeName,
    source: "session",
    size,
    elapsed_ms: Number(elapsedMs.toFixed(2)),
    maps: mapUrls,
    download_url: zipUrl,
    _rawMaps: rawMaps,
    _settings: settings,
  };
}

export async function generateMapsClient({
  imageUrl,
  name = "material",
  size = 512,
  crop = null,
  correctLighting = true,
  seamless = true,
  normalStrength = 8.0,
}) {
  const img = await loadImage(imageUrl);
  const start = performance.now();

  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  let sx = 0, sy = 0, sw = Math.min(w, h), sh = Math.min(w, h);
  if (crop && crop.length === 4) {
    sx = clamp(Math.round(crop[0]), 0, w - 1);
    sy = clamp(Math.round(crop[1]), 0, h - 1);
    const side = Math.max(1, Math.min(Math.round(crop[2] - crop[0]), w - sx, h - sy));
    sw = side;
    sh = side;
  } else {
    sx = Math.floor((w - sw) / 2);
    sy = Math.floor((h - sh) / 2);
  }

  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, size, size);
  const rgba = ctx.getImageData(0, 0, size, size).data;

  let rgb = new Float32Array(size * size * 3);
  for (let i = 0; i < size * size; i++) {
    rgb[i * 3] = rgba[i * 4] / 255;
    rgb[i * 3 + 1] = rgba[i * 4 + 1] / 255;
    rgb[i * 3 + 2] = rgba[i * 4 + 2] / 255;
  }

  if (correctLighting) rgb = normalizeLighting(rgb, size);
  if (seamless) rgb = makeSeamless(rgb, size);

  const height = generateHeight(rgb, size);
  const normal = generateNormal(height, size, normalStrength, seamless);
  const roughness = generateRoughness(rgb, size, seamless);

  const rawMaps = {
    albedo: toUint8(rgb),
    height: toUint8(height),
    normal: toUint8(normal),
    roughness: toUint8(roughness),
  };
  const elapsed = performance.now() - start;
  return packClientMaterial(name, rawMaps, size, elapsed);
}

async function readRawMapsFromMaterial(material) {
  if (material._rawMaps) {
    return { rawMaps: material._rawMaps, size: material.size };
  }
  const [albedoImg, heightImg, normalImg, roughImg] = await Promise.all([
    loadImage(material.maps.albedo),
    loadImage(material.maps.height),
    loadImage(material.maps.normal),
    loadImage(material.maps.roughness),
  ]);
  const size = albedoImg.naturalWidth || 512;
  const read = (img, channels) => {
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0, size, size);
    const rgba = ctx.getImageData(0, 0, size, size).data;
    const out = new Uint8Array(size * size * channels);
    if (channels === 3) {
      for (let i = 0; i < size * size; i++) {
        out[i * 3] = rgba[i * 4];
        out[i * 3 + 1] = rgba[i * 4 + 1];
        out[i * 3 + 2] = rgba[i * 4 + 2];
      }
    } else {
      for (let i = 0; i < size * size; i++) {
        out[i] = rgba[i * 4];
      }
    }
    return out;
  };
  return {
    size,
    rawMaps: {
      albedo: read(albedoImg, 3),
      height: read(heightImg, 1),
      normal: read(normalImg, 3),
      roughness: read(roughImg, 1),
    },
  };
}

export async function bakeMapsClient(material, params) {
  const { rawMaps, size } = await readRawMapsFromMaterial(material);
  const start = performance.now();
  const n = size * size;

  // 1. Albedo color adjustments (matches shaders.js adjustAlbedoColor)
  const albedoOut = new Uint8Array(n * 3);
  const wb = params.white_balance ?? 0;
  const wbR = 1.0 + wb * 0.25;
  const wbG = 1.0 + wb * 0.04;
  const wbB = 1.0 - wb * 0.25;
  const hueRad = ((params.hue ?? 0) * Math.PI) / 180;
  const doHue = Math.abs(hueRad) > 1e-4;
  const cosA = Math.cos(hueRad);
  const sinA = Math.sin(hueRad);
  const k = 0.57735027;
  const sat = params.saturation ?? 1.0;
  const bright = params.brightness ?? 1.0;
  const con = params.contrast ?? 1.0;

  for (let i = 0; i < n; i++) {
    const p = i * 3;
    let r = clamp((rawMaps.albedo[p] / 255) * wbR, 0, 1);
    let g = clamp((rawMaps.albedo[p + 1] / 255) * wbG, 0, 1);
    let b = clamp((rawMaps.albedo[p + 2] / 255) * wbB, 0, 1);

    if (doHue) {
      const dot = k * (r + g + b);
      const cx = k * (b - g);
      const cy = k * (r - b);
      const cz = k * (g - r);
      r = clamp(r * cosA + cx * sinA + k * dot * (1 - cosA), 0, 1);
      g = clamp(g * cosA + cy * sinA + k * dot * (1 - cosA), 0, 1);
      b = clamp(b * cosA + cz * sinA + k * dot * (1 - cosA), 0, 1);
    }

    const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    r = clamp(luma + (r - luma) * sat, 0, 1);
    g = clamp(luma + (g - luma) * sat, 0, 1);
    b = clamp(luma + (b - luma) * sat, 0, 1);

    r = clamp((clamp(r * bright, 0, 1) - 0.5) * con + 0.5, 0, 1);
    g = clamp((clamp(g * bright, 0, 1) - 0.5) * con + 0.5, 0, 1);
    b = clamp((clamp(b * bright, 0, 1) - 0.5) * con + 0.5, 0, 1);

    albedoOut[p] = Math.round(r * 255);
    albedoOut[p + 1] = Math.round(g * 255);
    albedoOut[p + 2] = Math.round(b * 255);
  }

  // 2. Height
  const heightOut = new Uint8Array(n);
  const hRatio = (params.height_intensity ?? 0.06) / 0.06;
  for (let i = 0; i < n; i++) {
    const h = rawMaps.height[i] / 255;
    heightOut[i] = Math.round(clamp(0.5 + (h - 0.5) * hRatio, 0, 1) * 255);
  }

  // 3. Roughness
  const roughOut = new Uint8Array(n);
  const rScale = params.roughness_scale ?? 1.0;
  const rOff = params.roughness_offset ?? 0.0;
  for (let i = 0; i < n; i++) {
    const r = rawMaps.roughness[i] / 255;
    roughOut[i] = Math.round(clamp(r * rScale + rOff, 0.04, 1.0) * 255);
  }

  // 4. Normal
  const normalOut = new Uint8Array(n * 3);
  const nStr = params.normal_intensity ?? 1.0;
  for (let i = 0; i < n; i++) {
    const p = i * 3;
    const nx = ((rawMaps.normal[p] / 255) * 2 - 1) * nStr;
    const ny = ((rawMaps.normal[p + 1] / 255) * 2 - 1) * nStr;
    const nz = (rawMaps.normal[p + 2] / 255) * 2 - 1;
    const len = Math.hypot(nx, ny, nz) || 1.0;
    normalOut[p] = Math.round(clamp((nx / len) * 0.5 + 0.5, 0, 1) * 255);
    normalOut[p + 1] = Math.round(clamp((ny / len) * 0.5 + 0.5, 0, 1) * 255);
    normalOut[p + 2] = Math.round(clamp((nz / len) * 0.5 + 0.5, 0, 1) * 255);
  }

  const elapsed = performance.now() - start;
  const baseName = material.name || "material";
  const bakedName = params.name || (baseName.endsWith("_baked") ? baseName : `${baseName}_baked`);
  const settings = {
    baked_from: baseName,
    baked_roughness_scale: rScale,
    baked_roughness_offset: rOff,
    baked_normal_intensity: nStr,
    baked_height_intensity: params.height_intensity ?? 0.06,
    baked_white_balance: wb,
    baked_hue: params.hue ?? 0,
    baked_saturation: sat,
    baked_brightness: bright,
    baked_contrast: con,
    uv_scale: params.uv_scale ?? 1.0,
    metallic: params.metallic ?? 0.0,
  };

  return packClientMaterial(
    bakedName,
    { albedo: albedoOut, height: heightOut, normal: normalOut, roughness: roughOut },
    size,
    elapsed,
    settings
  );
}

export async function buildZipUrlForPreset(material) {
  const { rawMaps, size } = await readRawMapsFromMaterial(material);
  const packed = await packClientMaterial(material.name, rawMaps, size, 0);
  return packed.download_url;
}
