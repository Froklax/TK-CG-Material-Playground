// Main application controller connecting the WebGL2 PBRRenderer, SquareCropper,
// and Person 1's Python texture generation pipeline backend.

import {
  bakeMapsClient,
  buildZipUrlForPreset,
  generateMapsClient,
} from "./client_pipeline.js";
import { SquareCropper } from "./cropper.js";
import { PBRRenderer } from "./renderer.js";

const $ = (id) => document.getElementById(id);

let renderer = null;
let cropper = null;
let useServer = true;
let staticPresetData = { textures: [], inputs: [] };
const localSavedMaterials = [];

async function detectBackend() {
  try {
    const res = await fetch("./api/health", { cache: "no-store" });
    if (res.ok) {
      const data = await res.json();
      if (data && data.status === "ok") {
        useServer = true;
        return;
      }
    }
  } catch {
    // No Python backend reachable -> static mode (e.g. GitHub Pages)
  }
  useServer = false;
  $("btnSaveOutputs").textContent = "Save to library";
}

// Active pipeline source (either an uploaded data URL or a sample filename in inputs/)
const photoSource = {
  type: null, // "upload" | "sample"
  imageData: null,
  sampleFilename: null,
  defaultName: "",
};

// Active loaded material metadata
let activeMaterial = null;

const NEUTRAL_MATERIAL = {
  roughnessScale: 1.0,
  roughnessOffset: 0.0,
  normalIntensity: 1.0,
  heightIntensity: 0.06,
  heightMode: "both",
  uvScale: 1.0,
  metallic: 0.0,
  whiteBalance: 0.0,
  hue: 0.0,
  saturation: 1.0,
  brightness: 1.0,
  contrast: 1.0,
};

// Undo / Redo snapshot history
const MAX_HISTORY = 80;
const undoStack = [];
const redoStack = [];
let isRestoringHistory = false;

function captureSnapshot() {
  const s = renderer.state;
  return {
    shape: s.shape,
    viewMode: s.viewMode,
    unlit: s.unlit,
    showWireframe: s.showWireframe,
    showGrid: s.showGrid,
    showLightGizmos: s.showLightGizmos,
    interactionMode: s.interactionMode,
    autoRotate: s.autoRotate,
    animateKeyLight: s.animateKeyLight,
    invertRotateX: s.invertRotateX,
    invertRotateY: s.invertRotateY,
    globalAxisRotate: s.globalAxisRotate,
    ambientIntensity: s.ambientIntensity,
    exposure: s.exposure,
    selectedLight: s.selectedLight,
    material: { ...s.material },
    enabledMaps: { ...s.enabledMaps },
    lights: s.lights.map((l) => ({ ...l })),
    object: { ...s.object },
    objectMatrix: Array.from(s.objectMatrix),
    activeMaterial: activeMaterial
      ? {
          id: activeMaterial.id,
          name: activeMaterial.name,
          source: activeMaterial.source,
          size: activeMaterial.size,
          maps: { ...activeMaterial.maps },
          download_url: activeMaterial.download_url,
        }
      : null,
    materialNameInput: $("materialNameInput").value,
  };
}

function updateHistoryButtons() {
  $("btnUndo").disabled = undoStack.length <= 1;
  $("btnRedo").disabled = redoStack.length === 0;
}

function pushHistory() {
  if (isRestoringHistory || !renderer) return;
  const snap = captureSnapshot();
  const serialized = JSON.stringify(snap);
  if (undoStack.length > 0 && undoStack[undoStack.length - 1].key === serialized) {
    return;
  }
  undoStack.push({ snap, key: serialized });
  if (undoStack.length > MAX_HISTORY) {
    undoStack.shift();
  }
  redoStack.length = 0;
  updateHistoryButtons();
}

async function restoreSnapshot(snap) {
  isRestoringHistory = true;
  try {
    const s = renderer.state;
    s.shape = snap.shape;
    s.viewMode = Number(snap.viewMode || 0);
    s.unlit = Boolean(snap.unlit);
    s.showWireframe = snap.showWireframe;
    s.showGrid = snap.showGrid;
    s.showLightGizmos = snap.showLightGizmos;
    s.interactionMode = snap.interactionMode;
    s.autoRotate = snap.autoRotate;
    s.animateKeyLight = snap.animateKeyLight;
    s.invertRotateX = snap.invertRotateX;
    s.invertRotateY = snap.invertRotateY;
    s.globalAxisRotate = snap.globalAxisRotate;
    s.ambientIntensity = snap.ambientIntensity;
    s.exposure = snap.exposure;
    s.selectedLight = snap.selectedLight;
    Object.assign(s.material, snap.material);
    Object.assign(s.enabledMaps, snap.enabledMaps);
    s.lights = snap.lights.map((l) => ({ ...l }));
    Object.assign(s.object, snap.object);
    s.objectMatrix = new Float32Array(snap.objectMatrix);

    // Sync toolbar & checkboxes
    document.querySelectorAll("#shapeSelector .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.shape === s.shape);
    });
    $("viewModeSelect").value = String(s.viewMode);
    syncLightingModeUI(s.unlit);
    $("toggleWireframe").classList.toggle("active", s.showWireframe);
    $("toggleGrid").classList.toggle("active", s.showGrid);
    $("toggleGizmos").classList.toggle("active", s.showLightGizmos);
    syncInteractionModeUI(s.interactionMode);

    $("ctrlAnimateLight").checked = s.animateKeyLight;
    $("ctrlAmbient").value = s.ambientIntensity;
    $("ctrlAmbientVal").textContent = s.ambientIntensity.toFixed(2);
    $("ctrlExposure").value = s.exposure;
    $("ctrlExposureVal").textContent = s.exposure.toFixed(2);
    $("ctrlAutoRotate").checked = s.autoRotate;
    $("ctrlGlobalAxis").checked = s.globalAxisRotate;
    $("ctrlInvertX").checked = s.invertRotateX;
    $("ctrlInvertY").checked = s.invertRotateY;
    $("materialNameInput").value = snap.materialNameInput || "";

    syncMaterialControlsFromState();
    syncLightControlsFromState(s.selectedLight);
    syncObjectControlsFromState(s.object);
    syncMapCardSelection();

    const prevKey = activeMaterial
      ? `${activeMaterial.source}:${activeMaterial.id}`
      : "";
    const nextKey = snap.activeMaterial
      ? `${snap.activeMaterial.source}:${snap.activeMaterial.id}`
      : "";
    if (snap.activeMaterial && prevKey !== nextKey) {
      await applyMaterial(snap.activeMaterial);
    }

    updateAllResetButtons();
    updateBakeButtonState();
  } finally {
    isRestoringHistory = false;
    updateHistoryButtons();
  }
}

async function undo() {
  if (undoStack.length <= 1) return;
  const current = undoStack.pop();
  redoStack.push(current);
  await restoreSnapshot(undoStack[undoStack.length - 1].snap);
}

async function redo() {
  if (redoStack.length === 0) return;
  const next = redoStack.pop();
  undoStack.push(next);
  await restoreSnapshot(next.snap);
}

function updateBakeButtonState() {
  const btn = $("btnBakeMaterial");
  if (!btn || !renderer) return;
  if (!activeMaterial) {
    btn.disabled = true;
    return;
  }
  const m = renderer.state.material;
  const isNeutral =
    Math.abs(m.roughnessScale - NEUTRAL_MATERIAL.roughnessScale) < 1e-4 &&
    Math.abs(m.roughnessOffset - NEUTRAL_MATERIAL.roughnessOffset) < 1e-4 &&
    Math.abs(m.normalIntensity - NEUTRAL_MATERIAL.normalIntensity) < 1e-4 &&
    Math.abs(m.heightIntensity - NEUTRAL_MATERIAL.heightIntensity) < 1e-4 &&
    m.heightMode === NEUTRAL_MATERIAL.heightMode &&
    Math.abs(m.uvScale - NEUTRAL_MATERIAL.uvScale) < 1e-4 &&
    Math.abs(m.metallic - NEUTRAL_MATERIAL.metallic) < 1e-4 &&
    Math.abs(m.whiteBalance - NEUTRAL_MATERIAL.whiteBalance) < 1e-4 &&
    Math.abs(m.hue - NEUTRAL_MATERIAL.hue) < 1e-4 &&
    Math.abs(m.saturation - NEUTRAL_MATERIAL.saturation) < 1e-4 &&
    Math.abs(m.brightness - NEUTRAL_MATERIAL.brightness) < 1e-4 &&
    Math.abs(m.contrast - NEUTRAL_MATERIAL.contrast) < 1e-4;
  btn.disabled = isNeutral;
}

// Per-setting reset button entries populated on init
const resetEntries = [];

function valuesDiffer(el, defaultVal) {
  if (el.type === "checkbox") {
    return el.checked !== Boolean(defaultVal);
  }
  if (el.type === "range" || el.type === "number") {
    return Math.abs(Number(el.value) - Number(defaultVal)) > 1e-4;
  }
  if (el.type === "color") {
    return el.value.toLowerCase() !== String(defaultVal).toLowerCase();
  }
  return String(el.value) !== String(defaultVal);
}

function setControlValue(el, val) {
  if (el.type === "checkbox") {
    el.checked = Boolean(val);
    el.dispatchEvent(new Event("change", { bubbles: true }));
  } else if (el.tagName === "SELECT") {
    el.value = String(val);
    el.dispatchEvent(new Event("change", { bubbles: true }));
  } else {
    el.value = String(val);
    el.dispatchEvent(new Event("input", { bubbles: true }));
  }
}

function updateAllResetButtons() {
  for (const entry of resetEntries) {
    const isDirty = entry.controls.some(({ el, getDefault }) =>
      valuesDiffer(el, getDefault())
    );
    entry.btn.classList.toggle("dirty", isDirty);
  }
}

function initSettingResets() {
  const defaultLights = renderer.state.lights.map((l) => ({ ...l }));

  const register = (controlSpecs, containerEl = null) => {
    const controls = controlSpecs.map(({ id, getDefault }) => ({
      el: $(id),
      getDefault,
    }));
    if (controls.some((c) => !c.el)) return;

    let host = containerEl;
    if (!host) {
      const first = controls[0].el;
      host = first.closest(".row");
      if (!host) {
        // Wrap standalone checkbox labels so the reset icon sits neatly on the right
        const label = first.closest("label.check");
        if (label && label.parentNode) {
          host = document.createElement("div");
          host.className = "check-row";
          label.parentNode.insertBefore(host, label);
          host.appendChild(label);
        }
      }
    }
    if (!host) return;

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "reset-btn";
    btn.textContent = "↺";
    btn.title = "Reset to default";
    btn.setAttribute("aria-label", "Reset to default");

    btn.addEventListener("click", () => {
      for (const { el, getDefault } of controls) {
        setControlValue(el, getDefault());
      }
      updateAllResetButtons();
      updateBakeButtonState();
      pushHistory();
    });

    host.appendChild(btn);

    for (const { el } of controls) {
      el.addEventListener("input", updateAllResetButtons);
      el.addEventListener("change", updateAllResetButtons);
    }

    resetEntries.push({ controls, btn });
  };

  // Pipeline settings
  register([{ id: "pipelineSize", getDefault: () => "512" }]);
  register([{ id: "pipelineNormalStrength", getDefault: () => 8.0 }]);
  register([{ id: "optCorrectLighting", getDefault: () => true }]);
  register([{ id: "optSeamless", getDefault: () => true }]);

  // Material settings
  register([{ id: "ctrlRoughnessScale", getDefault: () => NEUTRAL_MATERIAL.roughnessScale }]);
  register([{ id: "ctrlRoughnessOffset", getDefault: () => NEUTRAL_MATERIAL.roughnessOffset }]);
  register([{ id: "ctrlNormalIntensity", getDefault: () => NEUTRAL_MATERIAL.normalIntensity }]);
  register([{ id: "ctrlHeightIntensity", getDefault: () => NEUTRAL_MATERIAL.heightIntensity }]);
  register([{ id: "ctrlHeightMode", getDefault: () => NEUTRAL_MATERIAL.heightMode }]);
  register([{ id: "ctrlUvScale", getDefault: () => NEUTRAL_MATERIAL.uvScale }]);
  register([{ id: "ctrlMetallic", getDefault: () => NEUTRAL_MATERIAL.metallic }]);
  register([{ id: "ctrlWhiteBalance", getDefault: () => NEUTRAL_MATERIAL.whiteBalance }]);
  register([{ id: "ctrlHue", getDefault: () => NEUTRAL_MATERIAL.hue }]);
  register([{ id: "ctrlSaturation", getDefault: () => NEUTRAL_MATERIAL.saturation }]);
  register([{ id: "ctrlBrightness", getDefault: () => NEUTRAL_MATERIAL.brightness }]);
  register([{ id: "ctrlContrast", getDefault: () => NEUTRAL_MATERIAL.contrast }]);

  // Selected light settings (compared against the selected light's own defaults)
  const curDefaultLight = () => defaultLights[renderer.state.selectedLight];
  register([
    { id: "ctrlLightEnabled", getDefault: () => curDefaultLight().enabled },
    { id: "ctrlLightColor", getDefault: () => curDefaultLight().color },
  ]);
  register([{ id: "ctrlLightIntensity", getDefault: () => curDefaultLight().intensity }]);
  register([{ id: "ctrlLightAzimuth", getDefault: () => curDefaultLight().azimuth }]);
  register([{ id: "ctrlLightElevation", getDefault: () => curDefaultLight().elevation }]);
  register([{ id: "ctrlLightDistance", getDefault: () => curDefaultLight().distance }]);

  // Global lighting
  register([{ id: "ctrlAnimateLight", getDefault: () => false }]);
  register([{ id: "ctrlAmbient", getDefault: () => 0.55 }]);
  register([{ id: "ctrlExposure", getDefault: () => 1.15 }]);

  // Object settings
  register([{ id: "ctrlObjYaw", getDefault: () => 0 }]);
  register([{ id: "ctrlObjPitch", getDefault: () => 0 }]);
  register([{ id: "ctrlObjRoll", getDefault: () => 0 }]);
  register([{ id: "ctrlAutoRotate", getDefault: () => false }]);
  register([{ id: "ctrlGlobalAxis", getDefault: () => false }]);
  register([{ id: "ctrlInvertX", getDefault: () => false }]);
  register([{ id: "ctrlInvertY", getDefault: () => false }]);

  updateAllResetButtons();
}

function setStatus(el, message, kind = "") {
  el.textContent = message;
  el.className = "status-line" + (kind ? ` ${kind}` : "");
}

function syncLightSwatches() {
  renderer.state.lights.forEach((light, i) => {
    const sw = $(`swatch${i}`);
    if (sw) {
      sw.style.background = light.enabled ? light.color : "#444";
      sw.style.opacity = light.enabled ? "1" : "0.45";
    }
  });
}

function syncLightControlsFromState(index) {
  const light = renderer.state.lights[index];
  renderer.state.selectedLight = index;

  document.querySelectorAll("#lightTabs .light-tab").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.light) === index);
  });

  $("selectedLightLabel").textContent = "On";
  $("ctrlLightEnabled").checked = light.enabled;
  $("ctrlLightColor").value = light.color;

  $("ctrlLightIntensity").value = light.intensity;
  $("ctrlLightIntensityVal").textContent = Number(light.intensity).toFixed(1);

  $("ctrlLightAzimuth").value = Math.round(light.azimuth);
  $("ctrlLightAzimuthVal").textContent = `${Math.round(light.azimuth)}°`;

  $("ctrlLightElevation").value = Math.round(light.elevation);
  $("ctrlLightElevationVal").textContent = `${Math.round(light.elevation)}°`;

  $("ctrlLightDistance").value = light.distance;
  $("ctrlLightDistanceVal").textContent = Number(light.distance).toFixed(1);

  syncLightSwatches();
  updateAllResetButtons();
}

function syncObjectControlsFromState(obj) {
  const yaw = Math.round(obj.yaw);
  const pitch = Math.round(obj.pitch);
  const roll = Math.round(obj.roll);
  $("ctrlObjYaw").value = yaw;
  $("ctrlObjYawVal").textContent = `${yaw}°`;
  $("ctrlObjPitch").value = pitch;
  $("ctrlObjPitchVal").textContent = `${pitch}°`;
  $("ctrlObjRoll").value = roll;
  $("ctrlObjRollVal").textContent = `${roll}°`;
  updateAllResetButtons();
}

function syncMaterialControlsFromState() {
  const m = renderer.state.material;
  $("ctrlRoughnessScale").value = m.roughnessScale;
  $("ctrlRoughnessScaleVal").textContent = m.roughnessScale.toFixed(2);
  $("ctrlRoughnessOffset").value = m.roughnessOffset;
  $("ctrlRoughnessOffsetVal").textContent = m.roughnessOffset.toFixed(2);
  $("ctrlNormalIntensity").value = m.normalIntensity;
  $("ctrlNormalIntensityVal").textContent = m.normalIntensity.toFixed(2);
  $("ctrlHeightIntensity").value = m.heightIntensity;
  $("ctrlHeightIntensityVal").textContent = m.heightIntensity.toFixed(3);
  $("ctrlHeightMode").value = m.heightMode;
  $("ctrlUvScale").value = m.uvScale;
  $("ctrlUvScaleVal").textContent = `${m.uvScale.toFixed(1)}×`;
  $("ctrlMetallic").value = m.metallic;
  $("ctrlMetallicVal").textContent = m.metallic.toFixed(2);
  $("ctrlWhiteBalance").value = m.whiteBalance;
  $("ctrlWhiteBalanceVal").textContent = m.whiteBalance.toFixed(2);
  $("ctrlHue").value = Math.round(m.hue);
  $("ctrlHueVal").textContent = `${Math.round(m.hue)}°`;
  $("ctrlSaturation").value = m.saturation;
  $("ctrlSaturationVal").textContent = m.saturation.toFixed(2);
  $("ctrlBrightness").value = m.brightness;
  $("ctrlBrightnessVal").textContent = m.brightness.toFixed(2);
  $("ctrlContrast").value = m.contrast;
  $("ctrlContrastVal").textContent = m.contrast.toFixed(2);
  updateAllResetButtons();
  updateBakeButtonState();
}

function syncInteractionModeUI(mode) {
  document
    .querySelectorAll("#interactionModeSelector .seg-btn")
    .forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
}

function syncLightingModeUI(unlit) {
  document
    .querySelectorAll("#lightingModeSelector .seg-btn")
    .forEach((b) =>
      b.classList.toggle("active", (b.dataset.unlit === "true") === Boolean(unlit))
    );
}

function syncMapCardSelection() {
  document.querySelectorAll(".map-card").forEach((card) => {
    const key = card.dataset.map;
    if (key) {
      card.classList.toggle("active", Boolean(renderer.state.enabledMaps[key]));
    }
  });
}

function withCacheBust(url, token) {
  if (!url || url.startsWith("blob:") || url.startsWith("data:")) return url;
  return `${url}${url.includes("?") ? "&" : "?"}t=${token}`;
}

async function applyMaterial(material) {
  activeMaterial = material;
  const cacheBust = Date.now();
  const urls = {
    albedo: withCacheBust(material.maps.albedo, cacheBust),
    height: withCacheBust(material.maps.height, cacheBust),
    normal: withCacheBust(material.maps.normal, cacheBust),
    roughness: withCacheBust(material.maps.roughness, cacheBust),
  };

  $("thumbAlbedo").src = urls.albedo;
  $("thumbHeight").src = urls.height;
  $("thumbNormal").src = urls.normal;
  $("thumbRoughness").src = urls.roughness;

  $("hudMaterialName").textContent = material.name;
  $("materialNameInput").value = material.name || "";
  $("hudResolution").textContent = material.size
    ? `${material.size} × ${material.size}`
    : "Texture";

  // Enable/disable export buttons
  const canSave = material.source === "session";
  $("btnSaveOutputs").disabled = !canSave;

  const dl = $("btnDownloadZip");
  dl.classList.remove("downloaded");
  if (material.download_url) {
    dl.href = material.download_url;
    dl.download = `${material.name || "material"}_textures.zip`;
    dl.classList.remove("disabled");
  } else if (!useServer) {
    dl.href = "#";
    dl.download = `${material.name || "material"}_textures.zip`;
    dl.classList.remove("disabled");
  } else {
    dl.href = "#";
    dl.classList.add("disabled");
  }

  // Highlight matching preset button
  document.querySelectorAll("#presetList .preset-btn").forEach((btn) => {
    btn.classList.toggle(
      "active",
      material.source === "preset" && btn.dataset.presetId === material.id
    );
  });

  await renderer.loadTextureSet(urls);
  updateBakeButtonState();
}

async function refreshPresets(loadFirstIfEmpty = false) {
  let data;
  if (useServer) {
    const res = await fetch("./api/presets");
    if (!res.ok) throw new Error("Failed to load presets from backend.");
    data = await res.json();
  } else {
    if (
      staticPresetData.textures.length === 0 &&
      staticPresetData.inputs.length === 0
    ) {
      const res = await fetch("./presets.json");
      if (!res.ok) throw new Error("Failed to load static presets.json.");
      staticPresetData = await res.json();
    }
    data = {
      textures: [...staticPresetData.textures, ...localSavedMaterials],
      inputs: staticPresetData.inputs,
    };
  }

  const presetList = $("presetList");
  presetList.innerHTML = "";
  $("presetCount").textContent = String(data.textures.length);

  if (data.textures.length === 0) {
    presetList.innerHTML =
      '<div class="note">Nothing in outputs/textures yet.</div>';
  } else {
    for (const tex of data.textures) {
      const row = document.createElement("div");
      row.className = "preset-item";

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      btn.dataset.presetId = tex.id;
      if (
        activeMaterial &&
        activeMaterial.source === "preset" &&
        activeMaterial.id === tex.id
      ) {
        btn.classList.add("active");
      }
      btn.innerHTML = `
        <img class="preset-thumb" src="${tex.maps.albedo}" alt="${tex.name}" />
        <span class="preset-name" title="${tex.name}">${tex.name}</span>
      `;
      btn.addEventListener("click", async () => {
        setStatus($("exportStatus"), "");
        setStatus($("bakeStatus"), "");
        await applyMaterial(tex);
        pushHistory();
      });

      row.appendChild(btn);

      if (useServer || tex._localSaved) {
        const del = document.createElement("button");
        del.type = "button";
        del.className = "preset-del";
        del.innerHTML =
          '<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true"><path d="M6 19c0 1.1.9 2 2 2h8c1.1 0 2-.9 2-2V7H6v12zM19 4h-3.5l-1-1h-5l-1 1H5v2h14V4z"/></svg>';
        del.title = useServer
          ? `Delete "${tex.name}" and its output folder`
          : `Remove "${tex.name}" from session library`;
        del.setAttribute("aria-label", `Delete ${tex.name}`);
        del.addEventListener("click", async (e) => {
          e.stopPropagation();
          const msg = useServer
            ? `Delete "${tex.name}" and its folder in outputs/textures/${tex.id}/?`
            : `Remove "${tex.name}" from the session library?`;
          if (!confirm(msg)) return;
          try {
            if (useServer) {
              const resp = await fetch(
                `./api/textures/${encodeURIComponent(tex.id)}`,
                { method: "DELETE" }
              );
              const body = await resp.json();
              if (!resp.ok) throw new Error(body.error || "Delete failed.");
            } else {
              const idx = localSavedMaterials.findIndex((m) => m.id === tex.id);
              if (idx !== -1) localSavedMaterials.splice(idx, 1);
            }

            const wasActive =
              activeMaterial &&
              activeMaterial.source === "preset" &&
              activeMaterial.id === tex.id;
            if (wasActive) {
              activeMaterial = null;
            }
            await refreshPresets(wasActive);
            setStatus($("exportStatus"), `Deleted ${tex.name}`);
          } catch (err) {
            setStatus($("exportStatus"), err.message, "error");
          }
        });
        row.appendChild(del);
      }

      presetList.appendChild(row);
    }
  }

  // Populate sample inputs selector
  const select = $("sampleInputSelect");
  const prevValue = select.value;
  select.innerHTML = '<option value="">—</option>';
  for (const inp of data.inputs) {
    const opt = document.createElement("option");
    opt.value = inp.filename;
    opt.textContent = inp.filename;
    opt.dataset.url = inp.url;
    opt.dataset.stem = inp.name;
    select.appendChild(opt);
  }
  if (prevValue) select.value = prevValue;

  if (loadFirstIfEmpty && !activeMaterial && data.textures.length > 0) {
    // Prefer "wood" if available, otherwise first preset
    const preferred =
      data.textures.find((t) => t.name === "wood") || data.textures[0];
    await applyMaterial(preferred);
  }
}

function loadPhotoIntoCropper(srcUrl, sourceInfo) {
  const img = new Image();
  img.onload = () => {
    photoSource.type = sourceInfo.type;
    photoSource.imageData = sourceInfo.imageData || null;
    photoSource.sampleFilename = sourceInfo.sampleFilename || null;
    photoSource.sampleUrl = sourceInfo.sampleUrl || srcUrl;
    photoSource.defaultName = sourceInfo.defaultName || "custom_material";

    $("materialNameInput").value = photoSource.defaultName;
    $("cropperContainer").classList.remove("hidden");
    cropper.setImage(img);
    $("btnGenerate").disabled = false;
    setStatus(
      $("pipelineStatus"),
      `${img.naturalWidth}×${img.naturalHeight} image loaded`
    );
  };
  img.onerror = () => {
    setStatus($("pipelineStatus"), "Could not decode selected image.", "error");
  };
  img.src = srcUrl;
}

function handleUploadedFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const stem = file.name.replace(/\.[^/.]+$/, "") || "uploaded_material";
    $("sampleInputSelect").value = "";
    loadPhotoIntoCropper(reader.result, {
      type: "upload",
      imageData: reader.result,
      defaultName: stem,
    });
  };
  reader.readAsDataURL(file);
}

async function runGenerationPipeline() {
  if (!photoSource.type) return;

  const btn = $("btnGenerate");
  btn.disabled = true;
  btn.textContent = "Working…";
  setStatus($("pipelineStatus"), "Generating…");
  setStatus($("exportStatus"), "");

  try {
    let data;
    if (useServer) {
      const payload = {
        name: $("materialNameInput").value.trim() || photoSource.defaultName,
        size: Number($("pipelineSize").value),
        crop: cropper.getCropRect(),
        correct_lighting: $("optCorrectLighting").checked,
        seamless: $("optSeamless").checked,
        normal_strength: Number($("pipelineNormalStrength").value),
        save_to_disk: false,
      };

      if (photoSource.type === "upload") {
        payload.image_data = photoSource.imageData;
      } else {
        payload.source_input = photoSource.sampleFilename;
      }

      const res = await fetch("./api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Generation failed.");
      }
    } else {
      const imageUrl =
        photoSource.type === "upload"
          ? photoSource.imageData
          : photoSource.sampleUrl;
      data = await generateMapsClient({
        imageUrl,
        name: $("materialNameInput").value.trim() || photoSource.defaultName,
        size: Number($("pipelineSize").value),
        crop: cropper.getCropRect(),
        correctLighting: $("optCorrectLighting").checked,
        seamless: $("optSeamless").checked,
        normalStrength: Number($("pipelineNormalStrength").value),
      });
    }

    await applyMaterial(data);
    pushHistory();
    setStatus(
      $("pipelineStatus"),
      `Done (${data.size}px, ${data.elapsed_ms} ms)`,
      "success"
    );
  } catch (err) {
    setStatus($("pipelineStatus"), err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate";
  }
}

async function bakeParametersToMaterial() {
  if (!activeMaterial) return;
  const btn = $("btnBakeMaterial");
  btn.disabled = true;
  btn.textContent = "Baking…";
  setStatus($("bakeStatus"), "Baking roughness & normal maps…");

  try {
    const m = renderer.state.material;
    const baseName = activeMaterial.name || "material";
    const bakedName = baseName.endsWith("_baked") ? baseName : `${baseName}_baked`;

    const params = {
      name: bakedName,
      roughness_scale: m.roughnessScale,
      roughness_offset: m.roughnessOffset,
      normal_intensity: m.normalIntensity,
      height_intensity: m.heightIntensity,
      uv_scale: m.uvScale,
      metallic: m.metallic,
      white_balance: m.whiteBalance,
      hue: m.hue,
      saturation: m.saturation,
      brightness: m.brightness,
      contrast: m.contrast,
    };

    let data;
    if (useServer) {
      const res = await fetch("./api/bake", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source: activeMaterial.source,
          id: activeMaterial.id,
          ...params,
        }),
      });
      data = await res.json();
      if (!res.ok) throw new Error(data.error || "Bake failed.");
    } else {
      data = await bakeMapsClient(activeMaterial, params);
    }

    // Reset baked parameters to neutral so the shader doesn't double-apply them
    renderer.state.material.roughnessScale = NEUTRAL_MATERIAL.roughnessScale;
    renderer.state.material.roughnessOffset = NEUTRAL_MATERIAL.roughnessOffset;
    renderer.state.material.normalIntensity = NEUTRAL_MATERIAL.normalIntensity;
    renderer.state.material.heightIntensity = NEUTRAL_MATERIAL.heightIntensity;
    renderer.state.material.whiteBalance = NEUTRAL_MATERIAL.whiteBalance;
    renderer.state.material.hue = NEUTRAL_MATERIAL.hue;
    renderer.state.material.saturation = NEUTRAL_MATERIAL.saturation;
    renderer.state.material.brightness = NEUTRAL_MATERIAL.brightness;
    renderer.state.material.contrast = NEUTRAL_MATERIAL.contrast;
    syncMaterialControlsFromState();

    $("materialNameInput").value = data.name;
    await applyMaterial(data);
    pushHistory();
    setStatus(
      $("bakeStatus"),
      `Baked (${data.elapsed_ms} ms) — ready to Save or Download .zip`,
      "success"
    );
  } catch (err) {
    setStatus($("bakeStatus"), err.message, "error");
  } finally {
    btn.textContent = "Bake parameters to material";
    updateBakeButtonState();
  }
}

async function saveActiveSessionToDisk() {
  if (!activeMaterial || activeMaterial.source !== "session") return;
  const btn = $("btnSaveOutputs");
  btn.disabled = true;
  setStatus($("exportStatus"), "Saving…");
  try {
    const name =
      $("materialNameInput").value.trim() || activeMaterial.name || "material";
    if (useServer) {
      const res = await fetch("./api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: activeMaterial.id,
          name,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Export failed.");
      setStatus($("exportStatus"), `Saved to ${data.saved_path}/`, "success");
    } else {
      const savedEntry = {
        ...activeMaterial,
        id: `saved_${Date.now().toString(36)}`,
        name,
        source: "preset",
        _localSaved: true,
      };
      localSavedMaterials.push(savedEntry);
      activeMaterial = savedEntry;
      setStatus($("exportStatus"), `Saved "${name}" to session library`, "success");
    }
    await refreshPresets(false);
  } catch (err) {
    setStatus($("exportStatus"), err.message, "error");
  } finally {
    btn.disabled = activeMaterial?.source !== "session";
  }
}

function bindUI() {
  // Shape selector
  document.querySelectorAll("#shapeSelector .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document
        .querySelectorAll("#shapeSelector .seg-btn")
        .forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderer.state.shape = btn.dataset.shape;
      pushHistory();
    });
  });

  // Display dropdown
  $("viewModeSelect").addEventListener("change", (e) => {
    renderer.state.viewMode = Number(e.target.value);
    pushHistory();
  });

  // Lit / Unlit toggle inside Maps
  document
    .querySelectorAll("#lightingModeSelector .seg-btn")
    .forEach((btn) => {
      btn.addEventListener("click", () => {
        renderer.state.unlit = btn.dataset.unlit === "true";
        if (renderer.state.viewMode !== 0) {
          renderer.state.viewMode = 0;
          $("viewModeSelect").value = "0";
        }
        syncLightingModeUI(renderer.state.unlit);
        pushHistory();
      });
    });

  // Clicking map thumbnails multi-selects which PBR maps are active on the 3D mesh
  document.querySelectorAll(".map-card").forEach((card) => {
    card.addEventListener("click", () => {
      const key = card.dataset.map;
      if (!key) return;
      renderer.state.enabledMaps[key] = !renderer.state.enabledMaps[key];
      syncMapCardSelection();
      pushHistory();
    });
  });

  // Topbar toggles
  $("toggleWireframe").addEventListener("click", (e) => {
    renderer.state.showWireframe = !renderer.state.showWireframe;
    e.currentTarget.classList.toggle("active", renderer.state.showWireframe);
    pushHistory();
  });

  $("toggleGrid").addEventListener("click", (e) => {
    renderer.state.showGrid = !renderer.state.showGrid;
    e.currentTarget.classList.toggle("active", renderer.state.showGrid);
    pushHistory();
  });

  $("toggleGizmos").addEventListener("click", (e) => {
    renderer.state.showLightGizmos = !renderer.state.showLightGizmos;
    e.currentTarget.classList.toggle("active", renderer.state.showLightGizmos);
    pushHistory();
  });

  $("btnResetView").addEventListener("click", () => {
    renderer.resetCamera();
    renderer.resetObject();
    pushHistory();
  });

  // Undo / Redo toolbar buttons and keyboard shortcuts (Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y)
  $("btnUndo").addEventListener("click", () => undo());
  $("btnRedo").addEventListener("click", () => redo());
  window.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" && document.activeElement.type === "text") return;
    if (tag === "TEXTAREA") return;
    if (!(e.ctrlKey || e.metaKey) || e.altKey) return;

    const key = e.key.toLowerCase();
    if (key === "z" && !e.shiftKey) {
      e.preventDefault();
      undo();
    } else if ((key === "z" && e.shiftKey) || key === "y") {
      e.preventDefault();
      redo();
    }
  });

  // Interaction mode toggle (Orbit Camera vs Rotate Object)
  document
    .querySelectorAll("#interactionModeSelector .seg-btn")
    .forEach((btn) => {
      btn.addEventListener("click", () => {
        renderer.state.interactionMode = btn.dataset.mode;
        syncInteractionModeUI(btn.dataset.mode);
      });
    });

  // Upload drop zone & file input
  const dropZone = $("dropZone");
  const photoInput = $("photoInput");
  dropZone.addEventListener("click", () => photoInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      photoInput.click();
    }
  });
  photoInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleUploadedFile(e.target.files[0]);
      e.target.value = "";
    }
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("drag-over");
  });
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) handleUploadedFile(file);
  });

  // Sample input photo selector
  $("sampleInputSelect").addEventListener("change", (e) => {
    const opt = e.target.selectedOptions[0];
    if (!opt || !opt.value) {
      photoSource.type = null;
      photoSource.imageData = null;
      photoSource.sampleFilename = null;
      photoSource.defaultName = "";
      cropper.clear();
      $("cropperContainer").classList.add("hidden");
      $("cropReadout").textContent = "—";
      $("btnGenerate").disabled = true;
      setStatus($("pipelineStatus"), "");
      return;
    }
    loadPhotoIntoCropper(opt.dataset.url, {
      type: "sample",
      sampleFilename: opt.value,
      defaultName: `${opt.dataset.stem}_custom`,
    });
  });

  $("btnResetCrop").addEventListener("click", () => cropper.resetCrop());

  $("pipelineNormalStrength").addEventListener("input", (e) => {
    $("pipelineNormalStrengthVal").textContent = Number(e.target.value).toFixed(1);
  });

  $("btnGenerate").addEventListener("click", runGenerationPipeline);
  $("btnSaveOutputs").addEventListener("click", saveActiveSessionToDisk);
  $("btnBakeMaterial").addEventListener("click", bakeParametersToMaterial);
  $("btnDownloadZip").addEventListener("click", async (e) => {
    const link = e.currentTarget;
    if (link.classList.contains("disabled")) return;
    if (!useServer && activeMaterial && !activeMaterial.download_url) {
      e.preventDefault();
      setStatus($("exportStatus"), "Packing .zip…");
      try {
        const zipUrl = await buildZipUrlForPreset(activeMaterial);
        activeMaterial.download_url = zipUrl;
        link.href = zipUrl;
        link.classList.add("downloaded");
        setStatus($("exportStatus"), "");
        const tmp = document.createElement("a");
        tmp.href = zipUrl;
        tmp.download = `${activeMaterial.name || "material"}_textures.zip`;
        tmp.click();
      } catch (err) {
        setStatus($("exportStatus"), err.message, "error");
      }
      return;
    }
    link.classList.add("downloaded");
  });

  // Material PBR controls
  $("ctrlRoughnessScale").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.roughnessScale = v;
    $("ctrlRoughnessScaleVal").textContent = v.toFixed(2);
    updateBakeButtonState();
  });

  $("ctrlRoughnessOffset").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.roughnessOffset = v;
    $("ctrlRoughnessOffsetVal").textContent = v.toFixed(2);
    updateBakeButtonState();
  });

  $("ctrlNormalIntensity").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.normalIntensity = v;
    $("ctrlNormalIntensityVal").textContent = v.toFixed(2);
    updateBakeButtonState();
  });

  $("ctrlHeightIntensity").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.heightIntensity = v;
    $("ctrlHeightIntensityVal").textContent = v.toFixed(3);
    updateBakeButtonState();
  });

  $("ctrlHeightMode").addEventListener("change", (e) => {
    renderer.state.material.heightMode = e.target.value;
    updateBakeButtonState();
  });

  $("ctrlUvScale").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.uvScale = v;
    $("ctrlUvScaleVal").textContent = `${v.toFixed(1)}×`;
    updateBakeButtonState();
  });

  $("ctrlMetallic").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.metallic = v;
    $("ctrlMetallicVal").textContent = v.toFixed(2);
    updateBakeButtonState();
  });

  $("ctrlWhiteBalance").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.whiteBalance = v;
    $("ctrlWhiteBalanceVal").textContent = v.toFixed(2);
    updateBakeButtonState();
  });

  $("ctrlHue").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.hue = v;
    $("ctrlHueVal").textContent = `${Math.round(v)}°`;
    updateBakeButtonState();
  });

  $("ctrlSaturation").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.saturation = v;
    $("ctrlSaturationVal").textContent = v.toFixed(2);
    updateBakeButtonState();
  });

  $("ctrlBrightness").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.brightness = v;
    $("ctrlBrightnessVal").textContent = v.toFixed(2);
    updateBakeButtonState();
  });

  $("ctrlContrast").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.contrast = v;
    $("ctrlContrastVal").textContent = v.toFixed(2);
    updateBakeButtonState();
  });

  $("btnResetMaterial").addEventListener("click", () => {
    Object.assign(renderer.state.material, NEUTRAL_MATERIAL);
    syncMaterialControlsFromState();
    pushHistory();
  });

  // Lighting controls
  document.querySelectorAll("#lightTabs .light-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      syncLightControlsFromState(Number(btn.dataset.light));
    });
  });

  $("ctrlLightEnabled").addEventListener("change", (e) => {
    const l = renderer.state.lights[renderer.state.selectedLight];
    l.enabled = e.target.checked;
    syncLightSwatches();
  });

  $("ctrlLightColor").addEventListener("input", (e) => {
    const l = renderer.state.lights[renderer.state.selectedLight];
    l.color = e.target.value;
    syncLightSwatches();
  });

  $("ctrlLightIntensity").addEventListener("input", (e) => {
    const l = renderer.state.lights[renderer.state.selectedLight];
    l.intensity = Number(e.target.value);
    $("ctrlLightIntensityVal").textContent = l.intensity.toFixed(1);
  });

  $("ctrlLightAzimuth").addEventListener("input", (e) => {
    const l = renderer.state.lights[renderer.state.selectedLight];
    l.azimuth = Number(e.target.value);
    $("ctrlLightAzimuthVal").textContent = `${Math.round(l.azimuth)}°`;
  });

  $("ctrlLightElevation").addEventListener("input", (e) => {
    const l = renderer.state.lights[renderer.state.selectedLight];
    l.elevation = Number(e.target.value);
    $("ctrlLightElevationVal").textContent = `${Math.round(l.elevation)}°`;
  });

  $("ctrlLightDistance").addEventListener("input", (e) => {
    const l = renderer.state.lights[renderer.state.selectedLight];
    l.distance = Number(e.target.value);
    $("ctrlLightDistanceVal").textContent = l.distance.toFixed(1);
  });

  $("ctrlAnimateLight").addEventListener("change", (e) => {
    renderer.state.animateKeyLight = e.target.checked;
  });

  $("ctrlAmbient").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.ambientIntensity = v;
    $("ctrlAmbientVal").textContent = v.toFixed(2);
  });

  $("ctrlExposure").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.exposure = v;
    $("ctrlExposureVal").textContent = v.toFixed(2);
  });

  // Object rotation sliders
  $("ctrlObjYaw").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.setObjectEuler(v, renderer.state.object.pitch, renderer.state.object.roll);
    $("ctrlObjYawVal").textContent = `${v}°`;
  });

  $("ctrlObjPitch").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.setObjectEuler(renderer.state.object.yaw, v, renderer.state.object.roll);
    $("ctrlObjPitchVal").textContent = `${v}°`;
  });

  $("ctrlObjRoll").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.setObjectEuler(renderer.state.object.yaw, renderer.state.object.pitch, v);
    $("ctrlObjRollVal").textContent = `${v}°`;
  });

  $("ctrlAutoRotate").addEventListener("change", (e) => {
    renderer.state.autoRotate = e.target.checked;
  });

  $("ctrlGlobalAxis").addEventListener("change", (e) => {
    renderer.state.globalAxisRotate = e.target.checked;
  });

  $("ctrlInvertX").addEventListener("change", (e) => {
    renderer.state.invertRotateX = e.target.checked;
  });

  $("ctrlInvertY").addEventListener("change", (e) => {
    renderer.state.invertRotateY = e.target.checked;
  });

  $("btnResetObject").addEventListener("click", () => {
    renderer.resetObject();
    pushHistory();
  });

  // Record one undo step whenever any right-panel slider, select, color, or checkbox finishes changing
  const rightPanel = document.querySelector(".main .panel:last-child");
  if (rightPanel) {
    rightPanel.addEventListener("change", () => pushHistory());
  }
}

async function init() {
  try {
    renderer = new PBRRenderer($("glCanvas"), {
      onFpsUpdate: (fps) => {
        $("hudFps").textContent = `${fps} FPS`;
      },
      onLightSelected: (index) => {
        syncLightControlsFromState(index);
      },
      onLightChanged: (index) => {
        if (index === renderer.state.selectedLight) {
          syncLightControlsFromState(index);
        }
      },
      onObjectRotationChanged: (obj) => {
        syncObjectControlsFromState(obj);
      },
      onEffectiveInteractionMode: (mode) => {
        syncInteractionModeUI(mode);
      },
      onInteractionEnd: () => {
        pushHistory();
      },
    });
  } catch (err) {
    const banner = $("webglErrorBanner");
    banner.textContent = err.message;
    banner.classList.remove("hidden");
    return;
  }

  cropper = new SquareCropper($("cropperCanvas"), (rect, _w, _h, zoom = 1) => {
    if (!rect) return;
    const size = rect[2] - rect[0];
    const zoomTag = zoom > 1.01 ? ` · ${zoom.toFixed(1)}×` : "";
    $("cropReadout").textContent = `(${rect[0]}, ${rect[1]}) ${size}px${zoomTag}`;
  });

  bindUI();
  initSettingResets();
  syncMaterialControlsFromState();
  syncLightControlsFromState(0);
  syncObjectControlsFromState(renderer.state.object);
  syncMapCardSelection();

  try {
    await detectBackend();
    await refreshPresets(true);
  } catch (err) {
    setStatus($("pipelineStatus"), err.message, "error");
  }
  pushHistory();
}

init();
