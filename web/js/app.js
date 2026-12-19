// Main application controller connecting the WebGL2 PBRRenderer, SquareCropper,
// and Person 1's Python texture generation pipeline backend.

import { SquareCropper } from "./cropper.js";
import { PBRRenderer } from "./renderer.js";

const $ = (id) => document.getElementById(id);

let renderer = null;
let cropper = null;

// Active pipeline source (either an uploaded data URL or a sample filename in inputs/)
const photoSource = {
  type: null, // "upload" | "sample"
  imageData: null,
  sampleFilename: null,
  defaultName: "",
};

// Active loaded material metadata
let activeMaterial = null;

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
  register([{ id: "ctrlRoughnessScale", getDefault: () => 2.0 }]);
  register([{ id: "ctrlRoughnessOffset", getDefault: () => 0.5 }]);
  register([{ id: "ctrlNormalIntensity", getDefault: () => 0.5 }]);
  register([{ id: "ctrlHeightIntensity", getDefault: () => 0.1 }]);
  register([{ id: "ctrlHeightMode", getDefault: () => "both" }]);
  register([{ id: "ctrlUvScale", getDefault: () => 1.0 }]);
  register([{ id: "ctrlMetallic", getDefault: () => 0.0 }]);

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
  updateAllResetButtons();
}

function syncInteractionModeUI(mode) {
  document
    .querySelectorAll("#interactionModeSelector .seg-btn")
    .forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
}

function syncMapCardSelection() {
  document.querySelectorAll(".map-card").forEach((card) => {
    const key = card.dataset.map;
    if (key) {
      card.classList.toggle("active", Boolean(renderer.state.enabledMaps[key]));
    }
  });
}

async function applyMaterial(material) {
  activeMaterial = material;
  const cacheBust = `t=${Date.now()}`;
  const urls = {
    albedo: `${material.maps.albedo}?${cacheBust}`,
    height: `${material.maps.height}?${cacheBust}`,
    normal: `${material.maps.normal}?${cacheBust}`,
    roughness: `${material.maps.roughness}?${cacheBust}`,
  };

  $("thumbAlbedo").src = urls.albedo;
  $("thumbHeight").src = urls.height;
  $("thumbNormal").src = urls.normal;
  $("thumbRoughness").src = urls.roughness;

  $("hudMaterialName").textContent = material.name;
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
}

async function refreshPresets(loadFirstIfEmpty = false) {
  const res = await fetch("/api/presets");
  if (!res.ok) throw new Error("Failed to load presets from backend.");
  const data = await res.json();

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
      btn.addEventListener("click", () => {
        setStatus($("exportStatus"), "");
        applyMaterial(tex);
      });

      const del = document.createElement("button");
      del.type = "button";
      del.className = "preset-del";
      del.innerHTML =
        '<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true"><path d="M6 19c0 1.1.9 2 2 2h8c1.1 0 2-.9 2-2V7H6v12zM19 4h-3.5l-1-1h-5l-1 1H5v2h14V4z"/></svg>';
      del.title = `Delete "${tex.name}" and its output folder`;
      del.setAttribute("aria-label", `Delete ${tex.name}`);
      del.addEventListener("click", async (e) => {
        e.stopPropagation();
        if (
          !confirm(
            `Delete "${tex.name}" and its folder in outputs/textures/${tex.id}/?`
          )
        ) {
          return;
        }
        try {
          const resp = await fetch(
            `/api/textures/${encodeURIComponent(tex.id)}`,
            { method: "DELETE" }
          );
          const body = await resp.json();
          if (!resp.ok) throw new Error(body.error || "Delete failed.");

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

      row.appendChild(btn);
      row.appendChild(del);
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

    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Generation failed.");
    }

    await applyMaterial(data);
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

async function saveActiveSessionToDisk() {
  if (!activeMaterial || activeMaterial.source !== "session") return;
  const btn = $("btnSaveOutputs");
  btn.disabled = true;
  setStatus($("exportStatus"), "Saving…");
  try {
    const name =
      $("materialNameInput").value.trim() || activeMaterial.name || "material";
    const res = await fetch("/api/export", {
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
    await refreshPresets(false);
  } catch (err) {
    setStatus($("exportStatus"), err.message, "error");
  } finally {
    btn.disabled = false;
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
    });
  });

  // View mode select
  $("viewModeSelect").addEventListener("change", (e) => {
    renderer.state.viewMode = Number(e.target.value);
  });

  // Clicking map thumbnails multi-selects which PBR maps are active on the 3D mesh
  document.querySelectorAll(".map-card").forEach((card) => {
    card.addEventListener("click", () => {
      const key = card.dataset.map;
      if (!key) return;
      renderer.state.enabledMaps[key] = !renderer.state.enabledMaps[key];
      if (renderer.state.viewMode !== 0) {
        renderer.state.viewMode = 0;
        $("viewModeSelect").value = "0";
      }
      syncMapCardSelection();
    });
  });

  // Topbar toggles
  $("toggleWireframe").addEventListener("click", (e) => {
    renderer.state.showWireframe = !renderer.state.showWireframe;
    e.currentTarget.classList.toggle("active", renderer.state.showWireframe);
  });

  $("toggleGrid").addEventListener("click", (e) => {
    renderer.state.showGrid = !renderer.state.showGrid;
    e.currentTarget.classList.toggle("active", renderer.state.showGrid);
  });

  $("toggleGizmos").addEventListener("click", (e) => {
    renderer.state.showLightGizmos = !renderer.state.showLightGizmos;
    e.currentTarget.classList.toggle("active", renderer.state.showLightGizmos);
  });

  $("btnResetView").addEventListener("click", () => {
    renderer.resetCamera();
    renderer.resetObject();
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
    if (!opt || !opt.value) return;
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
  $("btnDownloadZip").addEventListener("click", (e) => {
    if (!e.currentTarget.classList.contains("disabled")) {
      e.currentTarget.classList.add("downloaded");
    }
  });

  // Material PBR controls
  $("ctrlRoughnessScale").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.roughnessScale = v;
    $("ctrlRoughnessScaleVal").textContent = v.toFixed(2);
  });

  $("ctrlRoughnessOffset").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.roughnessOffset = v;
    $("ctrlRoughnessOffsetVal").textContent = v.toFixed(2);
  });

  $("ctrlNormalIntensity").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.normalIntensity = v;
    $("ctrlNormalIntensityVal").textContent = v.toFixed(2);
  });

  $("ctrlHeightIntensity").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.heightIntensity = v;
    $("ctrlHeightIntensityVal").textContent = v.toFixed(3);
  });

  $("ctrlHeightMode").addEventListener("change", (e) => {
    renderer.state.material.heightMode = e.target.value;
  });

  $("ctrlUvScale").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.uvScale = v;
    $("ctrlUvScaleVal").textContent = `${v.toFixed(1)}×`;
  });

  $("ctrlMetallic").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    renderer.state.material.metallic = v;
    $("ctrlMetallicVal").textContent = v.toFixed(2);
  });

  $("btnResetMaterial").addEventListener("click", () => {
    Object.assign(renderer.state.material, {
      roughnessScale: 2.0,
      roughnessOffset: 0.5,
      normalIntensity: 0.5,
      heightIntensity: 0.1,
      heightMode: "both",
      uvScale: 1.0,
      metallic: 0.0,
    });
    syncMaterialControlsFromState();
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

  $("ctrlInvertX").addEventListener("change", (e) => {
    renderer.state.invertRotateX = e.target.checked;
  });

  $("ctrlInvertY").addEventListener("change", (e) => {
    renderer.state.invertRotateY = e.target.checked;
  });

  $("btnResetObject").addEventListener("click", () => renderer.resetObject());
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
    });
  } catch (err) {
    const banner = $("webglErrorBanner");
    banner.textContent = err.message;
    banner.classList.remove("hidden");
    return;
  }

  cropper = new SquareCropper($("cropperCanvas"), (rect) => {
    if (!rect) return;
    const size = rect[2] - rect[0];
    $("cropReadout").textContent = `Crop: (${rect[0]}, ${rect[1]}) ${size}×${size}px`;
  });

  bindUI();
  initSettingResets();
  syncMaterialControlsFromState();
  syncLightControlsFromState(0);
  syncObjectControlsFromState(renderer.state.object);
  syncMapCardSelection();

  try {
    await refreshPresets(true);
  } catch (err) {
    setStatus($("pipelineStatus"), err.message, "error");
  }
}

init();
