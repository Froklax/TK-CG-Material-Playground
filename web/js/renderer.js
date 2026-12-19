// WebGL2 Interactive 3D PBR Renderer
// Renders Sphere, Cube, and Plane meshes using custom GLSL Cook-Torrance PBR shaders,
// interactive orbit camera & object rotation, and draggable 3D light gizmos.

import {
  createCube,
  createFloorGrid,
  createPlane,
  createSphere,
} from "./geometry.js";
import {
  DEG2RAD,
  cartesianToSpherical,
  clamp,
  hexToLinearRgb,
  mat3NormalFromMat4,
  mat4FromAxisAngle,
  mat4FromEulerYXZ,
  mat4Identity,
  mat4Invert,
  mat4LookAt,
  mat4Multiply,
  mat4Perspective,
  mat4RotateY,
  mat4Scale,
  mat4ToEulerYXZ,
  mat4Translate,
  raySphereIntersect,
  screenPointToRay,
  sphericalToCartesian,
  vec3Add,
  vec3Cross,
  vec3Dot,
  vec3Len,
  vec3Normalize,
  vec3Scale,
  vec3Sub,
} from "./math.js";
import {
  BACKGROUND_FRAGMENT_SHADER,
  BACKGROUND_VERTEX_SHADER,
  GIZMO_FRAGMENT_SHADER,
  GIZMO_VERTEX_SHADER,
  GRID_FRAGMENT_SHADER,
  GRID_VERTEX_SHADER,
  PBR_FRAGMENT_SHADER,
  PBR_VERTEX_SHADER,
  WIREFRAME_FRAGMENT_SHADER,
  WIREFRAME_VERTEX_SHADER,
} from "./shaders.js";

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`Shader compilation failed:\n${info}`);
  }
  return shader;
}

function createProgram(gl, vsSource, fsSource) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSource);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSource);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`Program link failed:\n${info}`);
  }
  return prog;
}

function getUniforms(gl, program, names) {
  const out = {};
  for (const name of names) {
    out[name] = gl.getUniformLocation(program, name);
  }
  return out;
}

function createMeshVAO(gl, mesh) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const buffers = [];
  const bindAttrib = (loc, data, size) => {
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
    buffers.push(buf);
  };

  bindAttrib(0, mesh.positions, 3);
  bindAttrib(1, mesh.normals, 3);
  if (mesh.uvs) bindAttrib(2, mesh.uvs, 2);
  if (mesh.tangents) bindAttrib(3, mesh.tangents, 4);

  const ebo = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);

  let wireEbo = null;
  let wireCount = 0;
  if (mesh.wireIndices) {
    wireEbo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireEbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.wireIndices, gl.STATIC_DRAW);
    wireCount = mesh.wireIndices.length;
    // Restore triangle index buffer as active on VAO
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
  }

  gl.bindVertexArray(null);
  return {
    vao,
    ebo,
    wireEbo,
    buffers,
    indexCount: mesh.indices.length,
    wireCount,
  };
}

function createGridVAO(gl, grid) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const posBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, grid.positions, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

  const colBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
  gl.bufferData(gl.ARRAY_BUFFER, grid.colors, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);

  gl.bindVertexArray(null);
  return { vao, vertexCount: grid.vertexCount };
}

function createSolidTexture(gl, r, g, b, a = 255) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA,
    1,
    1,
    0,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    new Uint8Array([r, g, b, a])
  );
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return tex;
}

function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load texture: ${url}`));
    img.src = url;
  });
}

export class PBRRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.callbacks = callbacks;

    const gl = canvas.getContext("webgl2", {
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
    });
    if (!gl) {
      throw new Error(
        "WebGL2 is not supported in this browser. Please use a modern browser with WebGL2 enabled."
      );
    }
    this.gl = gl;
    this.anisoExt = gl.getExtension("EXT_texture_filter_anisotropic");
    this.maxAniso = this.anisoExt
      ? Math.min(8, gl.getParameter(this.anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT))
      : 1;

    // Scene state
    this.state = {
      shape: "sphere", // sphere | cube | plane
      viewMode: 0, // 0=Shaded, 1=Albedo, 2=Normal, 3=Height, 4=Roughness, 5=WorldNormal
      unlit: false,
      showWireframe: false,
      showGrid: true,
      showLightGizmos: true,
      interactionMode: "camera", // camera | object
      autoRotate: false,
      autoRotateSpeed: 22, // deg/s
      animateKeyLight: false,
      invertRotateX: false,
      invertRotateY: false,
      globalAxisRotate: false,

      camera: {
        azimuth: 24,
        elevation: 18,
        distance: 4.1,
        target: new Float32Array([0, 0, 0]),
      },
      object: {
        yaw: 0,
        pitch: 0,
        roll: 0,
      },
      objectMatrix: mat4Identity(),
      material: {
        roughnessScale: 1.0,
        roughnessOffset: 0.0,
        normalIntensity: 1.0,
        heightIntensity: 0.06,
        heightMode: "both", // both | displacement | parallax
        uvScale: 1.0,
        metallic: 0.0,
        whiteBalance: 0.0,
        hue: 0.0,
        saturation: 1.0,
        brightness: 1.0,
        contrast: 1.0,
      },
      enabledMaps: {
        albedo: true,
        height: true,
        normal: true,
        roughness: true,
      },
      ambientIntensity: 0.55,
      exposure: 1.15,
      selectedLight: 0,
      lights: [
        {
          name: "Key Light",
          enabled: true,
          color: "#fff6ea",
          intensity: 6.5,
          azimuth: 42,
          elevation: 36,
          distance: 3.4,
        },
        {
          name: "Fill Light",
          enabled: true,
          color: "#9ec4ff",
          intensity: 2.6,
          azimuth: -115,
          elevation: 18,
          distance: 3.8,
        },
        {
          name: "Rim Light",
          enabled: true,
          color: "#ffd6a8",
          intensity: 3.4,
          azimuth: 155,
          elevation: 28,
          distance: 3.6,
        },
      ],
    };

    // Cached matrices for picking
    this._viewProj = null;
    this._invViewProj = null;
    this._cameraPos = new Float32Array([0, 0, 4]);

    // Pointer interaction state
    this._dragMode = null; // null | "camera" | "object" | "light"
    this._dragLightIndex = -1;
    this._hoveredLightIndex = -1;
    this._lastX = 0;
    this._lastY = 0;
    this._textureLoadToken = 0;

    // FPS tracking
    this._lastTime = performance.now();
    this._fpsFrames = 0;
    this._fpsTimer = 0;
    this._rafId = null;

    this._initShaders();
    this._initGeometry();
    this._initTextures();
    this._bindEvents();
    this.resize();
    this.start();
  }

  _initShaders() {
    const gl = this.gl;

    this.pbrProg = createProgram(gl, PBR_VERTEX_SHADER, PBR_FRAGMENT_SHADER);
    this.pbrU = getUniforms(gl, this.pbrProg, [
      "u_model",
      "u_viewProj",
      "u_normalMatrix",
      "u_cameraPos",
      "u_albedoMap",
      "u_heightMap",
      "u_normalMap",
      "u_roughnessMap",
      "u_uvScale",
      "u_vertexDispScale",
      "u_roughnessScale",
      "u_roughnessOffset",
      "u_normalIntensity",
      "u_parallaxScale",
      "u_heightIntensity",
      "u_metallic",
      "u_whiteBalance",
      "u_hue",
      "u_saturation",
      "u_brightness",
      "u_contrast",
      "u_ambientIntensity",
      "u_exposure",
      "u_viewMode",
      "u_mapEnabled",
      "u_lightPos[0]",
      "u_lightColor[0]",
      "u_lightIntensity[0]",
      "u_lightEnabled[0]",
    ]);

    this.wireProg = createProgram(
      gl,
      WIREFRAME_VERTEX_SHADER,
      WIREFRAME_FRAGMENT_SHADER
    );
    this.wireU = getUniforms(gl, this.wireProg, [
      "u_model",
      "u_viewProj",
      "u_heightMap",
      "u_uvScale",
      "u_vertexDispScale",
    ]);

    this.bgProg = createProgram(
      gl,
      BACKGROUND_VERTEX_SHADER,
      BACKGROUND_FRAGMENT_SHADER
    );
    this.bgVao = gl.createVertexArray();

    this.gridProg = createProgram(gl, GRID_VERTEX_SHADER, GRID_FRAGMENT_SHADER);
    this.gridU = getUniforms(gl, this.gridProg, ["u_viewProj"]);

    this.gizmoProg = createProgram(
      gl,
      GIZMO_VERTEX_SHADER,
      GIZMO_FRAGMENT_SHADER
    );
    this.gizmoU = getUniforms(gl, this.gizmoProg, [
      "u_model",
      "u_viewProj",
      "u_cameraPos",
      "u_color",
      "u_selected",
      "u_enabled",
    ]);
  }

  _initGeometry() {
    const gl = this.gl;
    this.meshes = {
      sphere: createMeshVAO(gl, createSphere(1.15, 128, 96)),
      cube: createMeshVAO(gl, createCube(1.8, 64, 0.07)),
      plane: createMeshVAO(gl, createPlane(2.4, 128)),
    };
    this.gizmoMesh = createMeshVAO(gl, createSphere(0.11, 24, 16));
    this.gridMesh = createGridVAO(gl, createFloorGrid(5.0, 20, -1.45));
  }

  _initTextures() {
    const gl = this.gl;
    this.textures = {
      albedo: createSolidTexture(gl, 185, 185, 190),
      height: createSolidTexture(gl, 128, 128, 128),
      normal: createSolidTexture(gl, 128, 128, 255),
      roughness: createSolidTexture(gl, 128, 128, 128),
    };
  }

  async loadTextureSet(mapUrls) {
    const token = ++this._textureLoadToken;
    const keys = ["albedo", "height", "normal", "roughness"];
    const images = await Promise.all(
      keys.map((key) => loadImageElement(mapUrls[key]))
    );
    if (token !== this._textureLoadToken) return;

    const gl = this.gl;
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);

    keys.forEach((key, idx) => {
      const img = images[idx];
      const tex = this.textures[key];
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
      gl.texParameteri(
        gl.TEXTURE_2D,
        gl.TEXTURE_MIN_FILTER,
        gl.LINEAR_MIPMAP_LINEAR
      );
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      if (this.anisoExt) {
        gl.texParameterf(
          gl.TEXTURE_2D,
          this.anisoExt.TEXTURE_MAX_ANISOTROPY_EXT,
          this.maxAniso
        );
      }
      gl.generateMipmap(gl.TEXTURE_2D);
    });
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  getLightPosition(index) {
    const l = this.state.lights[index];
    return sphericalToCartesian(l.azimuth, l.elevation, l.distance);
  }

  resetCamera() {
    this.state.camera.azimuth = 24;
    this.state.camera.elevation = 18;
    this.state.camera.distance = 4.1;
    this.state.camera.target = new Float32Array([0, 0, 0]);
  }

  setObjectEuler(yaw, pitch, roll) {
    this.state.object.yaw = yaw;
    this.state.object.pitch = pitch;
    this.state.object.roll = roll;
    this.state.objectMatrix = mat4FromEulerYXZ(
      yaw * DEG2RAD,
      pitch * DEG2RAD,
      roll * DEG2RAD
    );
  }

  resetObject() {
    this.setObjectEuler(0, 0, 0);
    if (this.callbacks.onObjectRotationChanged) {
      this.callbacks.onObjectRotationChanged(this.state.object);
    }
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const height = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    this.gl.viewport(0, 0, this.canvas.width, this.canvas.height);
  }

  _getNdcFromEvent(event) {
    const rect = this.canvas.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    const y = -(((event.clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1);
    return { x, y };
  }

  _pickLightGizmo(ndcX, ndcY) {
    if (!this.state.showLightGizmos || !this._invViewProj) return -1;
    const ray = screenPointToRay(ndcX, ndcY, this._invViewProj);
    let bestIdx = -1;
    let bestT = Infinity;
    for (let i = 0; i < this.state.lights.length; i++) {
      const pos = this.getLightPosition(i);
      const t = raySphereIntersect(ray.origin, ray.dir, pos, 0.25);
      if (t !== null && t < bestT) {
        bestT = t;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  _dragLightToCursor(ndcX, ndcY, lightIdx) {
    if (!this._invViewProj) return;
    const light = this.state.lights[lightIdx];
    const ray = screenPointToRay(ndcX, ndcY, this._invViewProj);
    const radius = light.distance;

    // Intersect ray with sphere centered at origin of radius `light.distance`
    // Use the front hemisphere (closest intersection), or project onto camera-facing plane if outside sphere
    const oc = ray.origin;
    const b = vec3Dot(oc, ray.dir);
    const c = vec3Dot(oc, oc) - radius * radius;
    const disc = b * b - c;

    let hitPos;
    if (disc >= 0) {
      const t1 = -b - Math.sqrt(disc);
      const t2 = -b + Math.sqrt(disc);
      const t = t1 > 0.1 ? t1 : t2;
      if (t > 0.1) {
        hitPos = vec3Add(ray.origin, vec3Scale(ray.dir, t));
      }
    }
    if (!hitPos) {
      // Cursor ray misses the orbital sphere: project onto camera-facing plane through origin and normalize to radius
      const viewDir = vec3Normalize(vec3Sub(this._cameraPos, [0, 0, 0]));
      const denom = vec3Dot(ray.dir, viewDir);
      if (Math.abs(denom) > 1e-5) {
        const tPlane = -vec3Dot(ray.origin, viewDir) / denom;
        if (tPlane > 0.1) {
          const onPlane = vec3Add(ray.origin, vec3Scale(ray.dir, tPlane));
          hitPos = vec3Scale(vec3Normalize(onPlane), radius);
        }
      }
    }

    if (hitPos) {
      const sph = cartesianToSpherical(hitPos);
      light.azimuth = Math.round(sph.azimuth);
      light.elevation = Math.round(clamp(sph.elevation, -80, 80));
      if (this.callbacks.onLightChanged) {
        this.callbacks.onLightChanged(lightIdx, light);
      }
    }
  }

  _bindEvents() {
    const canvas = this.canvas;
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    canvas.addEventListener("pointerdown", (e) => {
      canvas.setPointerCapture(e.pointerId);
      this._lastX = e.clientX;
      this._lastY = e.clientY;

      const ndc = this._getNdcFromEvent(e);
      if (e.button === 0 && !e.shiftKey) {
        const hitLight = this._pickLightGizmo(ndc.x, ndc.y);
        if (hitLight !== -1) {
          this._dragMode = "light";
          this._dragLightIndex = hitLight;
          this.state.selectedLight = hitLight;
          canvas.style.cursor = "grabbing";
          if (this.callbacks.onLightSelected) {
            this.callbacks.onLightSelected(hitLight);
          }
          return;
        }
      }

      if (e.button === 1 || (e.button === 0 && e.ctrlKey)) {
        e.preventDefault();
        this._dragMode = "pan";
        canvas.style.cursor = "move";
        return;
      }

      const wantObjectRotate =
        e.button === 2 ||
        e.shiftKey ||
        (e.button === 0 && this.state.interactionMode === "object");
      this._dragMode = wantObjectRotate ? "object" : "camera";
      canvas.style.cursor = "grabbing";
      if (this.callbacks.onEffectiveInteractionMode) {
        this.callbacks.onEffectiveInteractionMode(this._dragMode);
      }
    });

    canvas.addEventListener("pointermove", (e) => {
      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      this._lastX = e.clientX;
      this._lastY = e.clientY;

      const ndc = this._getNdcFromEvent(e);

      if (!this._dragMode) {
        const hovered = this._pickLightGizmo(ndc.x, ndc.y);
        this._hoveredLightIndex = hovered;
        canvas.style.cursor = hovered !== -1 ? "pointer" : "grab";
        return;
      }

      if (this._dragMode === "light") {
        this._dragLightToCursor(ndc.x, ndc.y, this._dragLightIndex);
        this._dragMoved = true;
      } else if (this._dragMode === "pan") {
        const cam = this.state.camera;
        const viewDir = vec3Normalize(vec3Sub(cam.target, this._cameraPos));
        const right = vec3Normalize(vec3Cross(viewDir, [0, 1, 0]));
        const up = vec3Cross(right, viewDir);
        const panSpeed = (cam.distance * 2.0 * Math.tan(21 * DEG2RAD)) / Math.max(1, canvas.clientHeight);
        const shift = vec3Add(
          vec3Scale(right, -dx * panSpeed),
          vec3Scale(up, dy * panSpeed)
        );
        const nextTarget = vec3Add(cam.target, shift);
        const len = vec3Len(nextTarget);
        cam.target = len > 3.5 ? vec3Scale(nextTarget, 3.5 / len) : nextTarget;
      } else if (this._dragMode === "camera") {
        this.state.camera.azimuth -= dx * 0.45;
        this.state.camera.elevation = clamp(
          this.state.camera.elevation + dy * 0.4,
          -82,
          82
        );
      } else if (this._dragMode === "object") {
        // Rotate around either fixed global axes or current camera's screen-up / screen-right axes
        const signX = this.state.invertRotateX ? -1 : 1;
        const signY = this.state.invertRotateY ? -1 : 1;
        let upAxis, rightAxis;
        if (this.state.globalAxisRotate) {
          upAxis = [0, 1, 0];
          rightAxis = [1, 0, 0];
        } else {
          const cam = this.state.camera;
          const forward = vec3Normalize(vec3Sub(cam.target, this._cameraPos));
          rightAxis = vec3Normalize(vec3Cross(forward, [0, 1, 0]));
          upAxis = vec3Normalize(vec3Cross(rightAxis, forward));
        }

        const angleUp = dx * 0.5 * DEG2RAD * signX;
        const angleRight = dy * 0.45 * DEG2RAD * signY;
        const deltaRot = mat4Multiply(
          mat4FromAxisAngle(rightAxis, angleRight),
          mat4FromAxisAngle(upAxis, angleUp)
        );
        this.state.objectMatrix = mat4Multiply(deltaRot, this.state.objectMatrix);

        const euler = mat4ToEulerYXZ(this.state.objectMatrix);
        this.state.object.yaw = euler.yaw;
        this.state.object.pitch = euler.pitch;
        this.state.object.roll = euler.roll;
        this._dragMoved = true;
        if (this.callbacks.onObjectRotationChanged) {
          this.callbacks.onObjectRotationChanged(this.state.object);
        }
      }
    });

    const endDrag = () => {
      const finishedMode = this._dragMode;
      const moved = this._dragMoved;
      this._dragMode = null;
      this._dragMoved = false;
      this._dragLightIndex = -1;
      canvas.style.cursor = this._hoveredLightIndex !== -1 ? "pointer" : "grab";
      if (this.callbacks.onEffectiveInteractionMode) {
        this.callbacks.onEffectiveInteractionMode(this.state.interactionMode);
      }
      if (moved && (finishedMode === "object" || finishedMode === "light")) {
        if (this.callbacks.onInteractionEnd) {
          this.callbacks.onInteractionEnd(finishedMode);
        }
      }
    };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const cam = this.state.camera;
        const oldDist = cam.distance;
        const factor = Math.exp(e.deltaY * 0.0011);
        const newDist = clamp(oldDist * factor, 0.45, 10.0);
        const ratio = newDist / oldDist;

        // Blender-style Zoom to Mouse Position: keep the 3D point under the cursor fixed on screen
        if (this._invViewProj && Math.abs(ratio - 1.0) > 1e-6) {
          const ndc = this._getNdcFromEvent(e);
          const ray = screenPointToRay(ndc.x, ndc.y, this._invViewProj);
          const viewDir = vec3Normalize(vec3Sub(this._cameraPos, cam.target));
          const denom = vec3Dot(ray.dir, viewDir);
          if (Math.abs(denom) > 1e-5) {
            const t = vec3Dot(vec3Sub(cam.target, ray.origin), viewDir) / denom;
            if (t > 0.05) {
              const anchor = vec3Add(ray.origin, vec3Scale(ray.dir, t));
              const nextTarget = vec3Add(
                anchor,
                vec3Scale(vec3Sub(cam.target, anchor), ratio)
              );
              const len = vec3Len(nextTarget);
              cam.target = len > 3.5 ? vec3Scale(nextTarget, 3.5 / len) : nextTarget;
            }
          }
        }

        cam.distance = newDist;
      },
      { passive: false }
    );

    canvas.addEventListener("dblclick", () => {
      this.resetCamera();
      this.resetObject();
      if (this.callbacks.onInteractionEnd) {
        this.callbacks.onInteractionEnd("reset");
      }
    });

    this._resizeObserver = new ResizeObserver(() => this.resize());
    this._resizeObserver.observe(canvas);
  }

  start() {
    if (this._rafId !== null) return;
    this._lastTime = performance.now();
    const tick = (now) => {
      const dt = Math.min(0.1, (now - this._lastTime) / 1000);
      this._lastTime = now;

      this._update(dt);
      this._render();

      this._fpsFrames++;
      this._fpsTimer += dt;
      if (this._fpsTimer >= 0.5) {
        const fps = Math.round(this._fpsFrames / this._fpsTimer);
        this._fpsFrames = 0;
        this._fpsTimer = 0;
        if (this.callbacks.onFpsUpdate) {
          this.callbacks.onFpsUpdate(fps);
        }
      }

      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  _update(dt) {
    if (this.state.autoRotate && this._dragMode !== "object") {
      this.state.objectMatrix = mat4Multiply(
        mat4RotateY(this.state.autoRotateSpeed * dt * DEG2RAD),
        this.state.objectMatrix
      );
      const euler = mat4ToEulerYXZ(this.state.objectMatrix);
      this.state.object.yaw = euler.yaw;
      this.state.object.pitch = euler.pitch;
      this.state.object.roll = euler.roll;
      if (this.callbacks.onObjectRotationChanged) {
        this.callbacks.onObjectRotationChanged(this.state.object);
      }
    }

    if (this.state.animateKeyLight && this._dragMode !== "light") {
      const key = this.state.lights[0];
      key.azimuth = ((key.azimuth + 36 * dt + 540) % 360) - 180;
      if (this.callbacks.onLightChanged) {
        this.callbacks.onLightChanged(0, key);
      }
    }
  }

  _render() {
    const gl = this.gl;
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);

    const cam = this.state.camera;
    const cameraPos = vec3Add(
      cam.target,
      sphericalToCartesian(cam.azimuth, cam.elevation, cam.distance)
    );
    this._cameraPos = cameraPos;

    const proj = mat4Perspective(42 * DEG2RAD, aspect, 0.1, 60.0);
    const view = mat4LookAt(cameraPos, cam.target, [0, 1, 0]);
    const viewProj = mat4Multiply(proj, view);
    this._viewProj = viewProj;
    this._invViewProj = mat4Invert(viewProj);

    const model = this.state.objectMatrix;
    const normalMatrix = mat3NormalFromMat4(model);

    gl.clearColor(0.06, 0.065, 0.08, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // 1. Studio gradient background
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.useProgram(this.bgProg);
    gl.bindVertexArray(this.bgVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);

    // 2. Floor grid
    if (this.state.showGrid) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.gridProg);
      gl.uniformMatrix4fv(this.gridU.u_viewProj, false, viewProj);
      gl.bindVertexArray(this.gridMesh.vao);
      gl.drawArrays(gl.LINES, 0, this.gridMesh.vertexCount);
      gl.bindVertexArray(null);
      gl.disable(gl.BLEND);
    }

    // 3. Main 3D object with PBR shader
    const mesh = this.meshes[this.state.shape] || this.meshes.sphere;
    const mat = this.state.material;
    const enabled = this.state.enabledMaps;
    const activeHeight = enabled.height ? mat.heightIntensity : 0.0;

    let vertexDispScale = 0.0;
    let parallaxScale = 0.0;
    if (mat.heightMode === "both") {
      vertexDispScale = activeHeight * 0.45;
      parallaxScale = activeHeight * 0.18;
    } else if (mat.heightMode === "displacement") {
      vertexDispScale = activeHeight * 0.70;
    } else if (mat.heightMode === "parallax") {
      parallaxScale = activeHeight * 0.32;
    }

    gl.useProgram(this.pbrProg);
    gl.uniformMatrix4fv(this.pbrU.u_model, false, model);
    gl.uniformMatrix4fv(this.pbrU.u_viewProj, false, viewProj);
    gl.uniformMatrix3fv(this.pbrU.u_normalMatrix, false, normalMatrix);
    gl.uniform3fv(this.pbrU.u_cameraPos, cameraPos);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.textures.albedo);
    gl.uniform1i(this.pbrU.u_albedoMap, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.textures.height);
    gl.uniform1i(this.pbrU.u_heightMap, 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.textures.normal);
    gl.uniform1i(this.pbrU.u_normalMap, 2);

    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, this.textures.roughness);
    gl.uniform1i(this.pbrU.u_roughnessMap, 3);

    gl.uniform1f(this.pbrU.u_uvScale, mat.uvScale);
    gl.uniform1f(this.pbrU.u_vertexDispScale, vertexDispScale);
    gl.uniform1f(this.pbrU.u_roughnessScale, mat.roughnessScale);
    gl.uniform1f(this.pbrU.u_roughnessOffset, mat.roughnessOffset);
    gl.uniform1f(this.pbrU.u_normalIntensity, mat.normalIntensity);
    gl.uniform1f(this.pbrU.u_parallaxScale, parallaxScale);
    gl.uniform1f(this.pbrU.u_heightIntensity, activeHeight);
    gl.uniform1f(this.pbrU.u_metallic, mat.metallic);
    gl.uniform1f(this.pbrU.u_whiteBalance, mat.whiteBalance);
    gl.uniform1f(this.pbrU.u_hue, mat.hue * DEG2RAD);
    gl.uniform1f(this.pbrU.u_saturation, mat.saturation);
    gl.uniform1f(this.pbrU.u_brightness, mat.brightness);
    gl.uniform1f(this.pbrU.u_contrast, mat.contrast);
    let shaderViewMode = this.state.viewMode;
    if (shaderViewMode === 0 && this.state.unlit) {
      if (!enabled.albedo && !enabled.height && enabled.normal && !enabled.roughness) {
        shaderViewMode = 2;
      } else if (!enabled.albedo && enabled.height && !enabled.normal && !enabled.roughness) {
        shaderViewMode = 3;
      } else if (!enabled.albedo && !enabled.height && !enabled.normal && enabled.roughness) {
        shaderViewMode = 4;
      } else {
        shaderViewMode = 1;
      }
    }

    gl.uniform1f(this.pbrU.u_ambientIntensity, this.state.ambientIntensity);
    gl.uniform1f(this.pbrU.u_exposure, this.state.exposure);
    gl.uniform1i(this.pbrU.u_viewMode, shaderViewMode);
    gl.uniform4f(
      this.pbrU.u_mapEnabled,
      enabled.albedo ? 1.0 : 0.0,
      enabled.height ? 1.0 : 0.0,
      enabled.normal ? 1.0 : 0.0,
      enabled.roughness ? 1.0 : 0.0
    );

    // Pack light arrays
    const lightPositions = new Float32Array(9);
    const lightColors = new Float32Array(9);
    const lightIntensities = new Float32Array(3);
    const lightEnabled = new Int32Array(3);

    for (let i = 0; i < 3; i++) {
      const l = this.state.lights[i];
      const pos = this.getLightPosition(i);
      const col = hexToLinearRgb(l.color);
      lightPositions.set(pos, i * 3);
      lightColors.set(col, i * 3);
      lightIntensities[i] = l.intensity;
      lightEnabled[i] = l.enabled ? 1 : 0;
    }

    gl.uniform3fv(this.pbrU["u_lightPos[0]"], lightPositions);
    gl.uniform3fv(this.pbrU["u_lightColor[0]"], lightColors);
    gl.uniform1fv(this.pbrU["u_lightIntensity[0]"], lightIntensities);
    gl.uniform1iv(this.pbrU["u_lightEnabled[0]"], lightEnabled);

    if (this.state.shape === "plane") {
      gl.disable(gl.CULL_FACE);
    } else {
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
    }

    gl.bindVertexArray(mesh.vao);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.ebo);
    gl.drawElements(gl.TRIANGLES, mesh.indexCount, gl.UNSIGNED_INT, 0);

    // 4. Optional wireframe overlay
    if (this.state.showWireframe && mesh.wireEbo) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.wireProg);
      gl.uniformMatrix4fv(this.wireU.u_model, false, model);
      gl.uniformMatrix4fv(this.wireU.u_viewProj, false, viewProj);
      gl.uniform1i(this.wireU.u_heightMap, 1);
      gl.uniform1f(this.wireU.u_uvScale, mat.uvScale);
      gl.uniform1f(this.wireU.u_vertexDispScale, vertexDispScale);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.wireEbo);
      gl.drawElements(gl.LINES, mesh.wireCount, gl.UNSIGNED_INT, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.ebo);
      gl.disable(gl.BLEND);
    }
    gl.bindVertexArray(null);
    gl.disable(gl.CULL_FACE);

    // 5. Interactive 3D Light Gizmos
    if (this.state.showLightGizmos) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.gizmoProg);
      gl.uniformMatrix4fv(this.gizmoU.u_viewProj, false, viewProj);
      gl.uniform3fv(this.gizmoU.u_cameraPos, cameraPos);
      gl.bindVertexArray(this.gizmoMesh.vao);

      for (let i = 0; i < 3; i++) {
        const l = this.state.lights[i];
        const pos = this.getLightPosition(i);
        const isSelected =
          i === this.state.selectedLight || i === this._hoveredLightIndex;
        const scale = isSelected ? 1.28 : 0.92;
        const gizmoModel = mat4Multiply(
          mat4Translate(pos[0], pos[1], pos[2]),
          mat4Scale(scale, scale, scale)
        );
        gl.uniformMatrix4fv(this.gizmoU.u_model, false, gizmoModel);
        gl.uniform3fv(this.gizmoU.u_color, hexToLinearRgb(l.color));
        gl.uniform1f(this.gizmoU.u_selected, isSelected ? 1.0 : 0.0);
        gl.uniform1f(this.gizmoU.u_enabled, l.enabled ? 1.0 : 0.0);
        gl.drawElements(
          gl.TRIANGLES,
          this.gizmoMesh.indexCount,
          gl.UNSIGNED_INT,
          0
        );
      }
      gl.bindVertexArray(null);
      gl.disable(gl.BLEND);
    }
  }
}
