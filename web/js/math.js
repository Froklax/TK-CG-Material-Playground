// Minimal column-major 3D math utilities for WebGL2 (zero dependencies).

export const DEG2RAD = Math.PI / 180;
export const RAD2DEG = 180 / Math.PI;

export function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

export function vec3(x = 0, y = 0, z = 0) {
  return new Float32Array([x, y, z]);
}

export function vec3Add(a, b) {
  return new Float32Array([a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
}

export function vec3Sub(a, b) {
  return new Float32Array([a[0] - b[0], a[1] - b[1], a[2] - b[2]]);
}

export function vec3Scale(a, s) {
  return new Float32Array([a[0] * s, a[1] * s, a[2] * s]);
}

export function vec3Dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vec3Cross(a, b) {
  return new Float32Array([
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ]);
}

export function vec3Len(a) {
  return Math.hypot(a[0], a[1], a[2]);
}

export function vec3Normalize(a) {
  const len = vec3Len(a);
  if (len < 1e-8) return new Float32Array([0, 0, 1]);
  return new Float32Array([a[0] / len, a[1] / len, a[2] / len]);
}

export function mat4Identity() {
  const m = new Float32Array(16);
  m[0] = 1;
  m[5] = 1;
  m[10] = 1;
  m[15] = 1;
  return m;
}

export function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4];
    const b1 = b[col * 4 + 1];
    const b2 = b[col * 4 + 2];
    const b3 = b[col * 4 + 3];
    out[col * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

export function mat4Perspective(fovYRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovYRad / 2);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

export function mat4LookAt(eye, target, up) {
  const z = vec3Normalize(vec3Sub(eye, target));
  const x = vec3Normalize(vec3Cross(up, z));
  const y = vec3Cross(z, x);

  const out = new Float32Array(16);
  out[0] = x[0];
  out[1] = y[0];
  out[2] = z[0];
  out[3] = 0;

  out[4] = x[1];
  out[5] = y[1];
  out[6] = z[1];
  out[7] = 0;

  out[8] = x[2];
  out[9] = y[2];
  out[10] = z[2];
  out[11] = 0;

  out[12] = -vec3Dot(x, eye);
  out[13] = -vec3Dot(y, eye);
  out[14] = -vec3Dot(z, eye);
  out[15] = 1;
  return out;
}

export function mat4Translate(tx, ty, tz) {
  const out = mat4Identity();
  out[12] = tx;
  out[13] = ty;
  out[14] = tz;
  return out;
}

export function mat4Scale(sx, sy, sz) {
  const out = mat4Identity();
  out[0] = sx;
  out[5] = sy;
  out[10] = sz;
  return out;
}

export function mat4RotateX(rad) {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const out = mat4Identity();
  out[5] = c;
  out[6] = s;
  out[9] = -s;
  out[10] = c;
  return out;
}

export function mat4RotateY(rad) {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const out = mat4Identity();
  out[0] = c;
  out[2] = -s;
  out[8] = s;
  out[10] = c;
  return out;
}

export function mat4RotateZ(rad) {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const out = mat4Identity();
  out[0] = c;
  out[1] = s;
  out[4] = -s;
  out[5] = c;
  return out;
}

export function mat4FromEulerYXZ(yawRad, pitchRad, rollRad) {
  return mat4Multiply(
    mat4Multiply(mat4RotateY(yawRad), mat4RotateX(pitchRad)),
    mat4RotateZ(rollRad)
  );
}

export function mat4FromAxisAngle(axis, rad) {
  const [x, y, z] = vec3Normalize(axis);
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const t = 1 - c;
  const out = mat4Identity();
  out[0] = t * x * x + c;
  out[1] = t * x * y + s * z;
  out[2] = t * x * z - s * y;

  out[4] = t * x * y - s * z;
  out[5] = t * y * y + c;
  out[6] = t * y * z + s * x;

  out[8] = t * x * z + s * y;
  out[9] = t * y * z - s * x;
  out[10] = t * z * z + c;
  return out;
}

export function mat4ToEulerYXZ(m) {
  const sinPitch = clamp(-m[9], -1, 1);
  const pitch = Math.asin(sinPitch);
  let yaw = 0;
  let roll = 0;
  if (Math.abs(sinPitch) < 0.9999) {
    yaw = Math.atan2(m[8], m[10]);
    roll = Math.atan2(m[1], m[5]);
  } else {
    yaw = Math.atan2(-m[2], m[0]);
    roll = 0;
  }
  return {
    yaw: yaw * RAD2DEG,
    pitch: pitch * RAD2DEG,
    roll: roll * RAD2DEG,
  };
}

export function mat4Invert(m) {
  const inv = new Float32Array(16);
  inv[0] =
    m[5] * m[10] * m[15] -
    m[5] * m[11] * m[14] -
    m[9] * m[6] * m[15] +
    m[9] * m[7] * m[14] +
    m[13] * m[6] * m[11] -
    m[13] * m[7] * m[10];
  inv[4] =
    -m[4] * m[10] * m[15] +
    m[4] * m[11] * m[14] +
    m[8] * m[6] * m[15] -
    m[8] * m[7] * m[14] -
    m[12] * m[6] * m[11] +
    m[12] * m[7] * m[10];
  inv[8] =
    m[4] * m[9] * m[15] -
    m[4] * m[11] * m[13] -
    m[8] * m[5] * m[15] +
    m[8] * m[7] * m[13] +
    m[12] * m[5] * m[11] -
    m[12] * m[7] * m[9];
  inv[12] =
    -m[4] * m[9] * m[14] +
    m[4] * m[10] * m[13] +
    m[8] * m[5] * m[14] -
    m[8] * m[6] * m[13] -
    m[12] * m[5] * m[10] +
    m[12] * m[6] * m[9];

  inv[1] =
    -m[1] * m[10] * m[15] +
    m[1] * m[11] * m[14] +
    m[9] * m[2] * m[15] -
    m[9] * m[3] * m[14] -
    m[13] * m[2] * m[11] +
    m[13] * m[3] * m[10];
  inv[5] =
    m[0] * m[10] * m[15] -
    m[0] * m[11] * m[14] -
    m[8] * m[2] * m[15] +
    m[8] * m[3] * m[14] +
    m[12] * m[2] * m[11] -
    m[12] * m[3] * m[10];
  inv[9] =
    -m[0] * m[9] * m[15] +
    m[0] * m[11] * m[13] +
    m[8] * m[1] * m[15] -
    m[8] * m[3] * m[13] -
    m[12] * m[1] * m[11] +
    m[12] * m[3] * m[9];
  inv[13] =
    m[0] * m[9] * m[14] -
    m[0] * m[10] * m[13] -
    m[8] * m[1] * m[14] +
    m[8] * m[2] * m[13] +
    m[12] * m[1] * m[10] -
    m[12] * m[2] * m[9];

  inv[2] =
    m[1] * m[6] * m[15] -
    m[1] * m[7] * m[14] -
    m[5] * m[2] * m[15] +
    m[5] * m[3] * m[14] +
    m[13] * m[2] * m[7] -
    m[13] * m[3] * m[6];
  inv[6] =
    -m[0] * m[6] * m[15] +
    m[0] * m[7] * m[14] +
    m[4] * m[2] * m[15] -
    m[4] * m[3] * m[14] -
    m[12] * m[2] * m[7] +
    m[12] * m[3] * m[6];
  inv[10] =
    m[0] * m[5] * m[15] -
    m[0] * m[7] * m[13] -
    m[4] * m[1] * m[15] +
    m[4] * m[3] * m[13] +
    m[12] * m[1] * m[7] -
    m[12] * m[3] * m[5];
  inv[14] =
    -m[0] * m[5] * m[14] +
    m[0] * m[6] * m[13] +
    m[4] * m[1] * m[14] -
    m[4] * m[2] * m[13] -
    m[12] * m[1] * m[6] +
    m[12] * m[2] * m[5];

  inv[3] =
    -m[1] * m[6] * m[11] +
    m[1] * m[7] * m[10] +
    m[5] * m[2] * m[11] -
    m[5] * m[3] * m[10] -
    m[9] * m[2] * m[7] +
    m[9] * m[3] * m[6];
  inv[7] =
    m[0] * m[6] * m[11] -
    m[0] * m[7] * m[10] -
    m[4] * m[2] * m[11] +
    m[4] * m[3] * m[10] +
    m[8] * m[2] * m[7] -
    m[8] * m[3] * m[6];
  inv[11] =
    -m[0] * m[5] * m[11] +
    m[0] * m[7] * m[9] +
    m[4] * m[1] * m[11] -
    m[4] * m[3] * m[9] -
    m[8] * m[1] * m[7] +
    m[8] * m[3] * m[5];
  inv[15] =
    m[0] * m[5] * m[10] -
    m[0] * m[6] * m[9] -
    m[4] * m[1] * m[10] +
    m[4] * m[2] * m[9] +
    m[8] * m[1] * m[6] -
    m[8] * m[2] * m[5];

  const det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
  if (Math.abs(det) < 1e-10) return null;
  const invDet = 1.0 / det;
  for (let i = 0; i < 16; i++) inv[i] *= invDet;
  return inv;
}

export function mat3NormalFromMat4(m) {
  // For pure rotation/uniform-scale matrices, upper-left 3x3 inverse-transpose
  const inv = mat4Invert(m);
  if (!inv) {
    return new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  }
  // Transpose of upper-left 3x3 of inv
  return new Float32Array([
    inv[0], inv[4], inv[8],
    inv[1], inv[5], inv[9],
    inv[2], inv[6], inv[10],
  ]);
}

export function mat4TransformPoint(m, p) {
  const x = p[0], y = p[1], z = p[2];
  const w = m[3] * x + m[7] * y + m[11] * z + m[15];
  const invW = Math.abs(w) > 1e-8 ? 1.0 / w : 1.0;
  return new Float32Array([
    (m[0] * x + m[4] * y + m[8] * z + m[12]) * invW,
    (m[1] * x + m[5] * y + m[9] * z + m[13]) * invW,
    (m[2] * x + m[6] * y + m[10] * z + m[14]) * invW,
  ]);
}

export function sphericalToCartesian(azimuthDeg, elevationDeg, distance) {
  const az = azimuthDeg * DEG2RAD;
  const el = elevationDeg * DEG2RAD;
  const cosEl = Math.cos(el);
  return new Float32Array([
    distance * cosEl * Math.sin(az),
    distance * Math.sin(el),
    distance * cosEl * Math.cos(az),
  ]);
}

export function cartesianToSpherical(pos) {
  const dist = Math.max(0.1, vec3Len(pos));
  const elevation = Math.asin(clamp(pos[1] / dist, -0.999, 0.999)) * RAD2DEG;
  const azimuth = Math.atan2(pos[0], pos[2]) * RAD2DEG;
  return { azimuth, elevation, distance: dist };
}

export function screenPointToRay(ndcX, ndcY, invViewProj) {
  const nearPt = mat4TransformPoint(invViewProj, [ndcX, ndcY, -1]);
  const farPt = mat4TransformPoint(invViewProj, [ndcX, ndcY, 1]);
  return {
    origin: nearPt,
    dir: vec3Normalize(vec3Sub(farPt, nearPt)),
  };
}

export function raySphereIntersect(rayOrigin, rayDir, center, radius) {
  const oc = vec3Sub(rayOrigin, center);
  const b = vec3Dot(oc, rayDir);
  const c = vec3Dot(oc, oc) - radius * radius;
  const disc = b * b - c;
  if (disc < 0) return null;
  const t = -b - Math.sqrt(disc);
  return t >= 0 ? t : null;
}

export function hexToLinearRgb(hex) {
  const clean = hex.replace("#", "");
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  return new Float32Array([
    Math.pow(r, 2.2),
    Math.pow(g, 2.2),
    Math.pow(b, 2.2),
  ]);
}
