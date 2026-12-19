// Procedural high-resolution 3D mesh generators with analytic normals, UVs, and tangents.
// Conventions:
//   - Right-handed OpenGL/WebGL space (+X right, +Y up, +Z out of screen)
//   - UNPACK_FLIP_Y_WEBGL = true, so +u is right (+dx), +v is up (-dy, toward row 0)
//   - Tangent T points along +u, Bitangent B = cross(N, T) * tangent.w points along +v

import { clamp, vec3Cross, vec3Dot, vec3Normalize } from "./math.js";

function buildWireframeIndices(triIndices) {
  const edges = new Uint32Array(triIndices.length * 2);
  let ptr = 0;
  for (let i = 0; i < triIndices.length; i += 3) {
    const a = triIndices[i];
    const b = triIndices[i + 1];
    const c = triIndices[i + 2];
    edges[ptr++] = a;
    edges[ptr++] = b;
    edges[ptr++] = b;
    edges[ptr++] = c;
    edges[ptr++] = c;
    edges[ptr++] = a;
  }
  return edges;
}

/**
 * UV Sphere centered at origin.
 * Seam is at phi = 0 / 2*PI; front face (+Z) is centered cleanly at u = 0.5.
 */
export function createSphere(radius = 1.15, lonSegs = 128, latSegs = 96) {
  const vertexCount = (latSegs + 1) * (lonSegs + 1);
  const positions = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);
  const tangents = new Float32Array(vertexCount * 4);

  let p = 0;
  let uv = 0;
  let t = 0;

  for (let iy = 0; iy <= latSegs; iy++) {
    const v = iy / latSegs; // 0 (South -Y) -> 1 (North +Y)
    const theta = (1 - v) * Math.PI; // PI -> 0
    const sinTheta = Math.sin(theta);
    const cosTheta = Math.cos(theta);

    for (let ix = 0; ix <= lonSegs; ix++) {
      const u = ix / lonSegs;
      // Offset phi by -PI so u=0.5 faces +Z (front) and seam is in back (-Z)
      const phi = (u - 0.5) * Math.PI * 2;
      const sinPhi = Math.sin(phi);
      const cosPhi = Math.cos(phi);

      const nx = sinTheta * sinPhi;
      const ny = cosTheta;
      const nz = sinTheta * cosPhi;

      positions[p] = radius * nx;
      positions[p + 1] = radius * ny;
      positions[p + 2] = radius * nz;

      normals[p] = nx;
      normals[p + 1] = ny;
      normals[p + 2] = nz;
      p += 3;

      uvs[uv] = u;
      uvs[uv + 1] = v;
      uv += 2;

      // dP/du direction (tangent along +u)
      tangents[t] = cosPhi;
      tangents[t + 1] = 0;
      tangents[t + 2] = -sinPhi;
      tangents[t + 3] = 1.0; // cross(N, T) points along +v (upward toward North pole)
      t += 4;
    }
  }

  const indices = new Uint32Array(latSegs * lonSegs * 6);
  let idx = 0;
  const stride = lonSegs + 1;
  for (let iy = 0; iy < latSegs; iy++) {
    for (let ix = 0; ix < lonSegs; ix++) {
      const a = iy * stride + ix;
      const b = a + 1;
      const c = (iy + 1) * stride + ix;
      const d = c + 1;

      indices[idx++] = a;
      indices[idx++] = b;
      indices[idx++] = d;

      indices[idx++] = a;
      indices[idx++] = d;
      indices[idx++] = c;
    }
  }

  return {
    positions,
    normals,
    uvs,
    tangents,
    indices,
    wireIndices: buildWireframeIndices(indices),
  };
}

/**
 * High-resolution subdivided Cube with subtle rounded bevel edges.
 * The rounded box projection guarantees shared normals along all 12 cube edges,
 * preventing cracks during vertex height displacement while keeping flat crisp faces.
 */
export function createCube(size = 1.8, segs = 64, bevel = 0.07) {
  const half = size * 0.5;
  const inner = Math.max(0.01, half - bevel);

  const faces = [
    // Front (+Z)
    { right: [1, 0, 0], up: [0, 1, 0], normal: [0, 0, 1] },
    // Back (-Z)
    { right: [-1, 0, 0], up: [0, 1, 0], normal: [0, 0, -1] },
    // Right (+X)
    { right: [0, 0, -1], up: [0, 1, 0], normal: [1, 0, 0] },
    // Left (-X)
    { right: [0, 0, 1], up: [0, 1, 0], normal: [-1, 0, 0] },
    // Top (+Y)
    { right: [1, 0, 0], up: [0, 0, -1], normal: [0, 1, 0] },
    // Bottom (-Y)
    { right: [1, 0, 0], up: [0, 0, 1], normal: [0, -1, 0] },
  ];

  const vertsPerFace = (segs + 1) * (segs + 1);
  const totalVerts = vertsPerFace * 6;
  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const tangents = new Float32Array(totalVerts * 4);
  const indices = new Uint32Array(6 * segs * segs * 6);

  let p = 0;
  let uv = 0;
  let t = 0;
  let idx = 0;

  for (let f = 0; f < 6; f++) {
    const face = faces[f];
    const baseVertex = f * vertsPerFace;
    const rx = face.right[0], ry = face.right[1], rz = face.right[2];
    const ux = face.up[0], uy = face.up[1], uz = face.up[2];
    const fnx = face.normal[0], fny = face.normal[1], fnz = face.normal[2];

    for (let iy = 0; iy <= segs; iy++) {
      const v = iy / segs;
      const sv = (v * 2 - 1) * half;

      for (let ix = 0; ix <= segs; ix++) {
        const u = ix / segs;
        const su = (u * 2 - 1) * half;

        // Raw point on sharp cube surface
        const rawX = fnx * half + rx * su + ux * sv;
        const rawY = fny * half + ry * su + uy * sv;
        const rawZ = fnz * half + rz * su + uz * sv;

        // Project onto rounded box: inner core + spherical bevel of radius `bevel`
        const cx = clamp(rawX, -inner, inner);
        const cy = clamp(rawY, -inner, inner);
        const cz = clamp(rawZ, -inner, inner);

        const qx = rawX - cx;
        const qy = rawY - cy;
        const qz = rawZ - cz;
        const qLen = Math.hypot(qx, qy, qz);

        let nx = fnx, ny = fny, nz = fnz;
        if (qLen > 1e-6) {
          nx = qx / qLen;
          ny = qy / qLen;
          nz = qz / qLen;
        }

        positions[p] = cx + nx * bevel;
        positions[p + 1] = cy + ny * bevel;
        positions[p + 2] = cz + nz * bevel;

        normals[p] = nx;
        normals[p + 1] = ny;
        normals[p + 2] = nz;
        p += 3;

        uvs[uv] = u;
        uvs[uv + 1] = v;
        uv += 2;

        // Gram-Schmidt orthogonalize face tangent against beveled normal
        const nVec = [nx, ny, nz];
        const rVec = [rx, ry, rz];
        const dotNR = vec3Dot(nVec, rVec);
        const tan = vec3Normalize([
          rx - nx * dotNR,
          ry - ny * dotNR,
          rz - nz * dotNR,
        ]);
        const bitan = vec3Cross(nVec, tan);
        const handedness = vec3Dot(bitan, [ux, uy, uz]) >= 0 ? 1.0 : -1.0;

        tangents[t] = tan[0];
        tangents[t + 1] = tan[1];
        tangents[t + 2] = tan[2];
        tangents[t + 3] = handedness;
        t += 4;
      }
    }

    const stride = segs + 1;
    for (let iy = 0; iy < segs; iy++) {
      for (let ix = 0; ix < segs; ix++) {
        const a = baseVertex + iy * stride + ix;
        const b = a + 1;
        const c = baseVertex + (iy + 1) * stride + ix;
        const d = c + 1;

        indices[idx++] = a;
        indices[idx++] = b;
        indices[idx++] = d;

        indices[idx++] = a;
        indices[idx++] = d;
        indices[idx++] = c;
      }
    }
  }

  return {
    positions,
    normals,
    uvs,
    tangents,
    indices,
    wireIndices: buildWireframeIndices(indices),
  };
}

/**
 * High-resolution subdivided horizontal Plane centered at origin lying on XZ, facing +Y.
 */
export function createPlane(size = 2.6, segs = 128) {
  const half = size * 0.5;
  const vertCount = (segs + 1) * (segs + 1);
  const positions = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const tangents = new Float32Array(vertCount * 4);

  let p = 0;
  let uv = 0;
  let t = 0;

  for (let iy = 0; iy <= segs; iy++) {
    const v = iy / segs;
    // v=0 near camera (+Z), v=1 away from camera (-Z) so texture top is at the far edge
    const z = (1 - v * 2) * half;
    for (let ix = 0; ix <= segs; ix++) {
      const u = ix / segs;
      const x = (u * 2 - 1) * half;

      positions[p] = x;
      positions[p + 1] = 0;
      positions[p + 2] = z;

      normals[p] = 0;
      normals[p + 1] = 1;
      normals[p + 2] = 0;
      p += 3;

      uvs[uv] = u;
      uvs[uv + 1] = v;
      uv += 2;

      tangents[t] = 1;
      tangents[t + 1] = 0;
      tangents[t + 2] = 0;
      tangents[t + 3] = 1;
      t += 4;
    }
  }

  const indices = new Uint32Array(segs * segs * 6);
  let idx = 0;
  const stride = segs + 1;
  for (let iy = 0; iy < segs; iy++) {
    for (let ix = 0; ix < segs; ix++) {
      const a = iy * stride + ix;
      const b = a + 1;
      const c = (iy + 1) * stride + ix;
      const d = c + 1;

      indices[idx++] = a;
      indices[idx++] = b;
      indices[idx++] = d;

      indices[idx++] = a;
      indices[idx++] = d;
      indices[idx++] = c;
    }
  }

  return {
    positions,
    normals,
    uvs,
    tangents,
    indices,
    wireIndices: buildWireframeIndices(indices),
  };
}

/**
 * Floor reference grid lying on y = yLevel.
 */
export function createFloorGrid(halfExtent = 5.0, divisions = 20, yLevel = -1.45) {
  const step = (halfExtent * 2) / divisions;
  const lines = [];
  const colors = [];

  for (let i = 0; i <= divisions; i++) {
    const pos = -halfExtent + i * step;
    const isAxis = i === divisions / 2;
    const alpha = isAxis ? 0.32 : 0.14;

    // Parallel to Z
    lines.push(pos, yLevel, -halfExtent, pos, yLevel, halfExtent);
    colors.push(0.55, 0.62, 0.72, alpha, 0.55, 0.62, 0.72, alpha);

    // Parallel to X
    lines.push(-halfExtent, yLevel, pos, halfExtent, yLevel, pos);
    colors.push(0.55, 0.62, 0.72, alpha, 0.55, 0.62, 0.72, alpha);
  }

  return {
    positions: new Float32Array(lines),
    colors: new Float32Array(colors),
    vertexCount: lines.length / 3,
  };
}
