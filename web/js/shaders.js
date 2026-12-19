// Custom GLSL ES 3.00 shaders for physically based rendering (Cook-Torrance BRDF),
// height displacement, parallax occlusion mapping, tangent-space normal mapping,
// studio background, floor grid, wireframe overlay, and interactive 3D light gizmos.

export const PBR_VERTEX_SHADER = `#version 300 es
precision highp float;

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_tangent;

uniform mat4 u_model;
uniform mat4 u_viewProj;
uniform mat3 u_normalMatrix;

uniform sampler2D u_heightMap;
uniform float u_uvScale;
uniform float u_vertexDispScale;

out vec3 v_worldPos;
out vec3 v_normal;
out vec3 v_tangent;
out vec3 v_bitangent;
out vec2 v_uv;

float sampleSmoothHeight(vec2 uv) {
  // Sample a coarser mip level with a 5-tap filter so vertex displacement
  // follows macro surface relief smoothly instead of aliasing into pixel spikes.
  const float lod = 2.5;
  vec2 texel = 1.0 / max(vec2(textureSize(u_heightMap, 2)), vec2(1.0));
  float c = textureLod(u_heightMap, uv, lod).r * 0.40;
  float l = textureLod(u_heightMap, uv + vec2(-texel.x, 0.0), lod).r * 0.15;
  float r = textureLod(u_heightMap, uv + vec2( texel.x, 0.0), lod).r * 0.15;
  float d = textureLod(u_heightMap, uv + vec2(0.0, -texel.y), lod).r * 0.15;
  float u = textureLod(u_heightMap, uv + vec2(0.0,  texel.y), lod).r * 0.15;
  return c + l + r + d + u;
}

void main() {
  vec2 tiledUv = a_uv * u_uvScale;

  // Keep dark/shadowed regions anchored at the base (0) and smoothly raise lighter areas outward
  float h = sampleSmoothHeight(tiledUv);
  float raised = smoothstep(0.25, 0.95, h);
  float displacement = raised * u_vertexDispScale;
  vec3 displacedPos = a_position + a_normal * displacement;

  vec4 worldPos = u_model * vec4(displacedPos, 1.0);
  v_worldPos = worldPos.xyz;

  vec3 N = normalize(u_normalMatrix * a_normal);
  vec3 T = normalize(u_normalMatrix * a_tangent.xyz);
  // Re-orthogonalize T with respect to N
  T = normalize(T - dot(T, N) * N);
  vec3 B = cross(N, T) * a_tangent.w;

  v_normal = N;
  v_tangent = T;
  v_bitangent = B;
  v_uv = tiledUv;

  gl_Position = u_viewProj * worldPos;
}
`;

export const PBR_FRAGMENT_SHADER = `#version 300 es
precision highp float;

const float PI = 3.14159265359;
const int MAX_LIGHTS = 3;

in vec3 v_worldPos;
in vec3 v_normal;
in vec3 v_tangent;
in vec3 v_bitangent;
in vec2 v_uv;

uniform vec3 u_cameraPos;

uniform sampler2D u_albedoMap;
uniform sampler2D u_heightMap;
uniform sampler2D u_normalMap;
uniform sampler2D u_roughnessMap;

uniform float u_roughnessScale;
uniform float u_roughnessOffset;
uniform float u_normalIntensity;
uniform float u_parallaxScale;
uniform float u_heightIntensity;
uniform float u_metallic;
uniform float u_whiteBalance;
uniform float u_hue;
uniform float u_saturation;
uniform float u_brightness;
uniform float u_contrast;
uniform float u_ambientIntensity;
uniform float u_exposure;
uniform int u_viewMode; // 0=PBR, 1=Albedo, 2=Normal, 3=Height, 4=Roughness, 5=WorldNormal
uniform vec4 u_mapEnabled; // x=albedo, y=height, z=normal, w=roughness

uniform vec3 u_lightPos[MAX_LIGHTS];
uniform vec3 u_lightColor[MAX_LIGHTS];
uniform float u_lightIntensity[MAX_LIGHTS];
uniform int u_lightEnabled[MAX_LIGHTS];

out vec4 fragColor;

// Parallax Occlusion Mapping in tangent space (with offset limiting & explicit gradients
// to prevent grazing-angle layer ghosting and 2x2 quad mipmap shimmering).
vec2 parallaxOcclusionMap(vec2 texCoords, vec3 viewDirTS, float scale) {
  if (scale <= 0.0005) {
    return texCoords;
  }

  float NdotV = abs(viewDirTS.z);
  // Smoothly taper parallax at extreme grazing angles so layers never shear or double
  float grazingFade = smoothstep(0.05, 0.35, NdotV);
  float effectiveScale = scale * grazingFade;
  if (effectiveScale <= 0.0005) {
    return texCoords;
  }

  // Precompute screen-space UV derivatives outside the loop so textureGrad
  // never suffers from broken dFdx/dFdy across diverging loop iterations.
  vec2 dx = dFdx(texCoords);
  vec2 dy = dFdy(texCoords);

  const float minLayers = 12.0;
  const float maxLayers = 32.0;
  float numLayers = mix(maxLayers, minLayers, NdotV);
  float layerDepth = 1.0 / numLayers;
  float currentLayerDepth = 0.0;

  // Offset limiting (NdotV + 0.42) prevents UV offset from blowing up at shallow angles
  vec2 P = (viewDirTS.xy / (NdotV + 0.42)) * effectiveScale;
  vec2 deltaTexCoords = P / numLayers;

  vec2 currentTexCoords = texCoords;
  float currentDepthMapValue = 1.0 - textureGrad(u_heightMap, currentTexCoords, dx, dy).r;

  for (int i = 0; i < 32; i++) {
    if (currentLayerDepth >= currentDepthMapValue) {
      break;
    }
    currentTexCoords -= deltaTexCoords;
    currentDepthMapValue = 1.0 - textureGrad(u_heightMap, currentTexCoords, dx, dy).r;
    currentLayerDepth += layerDepth;
  }

  vec2 prevTexCoords = currentTexCoords + deltaTexCoords;
  float afterDepth = currentDepthMapValue - currentLayerDepth;
  float beforeDepth = (1.0 - textureGrad(u_heightMap, prevTexCoords, dx, dy).r) - currentLayerDepth + layerDepth;
  float denom = afterDepth - beforeDepth;
  float weight = abs(denom) > 1e-5 ? clamp(afterDepth / denom, 0.0, 1.0) : 0.0;

  return mix(currentTexCoords, prevTexCoords, weight);
}

// Trowbridge-Reitz GGX Normal Distribution Function
float distributionGGX(vec3 N, vec3 H, float roughness) {
  float a = roughness * roughness;
  float a2 = a * a;
  float NdotH = max(dot(N, H), 0.0);
  float NdotH2 = NdotH * NdotH;

  float denom = (NdotH2 * (a2 - 1.0) + 1.0);
  denom = PI * denom * denom;
  return a2 / max(denom, 1e-6);
}

// Schlick-GGX Geometry Sub-function
float geometrySchlickGGX(float NdotV, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) / 8.0;
  return NdotV / max(NdotV * (1.0 - k) + k, 1e-6);
}

// Smith's Geometry Function
float geometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
  float NdotV = max(dot(N, V), 0.0);
  float NdotL = max(dot(N, L), 0.0);
  return geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
}

// Fresnel-Schlick Approximation
vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
  return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Procedural studio environment for IBL specular & diffuse fill
vec3 sampleStudioEnvironment(vec3 dir, float roughness) {
  float up = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 floorCol = vec3(0.055, 0.06, 0.075);
  vec3 horizonCol = vec3(0.16, 0.18, 0.22);
  vec3 skyCol = vec3(0.32, 0.36, 0.44);

  vec3 env = mix(floorCol, horizonCol, smoothstep(0.0, 0.48, up));
  env = mix(env, skyCol, smoothstep(0.48, 1.0, up));

  // Two soft studio panels (overhead warm + side cool) filtered by roughness
  float sharpness = mix(36.0, 2.0, roughness * roughness);
  vec3 panel1Dir = normalize(vec3(0.45, 0.82, 0.35));
  vec3 panel2Dir = normalize(vec3(-0.72, 0.40, -0.55));
  float p1 = pow(max(dot(dir, panel1Dir), 0.0), sharpness);
  float p2 = pow(max(dot(dir, panel2Dir), 0.0), sharpness * 0.7);

  env += vec3(1.0, 0.96, 0.90) * p1 * mix(0.85, 0.12, roughness);
  env += vec3(0.68, 0.82, 1.0) * p2 * mix(0.55, 0.08, roughness);
  return env;
}

// Albedo color adjustments in sRGB space (matches Python bake_material_maps)
vec3 adjustAlbedoColor(vec3 col, float wb, float hueRad, float sat, float bright, float con) {
  // 1. White balance (temperature: negative = cooler, positive = warmer)
  vec3 wbGain = vec3(1.0 + wb * 0.25, 1.0 + wb * 0.04, 1.0 - wb * 0.25);
  col = clamp(col * wbGain, 0.0, 1.0);

  // 2. Hue rotation around luminance axis (1, 1, 1) / sqrt(3)
  if (abs(hueRad) > 1e-4) {
    const vec3 k = vec3(0.57735027);
    float cosA = cos(hueRad);
    float sinA = sin(hueRad);
    col = col * cosA + cross(k, col) * sinA + k * dot(k, col) * (1.0 - cosA);
    col = clamp(col, 0.0, 1.0);
  }

  // 3. Saturation
  float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
  col = clamp(mix(vec3(luma), col, sat), 0.0, 1.0);

  // 4. Brightness & Contrast
  col = clamp(col * bright, 0.0, 1.0);
  col = clamp((col - 0.5) * con + 0.5, 0.0, 1.0);
  return col;
}

// ACES Filmic Tone Mapping
vec3 acesToneMap(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
  vec3 N_geom = normalize(v_normal);
  vec3 T = normalize(v_tangent - dot(v_tangent, N_geom) * N_geom);
  vec3 B = normalize(v_bitangent);

  // Handle backfaces cleanly (e.g. viewing the back of the plane)
  if (!gl_FrontFacing) {
    N_geom = -N_geom;
  }

  mat3 TBN = mat3(T, B, N_geom);
  vec3 V = normalize(u_cameraPos - v_worldPos);

  // Transform view vector into tangent space for POM
  vec3 viewDirTS = normalize(transpose(TBN) * V);
  vec2 uvDx = dFdx(v_uv);
  vec2 uvDy = dFdy(v_uv);
  vec2 uv = parallaxOcclusionMap(v_uv, viewDirTS, u_parallaxScale);

  // Sample maps using explicit base-UV gradients so parallax discontinuities never shimmer.
  // Disabled maps fall back to neutral defaults (clay albedo, flat height/normal, mid roughness).
  vec3 rawAlbedoSRGB = textureGrad(u_albedoMap, uv, uvDx, uvDy).rgb;
  vec3 adjustedAlbedoSRGB = adjustAlbedoColor(
    rawAlbedoSRGB,
    u_whiteBalance,
    u_hue,
    u_saturation,
    u_brightness,
    u_contrast
  );
  vec3 albedoSRGB = mix(vec3(0.62), adjustedAlbedoSRGB, u_mapEnabled.x);
  vec3 albedo = pow(albedoSRGB, vec3(2.2));

  // Height, Normal, Roughness are linear
  float heightVal = mix(0.5, textureGrad(u_heightMap, uv, uvDx, uvDy).r, u_mapEnabled.y);
  float rawRoughness = mix(0.5, textureGrad(u_roughnessMap, uv, uvDx, uvDy).r, u_mapEnabled.w);
  float roughness = clamp(rawRoughness * u_roughnessScale + u_roughnessOffset, 0.04, 1.0);

  vec3 normalTex = mix(vec3(0.5, 0.5, 1.0), textureGrad(u_normalMap, uv, uvDx, uvDy).xyz, u_mapEnabled.z);
  vec3 nTS = normalTex * 2.0 - 1.0;
  nTS.xy *= u_normalIntensity;
  nTS = normalize(nTS);
  vec3 N = normalize(TBN * nTS);

  // Inspection / debug visualization modes
  if (u_viewMode == 1) {
    fragColor = vec4(albedoSRGB, 1.0);
    return;
  }
  if (u_viewMode == 2) {
    fragColor = vec4(nTS * 0.5 + 0.5, 1.0);
    return;
  }
  if (u_viewMode == 3) {
    fragColor = vec4(vec3(heightVal), 1.0);
    return;
  }
  if (u_viewMode == 4) {
    fragColor = vec4(vec3(roughness), 1.0);
    return;
  }
  if (u_viewMode == 5) {
    fragColor = vec4(N * 0.5 + 0.5, 1.0);
    return;
  }

  // Base reflectance F0: 0.04 for dielectrics, albedo for metals
  vec3 F0 = mix(vec3(0.04), albedo, u_metallic);

  vec3 Lo = vec3(0.0);
  float NdotV = max(dot(N, V), 0.001);

  for (int i = 0; i < MAX_LIGHTS; i++) {
    if (u_lightEnabled[i] == 0 || u_lightIntensity[i] <= 0.0) {
      continue;
    }

    vec3 lightVec = u_lightPos[i] - v_worldPos;
    float dist = length(lightVec);
    vec3 L = lightVec / max(dist, 1e-5);
    vec3 H = normalize(V + L);

    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) {
      continue;
    }

    // Calibrated inverse-square falloff for studio distances (2..8 units)
    float attenuation = 1.0 / (0.25 + 0.09 * dist * dist);
    vec3 radiance = u_lightColor[i] * u_lightIntensity[i] * attenuation;

    float D = distributionGGX(N, H, roughness);
    float G = geometrySmith(N, V, L, roughness);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

    vec3 specular = (D * G * F) / max(4.0 * NdotV * NdotL, 0.0001);
    vec3 kS = F;
    vec3 kD = (vec3(1.0) - kS) * (1.0 - u_metallic);

    Lo += (kD * albedo / PI + specular) * radiance * NdotL;
  }

  // Subtle crevice micro-occlusion from height map
  float cavityAO = mix(1.0, 0.55 + 0.45 * heightVal, clamp(u_heightIntensity * 4.5, 0.0, 0.65));

  // Procedural IBL ambient (hemisphere diffuse + roughness-filtered studio reflection)
  vec3 F_ibl = fresnelSchlickRoughness(NdotV, F0, roughness);
  vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - u_metallic);

  vec3 irrUp = vec3(0.36, 0.39, 0.45);
  vec3 irrDown = vec3(0.08, 0.085, 0.10);
  vec3 irradiance = mix(irrDown, irrUp, N.y * 0.5 + 0.5);
  vec3 diffuseIBL = irradiance * albedo;

  vec3 R = reflect(-V, N);
  vec3 prefilteredSpec = sampleStudioEnvironment(R, roughness);
  vec3 specularIBL = prefilteredSpec * F_ibl * mix(1.0, 0.35, roughness);

  vec3 ambient = (kD_ibl * diffuseIBL + specularIBL) * cavityAO * u_ambientIntensity;

  vec3 color = (ambient + Lo) * u_exposure;
  color = acesToneMap(color);
  // Linear -> sRGB gamma encoding
  color = pow(color, vec3(1.0 / 2.2));

  fragColor = vec4(color, 1.0);
}
`;

export const WIREFRAME_VERTEX_SHADER = `#version 300 es
precision highp float;

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;

uniform mat4 u_model;
uniform mat4 u_viewProj;
uniform sampler2D u_heightMap;
uniform float u_uvScale;
uniform float u_vertexDispScale;

float sampleSmoothHeight(vec2 uv) {
  const float lod = 2.5;
  vec2 texel = 1.0 / max(vec2(textureSize(u_heightMap, 2)), vec2(1.0));
  float c = textureLod(u_heightMap, uv, lod).r * 0.40;
  float l = textureLod(u_heightMap, uv + vec2(-texel.x, 0.0), lod).r * 0.15;
  float r = textureLod(u_heightMap, uv + vec2( texel.x, 0.0), lod).r * 0.15;
  float d = textureLod(u_heightMap, uv + vec2(0.0, -texel.y), lod).r * 0.15;
  float u = textureLod(u_heightMap, uv + vec2(0.0,  texel.y), lod).r * 0.15;
  return c + l + r + d + u;
}

void main() {
  vec2 tiledUv = a_uv * u_uvScale;
  float h = sampleSmoothHeight(tiledUv);
  float raised = smoothstep(0.25, 0.95, h);
  float displacement = raised * u_vertexDispScale + 0.0025;
  vec3 displacedPos = a_position + a_normal * displacement;
  gl_Position = u_viewProj * u_model * vec4(displacedPos, 1.0);
}
`;

export const WIREFRAME_FRAGMENT_SHADER = `#version 300 es
precision highp float;
out vec4 fragColor;

void main() {
  fragColor = vec4(0.35, 0.85, 1.0, 0.28);
}
`;

export const BACKGROUND_VERTEX_SHADER = `#version 300 es
precision highp float;

out vec2 v_ndc;

void main() {
  // Full-screen triangle
  vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  v_ndc = pos;
  gl_Position = vec4(pos, 0.9999, 1.0);
}
`;

export const BACKGROUND_FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 v_ndc;
out vec4 fragColor;

void main() {
  float radial = length(v_ndc * vec2(0.85, 0.95));
  vec3 centerCol = vec3(0.135, 0.15, 0.185);
  vec3 edgeCol = vec3(0.052, 0.058, 0.075);
  vec3 col = mix(centerCol, edgeCol, smoothstep(0.0, 1.35, radial));
  fragColor = vec4(col, 1.0);
}
`;

export const GRID_VERTEX_SHADER = `#version 300 es
precision highp float;

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec4 a_color;

uniform mat4 u_viewProj;

out vec4 v_color;
out vec3 v_worldPos;

void main() {
  v_color = a_color;
  v_worldPos = a_position;
  gl_Position = u_viewProj * vec4(a_position, 1.0);
}
`;

export const GRID_FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec4 v_color;
in vec3 v_worldPos;
out vec4 fragColor;

void main() {
  float dist = length(v_worldPos.xz);
  float fade = 1.0 - smoothstep(2.0, 5.2, dist);
  fragColor = vec4(v_color.rgb, v_color.a * fade);
}
`;

export const GIZMO_VERTEX_SHADER = `#version 300 es
precision highp float;

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;

uniform mat4 u_model;
uniform mat4 u_viewProj;

out vec3 v_normal;
out vec3 v_worldPos;

void main() {
  vec4 wp = u_model * vec4(a_position, 1.0);
  v_worldPos = wp.xyz;
  v_normal = normalize(mat3(u_model) * a_normal);
  gl_Position = u_viewProj * wp;
}
`;

export const GIZMO_FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec3 v_normal;
in vec3 v_worldPos;

uniform vec3 u_cameraPos;
uniform vec3 u_color;
uniform float u_selected;
uniform float u_enabled;

out vec4 fragColor;

void main() {
  vec3 V = normalize(u_cameraPos - v_worldPos);
  float rim = pow(1.0 - max(dot(normalize(v_normal), V), 0.0), 2.0);
  vec3 base = mix(vec3(0.28), u_color, u_enabled);
  vec3 glow = base * (1.2 + rim * 1.1) + vec3(u_selected * 0.35);
  glow = pow(clamp(glow, 0.0, 1.0), vec3(1.0 / 2.2));
  fragColor = vec4(glow, mix(0.45, 0.96, u_enabled));
}
`;
