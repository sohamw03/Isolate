// Apache-2.0 License
// Ported from voice-isolator-webgpu (engine.js) by Inworld AI / mrfakename.
// Hand-written WebGPU engine for the Inworld voice isolator (offline model).
// spec [T, 1025, 2] (float32) -> correction [T, 1025, 2]; voice = audio + istft(correction).
// Weights: matrices fp16 (shader-f16) or fp32, all arithmetic and accumulation in fp32.
// Activation buffers are allocated once, sized for the largest chunk, and reused.

export interface TensorMeta {
  dtype: string;
  offset: number;
  bytes: number;
  shape?: number[];
}

export interface EngineConfig {
  width: number;
  heads: number;
  inner: number;
  d_state: number;
  dt_rank: number;
  d_conv: number;
  bands: [number, number][];
  n_fft: number;
  chunk_seconds: number;
  sample_rate: number;
  hop: number;
  causal: boolean;
  blocks: Array<'transformer' | 'mamba' | string>;
  excl_time: boolean;
  excl_band: boolean;
  bound: number;
}

export interface ModelManifest {
  config: EngineConfig;
  tensors: Record<string, TensorMeta>;
}

export interface EngineOptions {
  f16?: boolean;
  budget?: number;
  mm?: 1 | 2;
  mobile?: boolean;
}

export interface EngineInfo {
  f16: boolean;
  rows: number;
  gpuBytes: number;
  dispatches: (T: number) => number;
  kt: number;
}

export interface ProfileEntry {
  n: number;
  ms: number;
  flop: number;
}

export interface VoiceIsolatorEngine {
  run: (spec: Float32Array, T: number, opts?: { timing?: boolean }) => Promise<Float32Array>;
  profile: (spec: Float32Array, T: number) => Promise<Record<string, ProfileEntry>>;
  info: EngineInfo;
  destroy: () => void;
}

export interface BytesNeededEstimate {
  weights: number;
  fixed: number;
  rowBytes: number;
  total: number;
  Tmax: number;
}

const F16_TABLE = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 31;
    const m = h & 1023;
    t[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return t;
})();

const COMMON = /* wgsl */ `
fn erf_(x: f32) -> f32 {
  let a = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return select(-y, y, x >= 0.0);
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_(x * 0.7071067811865476)); }
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }
fn tanh_(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }
fn softplus(x: f32) -> f32 {
  if (x > 20.0) { return x; }
  let e = exp(x);
  if (e < 1e-4) { return e - 0.5 * e * e; }
  return log(1.0 + e);
}
`;

// Grouped tiled matmul: Y[g][r][n] = act(sum_k A[g][r][k] * Wt[g][k][n] + b[g][n]) (+ E[g][r][n]) (+= Y)
// P: header [R, act, flags, _] then per group [aOff, aStride, K, wOff, wStride, N, bOff, yOff, yStride, eOff, eStride, _]
const MATMUL = (wt: 'f16' | 'f32') => /* wgsl */ `
${wt === 'f16' ? 'enable f16;' : ''}
${COMMON}
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> Wt: array<${wt}>;
@group(0) @binding(2) var<storage, read> Bi: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<storage, read> E: array<f32>;
@group(0) @binding(5) var<storage, read> P: array<u32>;
var<workgroup> As: array<array<f32, 65>, 16>;
var<workgroup> Bs: array<array<f32, 64>, 16>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  let R = P[0]; let act = P[1]; let flags = P[2];
  let gb = 4u + wg.z * 12u;
  let aOff = P[gb]; let aStride = P[gb + 1u]; let K = P[gb + 2u]; let wOff = P[gb + 3u]; let wStride = P[gb + 4u];
  let N = P[gb + 5u]; let bOff = P[gb + 6u]; let yOff = P[gb + 7u]; let yStride = P[gb + 8u];
  let eOff = P[gb + 9u]; let eStride = P[gb + 10u];
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
  if (n0 >= N || m0 >= R) { return; }
  var acc: array<f32, 16>;
  for (var k0 = 0u; k0 < K; k0 += 16u) {
    for (var i = 0u; i < 4u; i++) {
      let e = li + i * 256u;
      let r = e / 16u; let kk = e % 16u;
      let gr = m0 + r; let gk = k0 + kk;
      var v = 0.0;
      if (gr < R && gk < K) { v = A[aOff + gr * aStride + gk]; }
      As[kk][r] = v;
      let kb = e / 64u; let nn = e % 64u;
      let gk2 = k0 + kb; let gn = n0 + nn;
      var w = 0.0;
      if (gk2 < K && gn < N) { w = f32(Wt[wOff + gk2 * wStride + gn]); }
      Bs[kb][nn] = w;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) {
      var a: array<f32, 4>; var b: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) { a[i] = As[kk][lid.y + 16u * i]; b[i] = Bs[kk][lid.x + 16u * i]; }
      for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i * 4u + j] = fma(a[i], b[j], acc[i * 4u + j]); } }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    let r = m0 + lid.y + 16u * i;
    if (r >= R) { continue; }
    for (var j = 0u; j < 4u; j++) {
      let n = n0 + lid.x + 16u * j;
      if (n >= N) { continue; }
      var v = acc[i * 4u + j];
      if ((flags & 1u) != 0u) { v += Bi[bOff + n]; }
      if (act == 1u) { v = gelu(v); }
      if ((flags & 4u) != 0u) { v += E[eOff + r * eStride + n]; }
      let yi = yOff + r * yStride + n;
      if ((flags & 2u) != 0u) { v += Y[yi]; }
      Y[yi] = v;
    }
  }
}`;

// Same contract as MATMUL with a 128x64 tile: 256 threads, 8x4 outputs each, vec4 reads from shared memory.
const MATMUL2 = (wt: 'f16' | 'f32') => /* wgsl */ `
${wt === 'f16' ? 'enable f16;' : ''}
${COMMON}
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> Wt: array<${wt}>;
@group(0) @binding(2) var<storage, read> Bi: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<storage, read> E: array<f32>;
@group(0) @binding(5) var<storage, read> P: array<u32>;
var<workgroup> As: array<vec4<f32>, 512>; // [16 k][32 row quads]
var<workgroup> Bs: array<vec4<f32>, 256>; // [16 k][16 col quads]
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  let R = P[0]; let act = P[1]; let flags = P[2];
  let gb = 4u + wg.z * 12u;
  let aOff = P[gb]; let aStride = P[gb + 1u]; let K = P[gb + 2u]; let wOff = P[gb + 3u]; let wStride = P[gb + 4u];
  let N = P[gb + 5u]; let bOff = P[gb + 6u]; let yOff = P[gb + 7u]; let yStride = P[gb + 8u];
  let eOff = P[gb + 9u]; let eStride = P[gb + 10u];
  let m0 = wg.y * 128u; let n0 = wg.x * 64u;
  if (n0 >= N || m0 >= R) { return; }
  var acc0: array<vec4<f32>, 4>;
  var acc1: array<vec4<f32>, 4>;
  let kp = li % 8u; let aq = li / 8u;
  let wk = li / 16u; let wn = (li % 16u) * 4u;
  for (var k0 = 0u; k0 < K; k0 += 16u) {
    var av0 = vec4<f32>(0.0); var av1 = vec4<f32>(0.0);
    let gk = k0 + 2u * kp;
    for (var r = 0u; r < 4u; r++) {
      let gr = m0 + aq * 4u + r;
      if (gr < R) {
        let base = aOff + gr * aStride + gk;
        if (gk < K) { av0[r] = A[base]; }
        if (gk + 1u < K) { av1[r] = A[base + 1u]; }
      }
    }
    let gk2 = k0 + wk;
    var wv = vec4<f32>(0.0);
    if (gk2 < K) {
      let base = wOff + gk2 * wStride + n0 + wn;
      if (n0 + wn + 3u < N) {
        wv = vec4<f32>(f32(Wt[base]), f32(Wt[base + 1u]), f32(Wt[base + 2u]), f32(Wt[base + 3u]));
      } else {
        for (var j = 0u; j < 4u; j++) { if (n0 + wn + j < N) { wv[j] = f32(Wt[base + j]); } }
      }
    }
    workgroupBarrier();
    As[(2u * kp) * 32u + aq] = av0;
    As[(2u * kp + 1u) * 32u + aq] = av1;
    Bs[wk * 16u + wn / 4u] = wv;
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) {
      let a0 = As[kk * 32u + lid.y];
      let a1 = As[kk * 32u + 16u + lid.y];
      let b = Bs[kk * 16u + lid.x];
      for (var i = 0u; i < 4u; i++) {
        acc0[i] = fma(vec4<f32>(a0[i]), b, acc0[i]);
        acc1[i] = fma(vec4<f32>(a1[i]), b, acc1[i]);
      }
    }
  }
  for (var h = 0u; h < 2u; h++) {
    for (var i = 0u; i < 4u; i++) {
      let r = m0 + h * 64u + lid.y * 4u + i;
      if (r >= R) { continue; }
      let accv = select(acc0[i], acc1[i], h == 1u);
      for (var j = 0u; j < 4u; j++) {
        let n = n0 + lid.x * 4u + j;
        if (n >= N) { continue; }
        var v = accv[j];
        if ((flags & 1u) != 0u) { v += Bi[bOff + n]; }
        if (act == 1u) { v = gelu(v); }
        if ((flags & 4u) != 0u) { v += E[eOff + r * eStride + n]; }
        let yi = yOff + r * yStride + n;
        if ((flags & 2u) != 0u) { v += Y[yi]; }
        Y[yi] = v;
      }
    }
  }
}`;

// Row LayerNorm over W. P: [rows, mode(0 set, 1 add), inOff, outOff, rowsPerGroup, groupBase, pre, _]
const LAYERNORM = (W: number) => /* wgsl */ `
const W = ${W}u;
const VPT = ${Math.ceil(W / 128)}u;
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> Y: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read> PS: array<f32>;
@group(0) @binding(5) var<storage, read> PT: array<f32>;
@group(0) @binding(6) var<storage, read> P: array<u32>;
var<workgroup> red: array<f32, 128>;
fn reduce(li: u32, v: f32) -> f32 {
  red[li] = v;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (li < s) { red[li] += red[li + s]; }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_index) li: u32) {
  let row = wg.y * nw.x + wg.x;
  if (row >= P[0]) { return; }
  let xi = P[2] + row * W; let yi = P[3] + row * W;
  let gi = (row / P[4] + P[5]) * W;
  let pre = P[6] != 0u;
  var v: array<f32, VPT>;
  var s = 0.0;
  for (var j = 0u; j < VPT; j++) {
    let c = li + j * 128u;
    if (c < W) { var x = X[xi + c]; if (pre) { x = x * PS[c] + PT[c]; } v[j] = x; s += x; }
  }
  let mean = reduce(li, s) / f32(W);
  var q = 0.0;
  for (var j = 0u; j < VPT; j++) { let c = li + j * 128u; if (c < W) { let d = v[j] - mean; q += d * d; } }
  let inv = inverseSqrt(reduce(li, q) / f32(W) + 1e-5);
  for (var j = 0u; j < VPT; j++) {
    let c = li + j * 128u;
    if (c < W) {
      let o = (v[j] - mean) * inv * G[gi + c] + B[gi + c];
      if (P[1] == 1u) { Y[yi + c] += o; } else { Y[yi + c] = o; }
    }
  }
}`;

// Encoder LayerNorm over each (frame, band) slice of the spectrum. P: [T, nb, F]
const ENC_LN = /* wgsl */ `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> Y: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read> Ed: array<u32>;
@group(0) @binding(5) var<storage, read> P: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_index) li: u32) {
  let idx = (wg.y * nw.x + wg.x) * 64u + li;
  let T = P[0]; let nb = P[1]; let F = P[2];
  if (idx >= T * nb) { return; }
  let t = idx / nb; let b = idx % nb;
  let s = Ed[2u * b]; let e = Ed[2u * b + 1u];
  let n = 2u * (e - s);
  let base = (t * F + s) * 2u;
  var sum = 0.0;
  for (var k = 0u; k < n; k++) { sum += X[base + k]; }
  let mean = sum / f32(n);
  var q = 0.0;
  for (var k = 0u; k < n; k++) { let d = X[base + k] - mean; q += d * d; }
  let inv = inverseSqrt(q / f32(n) + 1e-5);
  for (var k = 0u; k < n; k++) { Y[base + k] = (X[base + k] - mean) * inv * G[2u * s + k] + B[2u * s + k]; }
}`;

// Flash-style attention, one workgroup per (64 queries, head, sequence); rows are seq * S + pos.
// Vectorized vec4f inner loop over HD4 = HD / 4. P: [S, rope, excl, _]
const ATTENTION = (W: number, H: number, KT: number) => {
  const HD = W / H;
  const HD4 = HD / 4;
  const HALF = HD / 2;
  const HALF4 = HALF / 4;
  return /* wgsl */ `
const W = ${W}u;
const HD = ${HD}u;
const HD4 = ${HD4}u;
const HALF = ${HALF}u;
const HALF4 = ${HALF4}u;
const KT = ${KT}u;
@group(0) @binding(0) var<storage, read> QKV: array<f32>;
@group(0) @binding(1) var<storage, read_write> O: array<f32>;
@group(0) @binding(2) var<storage, read> RT: array<f32>;
@group(0) @binding(3) var<storage, read> P: array<u32>;
var<workgroup> Ks: array<vec4<f32>, ${KT * HD4}>;
var<workgroup> Vs: array<vec4<f32>, ${KT * HD4}>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let S = P[0]; let rope = P[1] != 0u; let excl = P[2] != 0u;
  let head = wg.y; let rowBase = wg.z * S;
  let qi = wg.x * 64u + li;
  let valid = qi < S;
  let qpos = min(qi, S - 1u);
  let qb = (rowBase + qpos) * 3u * W + head * HD;
  var q: array<vec4<f32>, ${HD4}>;
  for (var d4 = 0u; d4 < HD4; d4++) {
    let b = qb + d4 * 4u;
    q[d4] = vec4<f32>(QKV[b], QKV[b + 1u], QKV[b + 2u], QKV[b + 3u]);
  }
  if (rope) {
    for (var i4 = 0u; i4 < HALF4; i4++) {
      var x1 = q[i4];
      var x2 = q[i4 + HALF4];
      var c = vec4<f32>(0.0);
      var s = vec4<f32>(0.0);
      for (var k = 0u; k < 4u; k++) {
        let rtIdx = (qpos * HALF + i4 * 4u + k) * 2u;
        c[k] = RT[rtIdx];
        s[k] = RT[rtIdx + 1u];
      }
      q[i4] = x1 * c - x2 * s;
      q[i4 + HALF4] = x1 * s + x2 * c;
    }
  }
  let scale = inverseSqrt(f32(HD));
  for (var d4 = 0u; d4 < HD4; d4++) { q[d4] *= scale; }
  var m = -1e30; var l = 0.0;
  var acc: array<vec4<f32>, ${HD4}>;
  for (var k0 = 0u; k0 < S; k0 += KT) {
    for (var e = li; e < KT * HD4; e += 64u) {
      let j = e / HD4; let d4 = e % HD4; let kp = k0 + j;
      var kv = vec4<f32>(0.0); var vv = vec4<f32>(0.0);
      if (kp < S) {
        let kb = (rowBase + kp) * 3u * W + W + head * HD;
        let kb4 = kb + d4 * 4u;
        kv = vec4<f32>(QKV[kb4], QKV[kb4 + 1u], QKV[kb4 + 2u], QKV[kb4 + 3u]);
        if (rope) {
          let iBase = (d4 % HALF4) * 4u;
          var c = vec4<f32>(0.0);
          var s = vec4<f32>(0.0);
          for (var k = 0u; k < 4u; k++) {
            let rtIdx = (kp * HALF + iBase + k) * 2u;
            c[k] = RT[rtIdx];
            s[k] = RT[rtIdx + 1u];
          }
          if (d4 < HALF4) {
            let p4 = kb4 + HALF;
            let hi = vec4<f32>(QKV[p4], QKV[p4 + 1u], QKV[p4 + 2u], QKV[p4 + 3u]);
            kv = kv * c - hi * s;
          } else {
            let p4 = kb4 - HALF;
            let lo = vec4<f32>(QKV[p4], QKV[p4 + 1u], QKV[p4 + 2u], QKV[p4 + 3u]);
            kv = lo * s + kv * c;
          }
        }
        let vb4 = kb4 + W;
        vv = vec4<f32>(QKV[vb4], QKV[vb4 + 1u], QKV[vb4 + 2u], QKV[vb4 + 3u]);
      }
      Ks[e] = kv; Vs[e] = vv;
    }
    workgroupBarrier();
    let nk = min(KT, S - k0);
    var sc: array<f32, ${KT}>;
    var tmax = -1e30;
    for (var j = 0u; j < KT; j++) {
      var s = 0.0;
      let jBase = j * HD4;
      for (var d4 = 0u; d4 < HD4; d4++) { s += dot(q[d4], Ks[jBase + d4]); }
      s = select(-1e30, s, j < nk);
      sc[j] = s; tmax = max(tmax, s);
    }
    let mn = max(m, tmax);
    let corr = exp(m - mn);
    l *= corr;
    for (var d4 = 0u; d4 < HD4; d4++) { acc[d4] *= corr; }
    for (var j = 0u; j < KT; j++) {
      let p = select(0.0, exp(sc[j] - mn), j < nk);
      l += p;
      let jBase = j * HD4;
      for (var d4 = 0u; d4 < HD4; d4++) { acc[d4] = fma(vec4<f32>(p), Vs[jBase + d4], acc[d4]); }
    }
    m = mn;
    workgroupBarrier();
  }
  if (!valid) { return; }
  let il = 1.0 / l;
  for (var d4 = 0u; d4 < HD4; d4++) { acc[d4] *= il; }
  if (excl) {
    var ov = 0.0; var vv = 0.0;
    for (var d4 = 0u; d4 < HD4; d4++) {
      let b = qb + 2u * W + d4 * 4u;
      let v = vec4<f32>(QKV[b], QKV[b + 1u], QKV[b + 2u], QKV[b + 3u]);
      ov += dot(acc[d4], v);
      vv += dot(v, v);
    }
    let coef = ov / max(vv, 1e-6);
    for (var d4 = 0u; d4 < HD4; d4++) {
      let b = qb + 2u * W + d4 * 4u;
      let v = vec4<f32>(QKV[b], QKV[b + 1u], QKV[b + 2u], QKV[b + 3u]);
      acc[d4] -= coef * v;
    }
  }
  let ob = (rowBase + qi) * W + head * HD;
  for (var d4 = 0u; d4 < HD4; d4++) {
    let b = ob + d4 * 4u;
    let v = acc[d4];
    O[b] = v.x; O[b + 1u] = v.y; O[b + 2u] = v.z; O[b + 3u] = v.w;
  }
}`;
};

// Depthwise causal conv (+SiLU) along each sequence, on the u half of in_proj's output. P: [R, S, dir, _]
const CONV = (I: number, KC: number) => /* wgsl */ `
${COMMON}
const I = ${I}u;
const KC = ${KC}u;
@group(0) @binding(0) var<storage, read> XZ: array<f32>;
@group(0) @binding(1) var<storage, read_write> U: array<f32>;
@group(0) @binding(2) var<storage, read> CW: array<f32>;
@group(0) @binding(3) var<storage, read> CB: array<f32>;
@group(0) @binding(4) var<storage, read> P: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_index) li: u32) {
  let idx = (wg.y * nw.x + wg.x) * 64u + li;
  let R = P[0]; let S = P[1]; let back = P[2] != 0u;
  if (idx >= R * I) { return; }
  let r = idx / I; let c = idx % I;
  let pos = i32(r % S); let base = r - u32(pos);
  var acc = CB[c];
  for (var j = 0u; j < KC; j++) {
    var src = pos - i32(KC - 1u) + i32(j);
    if (back) { src = pos + i32(KC - 1u) - i32(j); }
    if (src >= 0 && src < i32(S)) { acc = fma(CW[c * KC + j], XZ[(base + u32(src)) * 2u * I + c], acc); }
  }
  U[idx] = silu(acc);
}`;

// Selective scan, one thread per (sequence, channel), sequential over the sequence; delta, D skip and the
// SiLU(z) gate fused. Cooperative shared-memory DBC load + vec4 packing when DTR%4==0 && NS%4==0. Writes y over u. P: [S, dir, _, _]
const SCAN = (I: number, NS: number, DTR: number) => {
  const DB = DTR + 2 * NS;
  if (DTR % 4 === 0 && NS % 4 === 0 && DB <= 64) {
    const DTR4 = DTR / 4;
    const NS4 = NS / 4;
    return /* wgsl */ `
${COMMON}
const I = ${I}u;
const NS = ${NS}u;
const NS4 = ${NS4}u;
const DTR = ${DTR}u;
const DTR4 = ${DTR4}u;
const DB = ${DB}u;
@group(0) @binding(0) var<storage, read_write> U: array<f32>;
@group(0) @binding(1) var<storage, read> XZ: array<f32>;
@group(0) @binding(2) var<storage, read> DBC: array<f32>;
@group(0) @binding(3) var<storage, read> DTW: array<f32>;
@group(0) @binding(4) var<storage, read> DTB: array<f32>;
@group(0) @binding(5) var<storage, read> Am: array<f32>;
@group(0) @binding(6) var<storage, read> Dv: array<f32>;
@group(0) @binding(7) var<storage, read> P: array<u32>;
var<workgroup> sDBC: array<f32, ${DB}>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let c = wg.x * 64u + li;
  let isAct = c < I;
  let S = P[0]; let back = P[1] != 0u;
  let rowBase = wg.y * S;
  var dtw: array<vec4<f32>, DTR4>;
  var a: array<vec4<f32>, NS4>;
  var h: array<vec4<f32>, NS4>;
  var dtb = 0.0;
  var dskip = 0.0;
  if (isAct) {
    for (var i4 = 0u; i4 < DTR4; i4++) {
      let b = c * DTR + i4 * 4u;
      dtw[i4] = vec4<f32>(DTW[b], DTW[b + 1u], DTW[b + 2u], DTW[b + 3u]);
    }
    for (var n4 = 0u; n4 < NS4; n4++) {
      let b = c * NS + n4 * 4u;
      a[n4] = vec4<f32>(Am[b], Am[b + 1u], Am[b + 2u], Am[b + 3u]);
      h[n4] = vec4<f32>(0.0);
    }
    dtb = DTB[c];
    dskip = Dv[c];
  }
  for (var step = 0u; step < S; step++) {
    var pos = step;
    if (back) { pos = S - 1u - step; }
    let r = rowBase + pos;
    let db = r * DB;
    if (li < DB) { sDBC[li] = DBC[db + li]; }
    workgroupBarrier();
    if (isAct) {
      var dl = 0.0;
      for (var i4 = 0u; i4 < DTR4; i4++) {
        let b = i4 * 4u;
        dl += dot(vec4<f32>(sDBC[b], sDBC[b + 1u], sDBC[b + 2u], sDBC[b + 3u]), dtw[i4]);
      }
      let delta = softplus(dl + dtb);
      let u = U[r * I + c];
      let du = delta * u;
      var y = 0.0;
      for (var n4 = 0u; n4 < NS4; n4++) {
        let bOff = DTR + n4 * 4u;
        let cOff = DTR + NS + n4 * 4u;
        let bVec = vec4<f32>(sDBC[bOff], sDBC[bOff + 1u], sDBC[bOff + 2u], sDBC[bOff + 3u]);
        let cVec = vec4<f32>(sDBC[cOff], sDBC[cOff + 1u], sDBC[cOff + 2u], sDBC[cOff + 3u]);
        h[n4] = exp(delta * a[n4]) * h[n4] + du * bVec;
        y += dot(h[n4], cVec);
      }
      y += u * dskip;
      U[r * I + c] = y * silu(XZ[r * 2u * I + I + c]);
    }
    workgroupBarrier();
  }
}`;
  }
  return /* wgsl */ `
${COMMON}
const I = ${I}u;
const NS = ${NS}u;
const DTR = ${DTR}u;
const DB = ${DB}u;
@group(0) @binding(0) var<storage, read_write> U: array<f32>;
@group(0) @binding(1) var<storage, read> XZ: array<f32>;
@group(0) @binding(2) var<storage, read> DBC: array<f32>;
@group(0) @binding(3) var<storage, read> DTW: array<f32>;
@group(0) @binding(4) var<storage, read> DTB: array<f32>;
@group(0) @binding(5) var<storage, read> Am: array<f32>;
@group(0) @binding(6) var<storage, read> Dv: array<f32>;
@group(0) @binding(7) var<storage, read> P: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let c = wg.x * 64u + li;
  if (c >= I) { return; }
  let S = P[0]; let back = P[1] != 0u;
  let rowBase = wg.y * S;
  var dtw: array<f32, DTR>;
  for (var i = 0u; i < DTR; i++) { dtw[i] = DTW[c * DTR + i]; }
  var a: array<f32, NS>; var h: array<f32, NS>;
  for (var n = 0u; n < NS; n++) { a[n] = Am[c * NS + n]; h[n] = 0.0; }
  let dtb = DTB[c]; let dskip = Dv[c];
  for (var step = 0u; step < S; step++) {
    var pos = step;
    if (back) { pos = S - 1u - step; }
    let r = rowBase + pos;
    let db = r * DB;
    var dl = 0.0;
    for (var i = 0u; i < DTR; i++) { dl = fma(DBC[db + i], dtw[i], dl); }
    let delta = softplus(dl + dtb);
    let u = U[r * I + c];
    let du = delta * u;
    var y = 0.0;
    for (var n = 0u; n < NS; n++) {
      h[n] = exp(delta * a[n]) * h[n] + du * DBC[db + DTR + n];
      y = fma(h[n], DBC[db + DTR + NS + n], y);
    }
    y += u * dskip;
    U[r * I + c] = y * silu(XZ[r * 2u * I + I + c]);
  }
}`;
};

// [A][B][W4] -> [B][A][W4] in vec4s. P: [A, B, W4]
const TRANSPOSE = /* wgsl */ `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(2) var<storage, read> P: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_index) li: u32) {
  let idx = (wg.y * nw.x + wg.x) * 64u + li;
  let A = P[0]; let B = P[1]; let W4 = P[2];
  if (idx >= A * B * W4) { return; }
  let w = idx % W4; let rest = idx / W4; let b = rest % B; let a = rest / B;
  Y[(b * A + a) * W4 + w] = X[idx];
}`;

// Decoder output -> complex correction. P: [n (= T * F), bound bits]
const CORRECTION = /* wgsl */ `
${COMMON}
@group(0) @binding(0) var<storage, read> RAW: array<vec4f>;
@group(0) @binding(1) var<storage, read> SP: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> C: array<vec2f>;
@group(0) @binding(3) var<storage, read> P: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_index) li: u32) {
  let idx = (wg.y * nw.x + wg.x) * 64u + li;
  if (idx >= P[0]) { return; }
  let bound = bitcast<f32>(P[1]);
  let r = RAW[idx]; let s = SP[idx];
  let mre = 2.0 * tanh_(r.x); let mim = 2.0 * tanh_(r.y);
  let c2 = tanh_(r.z); let c3 = tanh_(r.w);
  let nrm = max(sqrt(c2 * c2 + c3 * c3), 1.0);
  let mag = bound * sqrt(s.x * s.x + s.y * s.y);
  C[idx] = vec2f(s.x * mre - s.y * mim + c2 / nrm * mag, s.x * mim + s.y * mre + c3 / nrm * mag);
}`;

const ACT_NONE = 0;
const ACT_GELU = 1;

export function bytesNeeded(
  manifest: ModelManifest,
  { f16 = true, rows = 8192 }: { f16?: boolean; rows?: number } = {},
): BytesNeededEstimate {
  const c = manifest.config;
  const W = c.width;
  const nb = c.bands.length;
  const F = c.n_fft / 2 + 1;
  const Tmax = Math.floor((c.chunk_seconds * c.sample_rate) / c.hop) + 1;
  let wb = 0;
  for (const t of Object.values(manifest.tensors)) {
    wb += t.dtype === 'f16' && !f16 ? t.bytes * 2 : t.bytes;
  }
  const full = 2 * nb * Tmax * W * 4 + Tmax * F * (2 + 2 + 4 + 2) * 4 * 2; // X, Xb; spec, nspec, raw, corr (+ readback)
  const rowBytes = (10 * W + c.dt_rank + 2 * c.d_state) * 4;
  return { weights: wb, fixed: full, rowBytes, total: wb + full + rows * rowBytes, Tmax };
}

interface MatmulGroup {
  aOff: number;
  aStride: number;
  K: number;
  wOff?: number;
  wStride: number;
  N: number;
  bOff?: number;
  yOff?: number;
  yStride: number;
  eOff?: number;
  eStride?: number;
}

interface PlannedOp {
  pipe: GPUComputePipeline;
  bg: GPUBindGroup | null;
  wg: [number, number, number];
  name: string;
  flop: number;
}

interface PendingOp {
  pipe: GPUComputePipeline;
  bufs: GPUBuffer[];
  prm: { off: number; size: number };
}

interface ExecutionPlan {
  ops: PlannedOp[];
  marks: number[];
  pbuf: GPUBuffer;
}

// opts: { f16: bool (use fp16 weights if the device supports shader-f16), budget: bytes for everything }
export async function createEngine(
  device: GPUDevice,
  manifest: ModelManifest,
  blob: ArrayBuffer,
  opts: EngineOptions = {},
): Promise<VoiceIsolatorEngine> {
  const c = manifest.config;
  if (c.causal) throw new Error('this engine runs the offline model');
  const W = c.width;
  const H = c.heads;
  const HD = W / H;
  const I = c.inner;
  const NS = c.d_state;
  const DTR = c.dt_rank;
  const KC = c.d_conv;
  const bands = c.bands;
  const nb = bands.length;
  const F = c.n_fft / 2 + 1;
  const packF16 = manifest.tensors['enc.w'].dtype === 'f16';
  const f16 = packF16 && opts.f16 !== false && device.features.has('shader-f16');
  const lim = device.limits;
  const KT = lim.maxComputeWorkgroupStorageSize >= 2 * 32 * HD * 4 ? 32 : 16;
  const est = bytesNeeded(manifest, { f16, rows: 0 });
  const Tmax = est.Tmax;
  const Nmax = nb * Tmax;
  const budget = opts.budget ?? 768 * 2 ** 20;
  let rows = Math.floor((budget - est.weights - est.fixed) / est.rowBytes);
  rows = Math.min(
    rows,
    Nmax,
    Math.floor(lim.maxStorageBufferBindingSize / (4 * W * 4)),
    Math.floor(lim.maxBufferSize / (4 * W * 4)),
  );
  if (rows < Math.max(Tmax, nb)) throw new Error('not enough GPU memory for this model');
  if (2 * nb * Tmax * W * 4 > 2 * lim.maxStorageBufferBindingSize) {
    throw new Error('GPU buffer limit too small');
  }
  const Rt = rows;

  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const allBuffers: GPUBuffer[] = [];
  const buf = (bytes: number, u: number = usage): GPUBuffer => {
    const b = device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage: u });
    allBuffers.push(b);
    return b;
  };

  // ---------------------------------------------------------------- weights
  const wts: Record<string, GPUBuffer> = {};
  for (const [name, t] of Object.entries(manifest.tensors)) {
    let data = new Uint8Array(blob, t.offset, t.bytes);
    if (t.dtype === 'f16' && !f16) {
      const h = new Uint16Array(blob, t.offset, t.bytes / 2);
      const f = new Float32Array(h.length);
      for (let i = 0; i < h.length; i++) f[i] = F16_TABLE[h[i]];
      data = new Uint8Array(f.buffer);
    }
    const b = buf(data.byteLength);
    device.queue.writeBuffer(b, 0, data.buffer as ArrayBuffer, data.byteOffset, Math.ceil(data.byteLength / 4) * 4);
    wts[name] = b;
  }
  const w = (n: string): GPUBuffer => {
    if (!wts[n]) throw new Error('missing weight ' + n);
    return wts[n];
  };
  const edgeBuf = buf(nb * 8);
  device.queue.writeBuffer(edgeBuf, 0, new Uint32Array(bands.flat()));
  const half = HD / 2;
  const rope = new Float32Array(Tmax * half * 2);
  for (let i = 0; i < half; i++) {
    const inv = Math.fround(Math.pow(10000, Math.fround(-i / half)));
    for (let t = 0; t < Tmax; t++) {
      const ang = Math.fround(t * inv);
      rope[(t * half + i) * 2] = Math.cos(ang);
      rope[(t * half + i) * 2 + 1] = Math.sin(ang);
    }
  }
  const ropeBuf = buf(rope.byteLength);
  device.queue.writeBuffer(ropeBuf, 0, rope);

  // ---------------------------------------------------------------- activations (allocated once)
  const specBuf = buf(Tmax * F * 2 * 4);
  const nspecBuf = buf(Tmax * F * 2 * 4);
  const rawBuf = buf(Tmax * F * 4 * 4);
  const corrBuf = buf(Tmax * F * 2 * 4);
  const readBuf = buf(Tmax * F * 2 * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
  const X = buf(Nmax * W * 4);
  const Xb = buf(Nmax * W * 4);
  const B1 = buf(Rt * 4 * W * 4);
  const B2 = buf(Rt * 3 * W * 4);
  const B3 = buf(Rt * 2 * W * 4);
  const B4 = buf(Rt * W * 4);
  const B5 = buf(Rt * (DTR + 2 * NS) * 4);
  const dummy = buf(16);
  const gpuBytes = allBuffers.reduce((s, b) => s + b.size, 0);

  // ---------------------------------------------------------------- pipelines
  const useMm1 = opts.mm === 1 || (opts.mm == null && Boolean(opts.mobile));
  const mk = (code: string): Promise<GPUComputePipeline> =>
    device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
    });
  const [mm, ln, encln, attn, conv, scan, tr, corr] = await Promise.all([
    mk((useMm1 ? MATMUL : MATMUL2)(f16 ? 'f16' : 'f32')),
    mk(LAYERNORM(W)),
    mk(ENC_LN),
    mk(ATTENTION(W, H, KT)),
    mk(CONV(I, KC)),
    mk(SCAN(I, NS, DTR)),
    mk(TRANSPOSE),
    mk(CORRECTION),
  ]);
  const pipes = { mm, ln, encln, attn, conv, scan, tr, corr };

  // ---------------------------------------------------------------- plans (one per frame count)
  const plans = new Map<number, ExecutionPlan>();
  function buildPlan(T: number): ExecutionPlan {
    const N = nb * T;
    const ops: PlannedOp[] = [];
    const words: number[] = [];
    const params = (arr: number[]) => {
      while (words.length % 64) words.push(0); // 256-byte aligned
      const off = words.length * 4;
      words.push(...arr);
      return { off, size: Math.max(16, arr.length * 4) };
    };
    const pending: PendingOp[] = [];
    const pname = new Map<GPUComputePipeline, string>(Object.entries(pipes).map(([k, v]) => [v, k]));
    const op = (
      pipe: GPUComputePipeline,
      bufs: GPUBuffer[],
      p: number[],
      wgx: number,
      wgy = 1,
      wgz = 1,
      name: string | null = null,
      flop = 0,
    ) => {
      const prm = params(p);
      pending.push({ pipe, bufs, prm });
      ops.push({ pipe, bg: null, wg: [wgx, wgy, wgz], name: name || pname.get(pipe) || 'op', flop });
    };
    const lin = (n: number): [number, number] => [Math.min(n, 32768), Math.ceil(n / 32768)];
    // matmul over groups g: { aOff, aStride, K, wOff, wStride, N, bOff, yOff, yStride, eOff, eStride }
    const mm = (
      Abuf: GPUBuffer,
      Wbuf: GPUBuffer,
      Bbuf: GPUBuffer | null,
      Ybuf: GPUBuffer,
      Ebuf: GPUBuffer | null,
      R: number,
      groups: MatmulGroup[],
      { act = ACT_NONE, accum = false }: { act?: number; accum?: boolean } = {},
    ) => {
      const flags = (Bbuf ? 1 : 0) | (accum ? 2 : 0) | (Ebuf ? 4 : 0);
      const p = [R, act, flags, 0];
      let nmax = 0;
      let flop = 0;
      for (const g of groups) {
        flop += 2 * R * g.K * g.N;
        p.push(
          g.aOff,
          g.aStride,
          g.K,
          g.wOff ?? 0,
          g.wStride,
          g.N,
          g.bOff ?? 0,
          g.yOff ?? 0,
          g.yStride,
          g.eOff ?? 0,
          g.eStride ?? 0,
          0,
        );
        nmax = Math.max(nmax, g.N);
      }
      op(
        pipes.mm,
        [Abuf, Wbuf, Bbuf || dummy, Ybuf, Ebuf || dummy],
        p,
        Math.ceil(nmax / 64),
        Math.ceil(R / (opts.mm === 1 ? 64 : 128)),
        groups.length,
        `mm K${groups[0].K} N${nmax}${groups.length > 1 ? ' x' + groups.length : ''}`,
        flop,
      );
    };
    const dense = (
      Abuf: GPUBuffer,
      aOff: number,
      aStride: number,
      K: number,
      Wn: string,
      Bn: string | null,
      Ybuf: GPUBuffer,
      yOff: number,
      yStride: number,
      Nout: number,
      R: number,
      o: { act?: number; accum?: boolean; E?: GPUBuffer | null; eOff?: number; eStride?: number } = {},
    ) =>
      mm(
        Abuf,
        w(Wn),
        Bn ? w(Bn) : null,
        Ybuf,
        o.E || null,
        R,
        [{ aOff, aStride, K, wStride: Nout, N: Nout, yOff, yStride, eOff: o.eOff, eStride: o.eStride }],
        o,
      );
    const ln = (
      Xin: GPUBuffer,
      inOff: number,
      Yout: GPUBuffer,
      outOff: number,
      rowsN: number,
      Gn: string,
      Bn: string,
      {
        add = false,
        rowsPerGroup = 1 << 30,
        groupBase = 0,
        pre = false,
      }: { add?: boolean; rowsPerGroup?: number; groupBase?: number; pre?: boolean } = {},
    ) => {
      const [x, y] = lin(rowsN);
      op(
        pipes.ln,
        [Xin, Yout, w(Gn), w(Bn), pre ? w('dec.pre_s') : dummy, pre ? w('dec.pre_t') : dummy],
        [rowsN, add ? 1 : 0, inOff, outOff, rowsPerGroup, groupBase, pre ? 1 : 0, 0],
        x,
        y,
      );
    };
    const transpose = (src: GPUBuffer, dst: GPUBuffer, A: number, B: number) => {
      const n = A * B * (W / 4);
      const [x, y] = lin(Math.ceil(n / 64));
      op(pipes.tr, [src, dst], [A, B, W / 4], x, y);
    };

    // encoder
    {
      const [x, y] = lin(Math.ceil(N / 64));
      op(pipes.encln, [specBuf, nspecBuf, w('enc.ln_w'), w('enc.ln_b'), edgeBuf], [T, nb, F], x, y);
      mm(
        nspecBuf,
        w('enc.w'),
        w('enc.b'),
        X,
        null,
        T,
        bands.map(([s, e], b) => ({
          aOff: 2 * s,
          aStride: 2 * F,
          K: 2 * (e - s),
          wOff: 2 * s * W,
          wStride: W,
          N: W,
          bOff: b * W,
          yOff: b * T * W,
          yStride: W,
        })),
      );
    }

    const transformer = (
      Xs: GPUBuffer,
      p: string,
      S: number,
      nSeq: number,
      G: number,
      ropeOn: boolean,
      excl: boolean,
    ) => {
      for (let s0 = 0; s0 < nSeq; s0 += G) {
        const R = Math.min(G, nSeq - s0) * S;
        const r0 = s0 * S * W;
        ln(Xs, r0, B4, 0, R, p + 'ln1_w', p + 'ln1_b');
        dense(B4, 0, W, W, p + 'qkv_w', p + 'qkv_b', B2, 0, 3 * W, 3 * W, R);
        op(pipes.attn, [B2, B3, ropeBuf], [S, ropeOn ? 1 : 0, excl ? 1 : 0, 0], Math.ceil(S / 64), H, R / S);
        dense(B3, 0, W, W, p + 'proj_w', p + 'proj_b', Xs, r0, W, W, R, { accum: true });
        ln(Xs, r0, B4, 0, R, p + 'ln2_w', p + 'ln2_b');
        dense(B4, 0, W, W, p + 'fc1_w', p + 'fc1_b', B1, 0, 4 * W, 4 * W, R, { act: ACT_GELU });
        dense(B1, 0, 4 * W, 4 * W, p + 'fc2_w', p + 'fc2_b', Xs, r0, W, W, R, { accum: true });
      }
    };
    const mamba = (Xs: GPUBuffer, p: string, S: number, nSeq: number, G: number) => {
      for (let s0 = 0; s0 < nSeq; s0 += G) {
        const nS = Math.min(G, nSeq - s0);
        const R = nS * S;
        const r0 = s0 * S * W;
        (['f', 'b'] as const).forEach((d, di) => {
          const q = p + d + '.';
          dense(Xs, r0, W, W, q + 'in_w', null, B1, 0, 2 * I, 2 * I, R);
          const [x, y] = lin(Math.ceil((R * I) / 64));
          op(pipes.conv, [B1, B2, w(q + 'conv_w'), w(q + 'conv_b')], [R, S, di, 0], x, y);
          dense(B2, 0, I, I, q + 'xproj_w', null, B5, 0, DTR + 2 * NS, DTR + 2 * NS, R);
          op(
            pipes.scan,
            [B2, B1, B5, w(q + 'dt_w'), w(q + 'dt_b'), w(q + 'A'), w(q + 'D')],
            [S, di, 0, 0],
            Math.ceil(I / 64),
            nS,
          );
          dense(B2, 0, I, I, q + 'out_w', null, B3, di * W, 2 * W, W, R, { E: Xs, eOff: r0, eStride: W });
        });
        dense(B3, 0, 2 * W, 2 * W, p + 'oproj_w', p + 'oproj_b', B4, 0, W, W, R);
        ln(B4, 0, Xs, r0, R, p + 'norm_w', p + 'norm_b', { add: true });
      }
    };

    const Gt = Math.max(1, Math.floor(Rt / T));
    const Gb = Math.max(1, Math.floor(Rt / nb));
    const marks: number[] = [];
    c.blocks.forEach((kind, i) => {
      const p = `blk${i}.`;
      if (kind === 'transformer') transformer(X, p + 't.', T, nb, Gt, true, c.excl_time);
      else mamba(X, p + 't.', T, nb, Gt);
      transpose(X, Xb, nb, T);
      if (kind === 'transformer') transformer(Xb, p + 'b.', nb, T, Gb, false, c.excl_band);
      else mamba(Xb, p + 'b.', nb, T, Gb);
      transpose(Xb, X, T, nb);
      marks.push(ops.length);
    });

    // decoder: per-band heads, G bands at a time
    for (let b0 = 0; b0 < nb; b0 += Gt) {
      const G = Math.min(Gt, nb - b0);
      const R = G * T;
      ln(X, b0 * T * W, B4, 0, R, 'dec.ln_w', 'dec.ln_b', { rowsPerGroup: T, groupBase: b0, pre: true });
      const g1: MatmulGroup[] = [];
      const g2: MatmulGroup[] = [];
      for (let g = 0; g < G; g++) {
        const b = b0 + g;
        const [s, e] = bands[b];
        const bw = e - s;
        g1.push({
          aOff: g * T * W,
          aStride: W,
          K: W,
          wOff: b * W * W,
          wStride: W,
          N: W,
          bOff: b * W,
          yOff: g * T * W,
          yStride: W,
        });
        g2.push({
          aOff: g * T * W,
          aStride: W,
          K: W,
          wOff: W * 4 * s,
          wStride: 4 * bw,
          N: 4 * bw,
          bOff: 4 * s,
          yOff: 4 * s,
          yStride: 4 * F,
        });
      }
      mm(B4, w('dec.w1'), w('dec.b1'), B1, null, T, g1, { act: ACT_GELU });
      mm(B1, w('dec.w2'), w('dec.b2'), rawBuf, null, T, g2);
    }
    {
      const n = T * F;
      const [x, y] = lin(Math.ceil(n / 64));
      const bound = new Uint32Array(new Float32Array([c.bound]).buffer)[0];
      op(pipes.corr, [rawBuf, specBuf, corrBuf], [n, bound], x, y);
    }

    const pbuf = buf(words.length * 4 + 256);
    device.queue.writeBuffer(pbuf, 0, new Uint32Array(words));
    pending.forEach((pd, i) => {
      const entries: GPUBindGroupEntry[] = pd.bufs.map((b, j) => ({ binding: j, resource: { buffer: b } }));
      entries.push({ binding: pd.bufs.length, resource: { buffer: pbuf, offset: pd.prm.off, size: pd.prm.size } });
      ops[i].bg = device.createBindGroup({ layout: pd.pipe.getBindGroupLayout(0), entries });
    });
    return { ops, marks, pbuf };
  }

  async function run(spec: Float32Array, T: number, _opts: { timing?: boolean } = {}): Promise<Float32Array> {
    if (T > Tmax) throw new Error(`at most ${Tmax} frames per call`);
    let plan = plans.get(T);
    if (!plan) {
      if (plans.size >= 4) {
        for (const p of plans.values()) p.pbuf.destroy();
        plans.clear();
      }
      plan = buildPlan(T);
      plans.set(T, plan);
    }
    device.queue.writeBuffer(specBuf, 0, spec.buffer as ArrayBuffer, spec.byteOffset, T * F * 2 * 4);
    // Mobile GPUs: split by every block mark and yield briefly between submits
    // so the OS compositor and GPU watchdog don't hang/TDR. Desktop: 2 submissions.
    let cuts: number[];
    if (opts.mobile) {
      cuts = [];
      for (const m of plan.marks) {
        if (m > 0 && m < plan.ops.length && m > (cuts[cuts.length - 1] ?? 0)) {
          cuts.push(m);
        }
      }
      cuts.push(plan.ops.length);
    } else {
      const mid = plan.marks.length > 3 ? plan.marks[3] : 0;
      cuts = mid > 0 && mid < plan.ops.length ? [mid, plan.ops.length] : [plan.ops.length];
    }

    let start = 0;
    for (const end of cuts) {
      if (end <= start) continue;
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      for (let i = start; i < end; i++) {
        const o = plan.ops[i];
        pass.setPipeline(o.pipe);
        if (o.bg) pass.setBindGroup(0, o.bg);
        pass.dispatchWorkgroups(o.wg[0], o.wg[1], o.wg[2]);
      }
      pass.end();
      const isLast = end === plan.ops.length;
      if (isLast) enc.copyBufferToBuffer(corrBuf, 0, readBuf, 0, T * F * 2 * 4);
      device.queue.submit([enc.finish()]);
      if (opts.mobile && !isLast) {
        await device.queue.onSubmittedWorkDone();
        await new Promise<void>((r) => setTimeout(r, 4));
      }
      start = end;
    }
    await readBuf.mapAsync(GPUMapMode.READ, 0, T * F * 2 * 4);
    const out = new Float32Array(readBuf.getMappedRange(0, T * F * 2 * 4).slice(0));
    readBuf.unmap();
    return out;
  }

  // per-op GPU time, one submission per op (for development only)
  async function profile(spec: Float32Array, T: number): Promise<Record<string, ProfileEntry>> {
    await run(spec, T);
    const plan = plans.get(T);
    const agg: Record<string, ProfileEntry> = {};
    if (!plan) return agg;
    const mb = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    for (const o of plan.ops) {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(o.pipe);
      if (o.bg) pass.setBindGroup(0, o.bg);
      pass.dispatchWorkgroups(o.wg[0], o.wg[1], o.wg[2]);
      pass.end();
      enc.copyBufferToBuffer(dummy, 0, mb, 0, 16);
      const t = performance.now();
      device.queue.submit([enc.finish()]);
      await mb.mapAsync(GPUMapMode.READ);
      mb.unmap();
      const a = (agg[o.name] ||= { n: 0, ms: 0, flop: 0 });
      a.n++;
      a.ms += performance.now() - t;
      a.flop += o.flop;
    }
    mb.destroy();
    return agg;
  }

  return {
    run,
    profile,
    info: {
      f16,
      rows: Rt,
      gpuBytes,
      dispatches: (T: number) => (plans.get(T) || buildPlan(T)).ops.length,
      kt: KT,
    },
    destroy() {
      for (const p of plans.values()) p.pbuf.destroy();
      for (const b of allBuffers) b.destroy();
    },
  };
}
