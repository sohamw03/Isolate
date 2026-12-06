export const DPDF_SR = 48000;
export const DPDF_N_FFT = 960;
export const DPDF_HOP = 480;
export const DPDF_BINS = DPDF_N_FFT / 2 + 1; // 481
export const DPDF_PAD = DPDF_N_FFT / 2; // 480
export const DPDF_LOOKAHEAD_SAMPLES = DPDF_N_FFT * 2; // 1920 (4 hops)

export const DPDF_WINDOW = new Float64Array(DPDF_N_FFT);
for (let i = 0; i < DPDF_N_FFT; i++) {
  const s = Math.sin((0.5 * Math.PI * (i + 0.5)) / DPDF_HOP);
  DPDF_WINDOW[i] = Math.sin(0.5 * Math.PI * s * s);
}

// 960 = 15 * 64 Cooley-Tukey 2D decomposition
const N1 = 15;
const N2 = 64;
const LOG2_N2 = 6;

const REV64 = new Uint32Array(N2);
for (let i = 0; i < N2; i++) {
  let r = 0;
  for (let b = 0; b < LOG2_N2; b++) {
    r |= ((i >> b) & 1) << (LOG2_N2 - 1 - b);
  }
  REV64[i] = r;
}

const COS64 = new Float64Array(N2 / 2);
const SIN64 = new Float64Array(N2 / 2);
for (let i = 0; i < N2 / 2; i++) {
  COS64[i] = Math.cos((2 * Math.PI * i) / N2);
  SIN64[i] = Math.sin((2 * Math.PI * i) / N2);
}

// Precomputed 15-point DFT twiddle table: W_15^(k1 * n1)
const COS15 = new Float64Array(N1 * N1);
const SIN15 = new Float64Array(N1 * N1);
for (let k1 = 0; k1 < N1; k1++) {
  for (let n1 = 0; n1 < N1; n1++) {
    const angle = (2 * Math.PI * k1 * n1) / N1;
    COS15[k1 * N1 + n1] = Math.cos(angle);
    SIN15[k1 * N1 + n1] = Math.sin(angle);
  }
}

// Precomputed 960-point cross-twiddle table: W_960^(k1 * n2)
const COS960 = new Float64Array(N1 * N2);
const SIN960 = new Float64Array(N1 * N2);
for (let k1 = 0; k1 < N1; k1++) {
  for (let n2 = 0; n2 < N2; n2++) {
    const angle = (2 * Math.PI * k1 * n2) / DPDF_N_FFT;
    COS960[k1 * N2 + n2] = Math.cos(angle);
    SIN960[k1 * N2 + n2] = Math.sin(angle);
  }
}

const tmpRe = new Float64Array(DPDF_N_FFT);
const tmpIm = new Float64Array(DPDF_N_FFT);
const fft64Re = new Float64Array(N2);
const fft64Im = new Float64Array(N2);

function fft64InPlace(re: Float64Array, im: Float64Array, sign: -1 | 1): void {
  for (let i = 0; i < N2; i++) {
    const j = REV64[i];
    if (j > i) {
      let t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }
  for (let size = 2; size <= N2; size <<= 1) {
    const half = size >> 1;
    const step = N2 / size;
    for (let start = 0; start < N2; start += size) {
      for (let k = 0; k < half; k++) {
        const wr = COS64[k * step];
        const wi = sign * SIN64[k * step];
        const a = start + k;
        const b = a + half;
        const tr = re[b] * wr - im[b] * wi;
        const ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
      }
    }
  }
}

/**
 * In-place exact 960-point complex FFT (15 x 64 Cooley-Tukey decomposition).
 * `sign = -1` for forward DFT, `sign = +1` for unscaled inverse DFT.
 */
export function fft960(re: Float64Array, im: Float64Array, sign: -1 | 1): void {
  // Step 1: 64 independent 15-point DFTs along n = 64 * n1 + n2, with cross-twiddle
  for (let n2 = 0; n2 < N2; n2++) {
    for (let k1 = 0; k1 < N1; k1++) {
      let sumRe = 0;
      let sumIm = 0;
      const row15 = k1 * N1;
      for (let n1 = 0; n1 < N1; n1++) {
        const idx = n1 * N2 + n2;
        const wr = COS15[row15 + n1];
        const wi = sign * SIN15[row15 + n1];
        const xr = re[idx];
        const xi = im[idx];
        sumRe += xr * wr - xi * wi;
        sumIm += xr * wi + xi * wr;
      }
      const twIdx = k1 * N2 + n2;
      const twr = COS960[twIdx];
      const twi = sign * SIN960[twIdx];
      tmpRe[twIdx] = sumRe * twr - sumIm * twi;
      tmpIm[twIdx] = sumRe * twi + sumIm * twr;
    }
  }

  // Step 2: 15 independent 64-point radix-2 FFTs, writing X[k1 + 15 * k2]
  for (let k1 = 0; k1 < N1; k1++) {
    const base = k1 * N2;
    for (let n2 = 0; n2 < N2; n2++) {
      fft64Re[n2] = tmpRe[base + n2];
      fft64Im[n2] = tmpIm[base + n2];
    }
    fft64InPlace(fft64Re, fft64Im, sign);
    for (let k2 = 0; k2 < N2; k2++) {
      const outIdx = k1 + N1 * k2;
      re[outIdx] = fft64Re[k2];
      im[outIdx] = fft64Im[k2];
    }
  }
}

function clampSample(v: number): number {
  if (v > 1) return 1;
  if (v < -1) return -1;
  return Number.isFinite(v) ? v : 0;
}

/**
 * Returns the number of STFT frames for an input of `length` samples
 * after right-padding by `padRight` zeros.
 */
export function dpdfFrameCount(
  length: number,
  padRight = DPDF_LOOKAHEAD_SAMPLES,
): number {
  return 1 + Math.floor((length + padRight) / DPDF_HOP);
}

/**
 * Full-buffer STFT matching `preprocess_waveform` in `dpdfnet/audio.py`:
 * clamps to [-1, 1], right-pads by `padRight` zeros, then applies `center=True`
 * reflect padding of `DPDF_N_FFT / 2` (or zero-padding when `paddedLength <= 480`).
 * Output layout: `[T, DPDF_BINS, 2]`.
 */
export function dpdfStft(
  x: Float32Array,
  padRight = DPDF_LOOKAHEAD_SAMPLES,
): Float32Array {
  const L = x.length;
  const paddedLength = L + padRight;
  const reflect = paddedLength > DPDF_PAD;

  const paddedAt = (j: number): number => {
    if (j >= L) return 0;
    return clampSample(x[j]);
  };

  const at = (i: number): number => {
    const j = i - DPDF_PAD;
    if (j >= 0 && j < paddedLength) return paddedAt(j);
    if (!reflect) return 0;
    return j < 0 ? paddedAt(-j) : paddedAt(2 * paddedLength - 2 - j);
  };

  const T = dpdfFrameCount(L, padRight);
  const out = new Float32Array(T * DPDF_BINS * 2);
  const re = new Float64Array(DPDF_N_FFT);
  const im = new Float64Array(DPDF_N_FFT);

  for (let t = 0; t < T; t++) {
    const o = t * DPDF_HOP;
    for (let n = 0; n < DPDF_N_FFT; n++) {
      re[n] = at(o + n) * DPDF_WINDOW[n];
      im[n] = 0;
    }
    fft960(re, im, -1);
    const base = t * DPDF_BINS * 2;
    for (let k = 0; k < DPDF_BINS; k++) {
      out[base + 2 * k] = re[k];
      out[base + 2 * k + 1] = im[k];
    }
  }
  return out;
}

/**
 * Full-buffer iSTFT (`center=True`, `length`, optional `delaySamples` offset)
 * of `[T, DPDF_BINS, 2]` -> `Float32Array(length)`.
 */
export function dpdfIstft(
  spec: Float32Array,
  T: number,
  length: number,
  delaySamples = 0,
): Float32Array {
  const total = DPDF_N_FFT + DPDF_HOP * (T - 1);
  const acc = new Float64Array(total);
  const env = new Float64Array(total);
  const re = new Float64Array(DPDF_N_FFT);
  const im = new Float64Array(DPDF_N_FFT);

  for (let t = 0; t < T; t++) {
    const base = t * DPDF_BINS * 2;
    for (let k = 0; k < DPDF_BINS; k++) {
      re[k] = spec[base + 2 * k];
      im[k] = spec[base + 2 * k + 1];
    }
    im[0] = 0;
    im[DPDF_BINS - 1] = 0;
    for (let k = DPDF_BINS; k < DPDF_N_FFT; k++) {
      re[k] = re[DPDF_N_FFT - k];
      im[k] = -im[DPDF_N_FFT - k];
    }
    fft960(re, im, 1);
    const o = t * DPDF_HOP;
    for (let n = 0; n < DPDF_N_FFT; n++) {
      acc[o + n] += (re[n] / DPDF_N_FFT) * DPDF_WINDOW[n];
      env[o + n] += DPDF_WINDOW[n] * DPDF_WINDOW[n];
    }
  }

  const startOffset = DPDF_PAD + delaySamples;
  const y = new Float32Array(length);
  for (let i = 0; i < length && startOffset + i < total; i++) {
    const e = env[startOffset + i];
    y[i] = e > 1e-11 ? acc[startOffset + i] / e : 0;
  }
  return y;
}

interface InputChunk {
  start: number;
  data: Float32Array;
}

/**
 * Constant-memory streaming STFT analyzer matching `dpdfStft` exactly.
 */
export class DpdfStreamingAnalyzer {
  readonly totalLength: number;
  readonly paddedLength: number;
  readonly totalFrames: number;
  private readonly reflect: boolean;
  private readonly chunks: InputChunk[] = [];
  private pushedSamples = 0;
  private frameIndex = 0;
  private readonly re = new Float64Array(DPDF_N_FFT);
  private readonly im = new Float64Array(DPDF_N_FFT);

  constructor(totalLength: number, padRight = DPDF_LOOKAHEAD_SAMPLES) {
    this.totalLength = Math.max(0, totalLength);
    this.paddedLength = this.totalLength + padRight;
    this.totalFrames = dpdfFrameCount(this.totalLength, padRight);
    this.reflect = this.paddedLength > DPDF_PAD;
  }

  pushChunk(chunk: Float32Array): void {
    if (chunk.length === 0) return;
    const remaining = this.totalLength - this.pushedSamples;
    if (remaining <= 0) return;
    const data = chunk.length > remaining ? chunk.subarray(0, remaining) : chunk;
    this.chunks.push({ start: this.pushedSamples, data });
    this.pushedSamples += data.length;
  }

  private sampleAtPadded(j: number): number {
    if (j >= this.totalLength) return 0;
    for (let i = 0; i < this.chunks.length; i++) {
      const c = this.chunks[i];
      const local = j - c.start;
      if (local >= 0 && local < c.data.length) {
        return clampSample(c.data[local]);
      }
    }
    return 0;
  }

  private sampleAtCenter(i: number): number {
    const j = i - DPDF_PAD;
    if (j >= 0 && j < this.paddedLength) return this.sampleAtPadded(j);
    if (!this.reflect) return 0;
    return j < 0
      ? this.sampleAtPadded(-j)
      : this.sampleAtPadded(2 * this.paddedLength - 2 - j);
  }

  private canEmitFrame(t: number): boolean {
    if (t >= this.totalFrames) return false;
    const o = t * DPDF_HOP;
    const maxDirect = o + DPDF_N_FFT - 1 - DPDF_PAD;
    const maxNeededPadded =
      o < DPDF_PAD && this.reflect ? Math.max(maxDirect, DPDF_PAD) : maxDirect;
    const neededInput = Math.min(this.totalLength, maxNeededPadded + 1);
    return this.pushedSamples >= neededInput;
  }

  private pruneChunks(): void {
    if (this.chunks.length === 0) return;
    const nextT = this.frameIndex;
    if (nextT < 2 && this.reflect) return;

    const minDirect = Math.max(0, nextT * DPDF_HOP - DPDF_PAD);
    const minEndReflect = this.reflect
      ? Math.max(0, this.paddedLength - DPDF_PAD - 1)
      : minDirect;
    const keepFrom = Math.min(minDirect, minEndReflect);

    while (this.chunks.length > 0) {
      const first = this.chunks[0];
      if (first.start + first.data.length <= keepFrom) {
        this.chunks.shift();
      } else {
        break;
      }
    }
  }

  nextFrame(outSpec481x2: Float32Array): boolean {
    const t = this.frameIndex;
    if (!this.canEmitFrame(t)) return false;

    const o = t * DPDF_HOP;
    for (let n = 0; n < DPDF_N_FFT; n++) {
      this.re[n] = this.sampleAtCenter(o + n) * DPDF_WINDOW[n];
      this.im[n] = 0;
    }
    fft960(this.re, this.im, -1);

    for (let k = 0; k < DPDF_BINS; k++) {
      outSpec481x2[2 * k] = this.re[k];
      outSpec481x2[2 * k + 1] = this.im[k];
    }

    this.frameIndex = t + 1;
    this.pruneChunks();
    return true;
  }
}

/**
 * Constant-memory streaming iSTFT overlap-add synthesizer matching `dpdfIstft`
 * using fixed 960-sample `acc` and `env` buffers.
 */
export class DpdfStreamingSynthesizer {
  readonly totalLength: number;
  readonly delaySamples: number;
  private readonly acc = new Float64Array(DPDF_N_FFT);
  private readonly env = new Float64Array(DPDF_N_FFT);
  private readonly re = new Float64Array(DPDF_N_FFT);
  private readonly im = new Float64Array(DPDF_N_FFT);
  private readonly scratch = new Float32Array(DPDF_HOP);
  private frameIndex = 0;
  private bufStart = 0;
  private written = 0;

  constructor(totalLength: number, delaySamples = DPDF_LOOKAHEAD_SAMPLES) {
    this.totalLength = Math.max(0, totalLength);
    this.delaySamples = Math.max(0, delaySamples);
  }

  pushFrameInto(spec481x2: Float32Array, outScratch: Float32Array): number {
    for (let k = 0; k < DPDF_BINS; k++) {
      this.re[k] = spec481x2[2 * k];
      this.im[k] = spec481x2[2 * k + 1];
    }
    this.im[0] = 0;
    this.im[DPDF_BINS - 1] = 0;
    for (let k = DPDF_BINS; k < DPDF_N_FFT; k++) {
      this.re[k] = this.re[DPDF_N_FFT - k];
      this.im[k] = -this.im[DPDF_N_FFT - k];
    }
    fft960(this.re, this.im, 1);

    const o = this.frameIndex * DPDF_HOP;
    const localOffset = o - this.bufStart;
    for (let n = 0; n < DPDF_N_FFT; n++) {
      const idx = localOffset + n;
      this.acc[idx] += (this.re[n] / DPDF_N_FFT) * DPDF_WINDOW[n];
      this.env[idx] += DPDF_WINDOW[n] * DPDF_WINDOW[n];
    }
    this.frameIndex++;

    const startOffset = DPDF_PAD + this.delaySamples;
    const finalizedEnd = this.bufStart + DPDF_HOP;
    const outStartGlobal = startOffset + this.written;
    const outEndGlobal = Math.min(finalizedEnd, startOffset + this.totalLength);

    let count = 0;
    if (outEndGlobal > outStartGlobal) {
      count = outEndGlobal - outStartGlobal;
      const localStart = outStartGlobal - this.bufStart;
      for (let i = 0; i < count; i++) {
        const e = this.env[localStart + i];
        outScratch[i] = e > 1e-11 ? this.acc[localStart + i] / e : 0;
      }
      this.written += count;
    }

    this.acc.copyWithin(0, DPDF_HOP);
    this.acc.fill(0, DPDF_N_FFT - DPDF_HOP);
    this.env.copyWithin(0, DPDF_HOP);
    this.env.fill(0, DPDF_N_FFT - DPDF_HOP);
    this.bufStart += DPDF_HOP;

    return count;
  }

  pushFrame(spec481x2: Float32Array): Float32Array | null {
    const count = this.pushFrameInto(spec481x2, this.scratch);
    return count > 0 ? this.scratch.slice(0, count) : null;
  }

  flush(): Float32Array {
    const remaining = this.totalLength - this.written;
    if (remaining <= 0) return new Float32Array(0);

    const outStartGlobal = DPDF_PAD + this.delaySamples + this.written;
    const localStart = outStartGlobal - this.bufStart;
    const available = Math.max(0, Math.min(remaining, DPDF_N_FFT - localStart));
    const out = new Float32Array(remaining);

    for (let i = 0; i < available; i++) {
      const e = this.env[localStart + i];
      out[i] = e > 1e-11 ? this.acc[localStart + i] / e : 0;
    }
    this.written += remaining;
    return out;
  }
}

function readVarint(buf: Uint8Array, offset: number): [number, number] {
  let value = 0;
  let shift = 0;
  let off = offset;
  while (off < buf.length) {
    const byte = buf[off++];
    value += (byte & 0x7f) * 2 ** shift;
    if ((byte & 0x80) === 0) {
      return [value, off];
    }
    shift += 7;
  }
  throw new Error('Unexpected EOF while reading ONNX protobuf varint.');
}

function skipProtobufField(buf: Uint8Array, offset: number, wireType: number): number {
  switch (wireType) {
    case 0:
      return readVarint(buf, offset)[1];
    case 1:
      return offset + 8;
    case 2: {
      const [len, next] = readVarint(buf, offset);
      return next + len;
    }
    case 5:
      return offset + 4;
    default:
      throw new Error(`Unsupported ONNX protobuf wire type: ${wireType}`);
  }
}

function parseMetadataEntry(
  buf: Uint8Array,
  start: number,
  end: number,
  decoder: TextDecoder,
): [string, string] {
  let off = start;
  let key = '';
  let value = '';
  while (off < end) {
    const [tag, next] = readVarint(buf, off);
    off = next;
    const field = tag >>> 3;
    const wire = tag & 7;
    if (wire === 2) {
      const [len, dataStart] = readVarint(buf, off);
      const slice = buf.subarray(dataStart, dataStart + len);
      if (field === 1) key = decoder.decode(slice);
      else if (field === 2) value = decoder.decode(slice);
      off = dataStart + len;
    } else {
      off = skipProtobufField(buf, off, wire);
    }
  }
  return [key, value];
}

/**
 * Extracts `metadata_props` (ModelProto field 14) from `dpdfnet8_48khz_hr.onnx`
 * and builds the initial `state_in` Float32Array.
 */
export function parseDpdfInitStateFromOnnx(modelBytes: Uint8Array): Float32Array {
  const decoder = new TextDecoder();
  const meta: Record<string, string> = {};
  let off = 0;

  while (off < modelBytes.length) {
    const [tag, next] = readVarint(modelBytes, off);
    off = next;
    const field = tag >>> 3;
    const wire = tag & 7;
    if (field === 14 && wire === 2) {
      const [len, start] = readVarint(modelBytes, off);
      const [k, v] = parseMetadataEntry(modelBytes, start, start + len, decoder);
      if (k) meta[k] = v;
      off = start + len;
    } else {
      off = skipProtobufField(modelBytes, off, wire);
    }
  }

  const stateSize = Number(meta['state_size']);
  const erbSize = Number(meta['erb_norm_state_size']);
  const specSize = Number(meta['spec_norm_state_size']);
  const erbInitStr = meta['erb_norm_init'];
  const specInitStr = meta['spec_norm_init'];

  if (
    !Number.isFinite(stateSize) ||
    stateSize <= 0 ||
    !Number.isFinite(erbSize) ||
    erbSize < 0 ||
    !Number.isFinite(specSize) ||
    specSize < 0 ||
    !erbInitStr ||
    !specInitStr
  ) {
    throw new Error('DPDFNet ONNX model is missing required state initialization metadata.');
  }

  const erbVals = erbInitStr.split(',').map((s) => Number(s));
  const specVals = specInitStr.split(',').map((s) => Number(s));
  if (erbVals.length !== erbSize || specVals.length !== specSize) {
    throw new Error(
      `DPDFNet metadata size mismatch (erb: ${erbVals.length}/${erbSize}, spec: ${specVals.length}/${specSize}).`,
    );
  }
  if (erbSize + specSize > stateSize) {
    throw new Error('DPDFNet metadata norm state exceeds state_size.');
  }

  const initState = new Float32Array(stateSize);
  for (let i = 0; i < erbSize; i++) {
    initState[i] = erbVals[i];
  }
  for (let i = 0; i < specSize; i++) {
    initState[erbSize + i] = specVals[i];
  }
  return initState;
}

export interface ParallelSegmentSpec {
  partIndex: number;
  segStart: number;
  segEnd: number;
  readStart: number;
  readEnd: number;
  discardPrefix: number;
  xfadeOutSamples: number;
}

/**
 * Splits `[0, totalSamples)` into `W` parallel segments with warmup context
 * (`warmupSamples`) and overlap crossfade (`xfadeSamples`) for seamless stitching.
 */
export function computeParallelSegments(
  totalSamples: number,
  workerCount: number,
  warmupSamples = 72000,
  xfadeSamples = 2400,
): ParallelSegmentSpec[] {
  const safeTotal = Math.max(0, Math.floor(totalSamples));
  if (workerCount <= 1 || safeTotal < 48000 * 24) {
    return [
      {
        partIndex: 0,
        segStart: 0,
        segEnd: safeTotal,
        readStart: 0,
        readEnd: safeTotal,
        discardPrefix: 0,
        xfadeOutSamples: 0,
      },
    ];
  }

  const W = Math.min(workerCount, Math.max(1, Math.floor(safeTotal / (48000 * 12))));
  const segments: ParallelSegmentSpec[] = [];

  for (let k = 0; k < W; k++) {
    const segStart = k === 0 ? 0 : Math.floor((k * safeTotal) / W);
    const segEnd = k === W - 1 ? safeTotal : Math.floor(((k + 1) * safeTotal) / W);
    const readStart = k === 0 ? 0 : Math.max(0, segStart - warmupSamples);
    const discardPrefix = segStart - readStart;
    const xfadeOutSamples = k === W - 1 ? 0 : Math.min(xfadeSamples, safeTotal - segEnd);
    const readEnd = segEnd + xfadeOutSamples;

    segments.push({
      partIndex: k,
      segStart,
      segEnd,
      readStart,
      readEnd,
      discardPrefix,
      xfadeOutSamples,
    });
  }

  return segments;
}

/**
 * Stitches parallel segment outputs into a single `Float32Array(totalSamples)`,
 * linearly crossfading each `xfadeOutSamples` seam.
 */
export function stitchParallelSegments(
  parts: { samples: Float32Array; segStart: number; segEnd: number; xfadeOutSamples: number }[],
  totalSamples: number,
): Float32Array {
  const out = new Float32Array(totalSamples);
  let prevXfade = 0;

  for (let k = 0; k < parts.length; k++) {
    const part = parts[k];
    const segLen = part.segEnd - part.segStart;
    const copyLimit = Math.min(segLen, part.samples.length);

    for (let i = prevXfade; i < copyLimit; i++) {
      out[part.segStart + i] = part.samples[i];
    }

    if (part.xfadeOutSamples > 0 && k + 1 < parts.length) {
      const next = parts[k + 1];
      const xfade = Math.min(
        part.xfadeOutSamples,
        totalSamples - part.segEnd,
        part.samples.length - segLen,
        next.samples.length,
      );
      for (let i = 0; i < xfade; i++) {
        const t = xfade > 1 ? i / (xfade - 1) : 1;
        out[part.segEnd + i] = part.samples[segLen + i] * (1 - t) + next.samples[i] * t;
      }
      prevXfade = xfade;
    } else {
      prevXfade = 0;
    }
  }

  return out;
}
