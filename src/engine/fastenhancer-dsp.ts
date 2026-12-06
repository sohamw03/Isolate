export const FE_SR = 48000;
export const FE_N_FFT = 1024;
export const FE_HOP = 320;
export const FE_BINS = FE_N_FFT / 2 + 1; // 513
const FE_PAD = FE_N_FFT / 2; // 512

const WINDOW = new Float64Array(FE_N_FFT);
for (let n = 0; n < FE_N_FFT; n++) {
  WINDOW[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / FE_N_FFT); // periodic Hann
}

const LOG2 = 10; // Math.log2(1024)
const REV = new Uint32Array(FE_N_FFT);
for (let i = 0; i < FE_N_FFT; i++) {
  let r = 0;
  for (let b = 0; b < LOG2; b++) {
    r |= ((i >> b) & 1) << (LOG2 - 1 - b);
  }
  REV[i] = r;
}

const COS = new Float64Array(FE_N_FFT / 2);
const SIN = new Float64Array(FE_N_FFT / 2);
for (let i = 0; i < FE_N_FFT / 2; i++) {
  COS[i] = Math.cos((2 * Math.PI * i) / FE_N_FFT);
  SIN[i] = Math.sin((2 * Math.PI * i) / FE_N_FFT);
}

function clampSample(v: number): number {
  if (v > 1) return 1;
  if (v < -1) return -1;
  return Number.isFinite(v) ? v : 0;
}

/**
 * In-place radix-2 complex FFT; sign -1 for forward, +1 for inverse (unscaled).
 */
function fft(re: Float64Array, im: Float64Array, sign: -1 | 1): void {
  for (let i = 0; i < FE_N_FFT; i++) {
    const j = REV[i];
    if (j > i) {
      let t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }
  for (let size = 2; size <= FE_N_FFT; size <<= 1) {
    const half = size >> 1;
    const step = FE_N_FFT / size;
    for (let start = 0; start < FE_N_FFT; start += size) {
      for (let k = 0; k < half; k++) {
        const wr = COS[k * step];
        const wi = sign * SIN[k * step];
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
 * Returns the number of STFT frames for an input of `length` samples
 * after right-padding by `FE_HOP` (320) zeros.
 */
export function feFrameCount(length: number): number {
  return 1 + Math.floor((length + FE_HOP) / FE_HOP);
}

/**
 * Full-buffer STFT matching `test_onnx_spec.py`:
 * clamps to [-1, 1], right-pads by `FE_HOP` zeros, then applies `center=True`
 * reflect padding of `FE_N_FFT / 2` (or zero-padding when `paddedLength <= 512`).
 * Output layout: `[T, FE_BINS, 2]`.
 */
export function feStft(x: Float32Array): Float32Array {
  const L = x.length;
  const paddedLength = L + FE_HOP;
  const reflect = paddedLength > FE_PAD;

  const paddedAt = (j: number): number => {
    if (j >= L) return 0;
    return clampSample(x[j]);
  };

  const at = (i: number): number => {
    const j = i - FE_PAD;
    if (j >= 0 && j < paddedLength) return paddedAt(j);
    if (!reflect) return 0;
    return j < 0 ? paddedAt(-j) : paddedAt(2 * paddedLength - 2 - j);
  };

  const T = feFrameCount(L);
  const out = new Float32Array(T * FE_BINS * 2);
  const re = new Float64Array(FE_N_FFT);
  const im = new Float64Array(FE_N_FFT);

  for (let t = 0; t < T; t++) {
    const o = t * FE_HOP;
    for (let n = 0; n < FE_N_FFT; n++) {
      re[n] = at(o + n) * WINDOW[n];
      im[n] = 0;
    }
    fft(re, im, -1);
    const base = t * FE_BINS * 2;
    for (let k = 0; k < FE_BINS; k++) {
      out[base + 2 * k] = re[k];
      out[base + 2 * k + 1] = im[k];
    }
  }
  return out;
}

/**
 * Full-buffer iSTFT (`center=True`, `length`) of `[T, FE_BINS, 2]` -> `Float32Array(length)`.
 */
export function feIstft(spec: Float32Array, T: number, length: number): Float32Array {
  const total = FE_N_FFT + FE_HOP * (T - 1);
  const acc = new Float64Array(total);
  const env = new Float64Array(total);
  const re = new Float64Array(FE_N_FFT);
  const im = new Float64Array(FE_N_FFT);

  for (let t = 0; t < T; t++) {
    const base = t * FE_BINS * 2;
    for (let k = 0; k < FE_BINS; k++) {
      re[k] = spec[base + 2 * k];
      im[k] = spec[base + 2 * k + 1];
    }
    im[0] = 0;
    im[FE_BINS - 1] = 0;
    for (let k = FE_BINS; k < FE_N_FFT; k++) {
      re[k] = re[FE_N_FFT - k];
      im[k] = -im[FE_N_FFT - k];
    }
    fft(re, im, 1);
    const o = t * FE_HOP;
    for (let n = 0; n < FE_N_FFT; n++) {
      acc[o + n] += (re[n] / FE_N_FFT) * WINDOW[n];
      env[o + n] += WINDOW[n] * WINDOW[n];
    }
  }

  const y = new Float32Array(length);
  for (let i = 0; i < length && FE_PAD + i < total; i++) {
    const e = env[FE_PAD + i];
    y[i] = e > 1e-11 ? acc[FE_PAD + i] / e : 0;
  }
  return y;
}

interface InputChunk {
  start: number;
  data: Float32Array;
}

/**
 * Constant-memory streaming STFT analyzer matching `feStft` exactly.
 * Accepts arbitrary input chunks via `pushChunk` and emits one `[FE_BINS, 2]`
 * frame at a time via `nextFrame`.
 */
export class FeStreamingAnalyzer {
  readonly totalLength: number;
  readonly paddedLength: number;
  readonly totalFrames: number;
  private readonly reflect: boolean;
  private readonly chunks: InputChunk[] = [];
  private pushedSamples = 0;
  private frameIndex = 0;
  private readonly re = new Float64Array(FE_N_FFT);
  private readonly im = new Float64Array(FE_N_FFT);

  constructor(totalLength: number) {
    this.totalLength = Math.max(0, totalLength);
    this.paddedLength = this.totalLength + FE_HOP;
    this.totalFrames = feFrameCount(this.totalLength);
    this.reflect = this.paddedLength > FE_PAD;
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
    const j = i - FE_PAD;
    if (j >= 0 && j < this.paddedLength) return this.sampleAtPadded(j);
    if (!this.reflect) return 0;
    return j < 0
      ? this.sampleAtPadded(-j)
      : this.sampleAtPadded(2 * this.paddedLength - 2 - j);
  }

  private canEmitFrame(t: number): boolean {
    if (t >= this.totalFrames) return false;
    const o = t * FE_HOP;
    const maxDirect = o + FE_N_FFT - 1 - FE_PAD; // o + 511
    const maxNeededPadded =
      o < FE_PAD && this.reflect ? Math.max(maxDirect, FE_PAD) : maxDirect;
    const neededInput = Math.min(this.totalLength, maxNeededPadded + 1);
    return this.pushedSamples >= neededInput;
  }

  private pruneChunks(): void {
    if (this.chunks.length === 0) return;
    const nextT = this.frameIndex;
    if (nextT < 2 && this.reflect) return;

    const minDirect = Math.max(0, nextT * FE_HOP - FE_PAD);
    const minEndReflect = this.reflect
      ? Math.max(0, this.paddedLength - FE_PAD - 1)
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

  /**
   * Writes the next `[FE_BINS, 2]` complex spectrum into `outSpec513x2`
   * if enough input samples have been pushed. Returns `false` if more
   * samples are needed or all frames have been emitted.
   */
  nextFrame(outSpec513x2: Float32Array): boolean {
    const t = this.frameIndex;
    if (!this.canEmitFrame(t)) return false;

    const o = t * FE_HOP;
    for (let n = 0; n < FE_N_FFT; n++) {
      this.re[n] = this.sampleAtCenter(o + n) * WINDOW[n];
      this.im[n] = 0;
    }
    fft(this.re, this.im, -1);

    for (let k = 0; k < FE_BINS; k++) {
      outSpec513x2[2 * k] = this.re[k];
      outSpec513x2[2 * k + 1] = this.im[k];
    }

    this.frameIndex = t + 1;
    this.pruneChunks();
    return true;
  }
}

/**
 * Constant-memory streaming iSTFT overlap-add synthesizer matching `feIstft`
 * exactly using fixed 1024-sample `acc` and `env` buffers (~16 KB).
 */
export class FeStreamingSynthesizer {
  readonly totalLength: number;
  private readonly acc = new Float64Array(FE_N_FFT);
  private readonly env = new Float64Array(FE_N_FFT);
  private readonly re = new Float64Array(FE_N_FFT);
  private readonly im = new Float64Array(FE_N_FFT);
  private readonly scratch = new Float32Array(FE_HOP);
  private frameIndex = 0;
  private bufStart = 0;
  private written = 0;

  constructor(totalLength: number) {
    this.totalLength = Math.max(0, totalLength);
  }

  /**
   * Overlap-adds one `[FE_BINS, 2]` frame and writes newly finalized output samples
   * into caller-provided `outScratch` (`length >= FE_HOP`), returning `count` (`0..FE_HOP`)
   * with zero heap allocations.
   */
  pushFrameInto(spec513x2: Float32Array, outScratch: Float32Array): number {
    for (let k = 0; k < FE_BINS; k++) {
      this.re[k] = spec513x2[2 * k];
      this.im[k] = spec513x2[2 * k + 1];
    }
    this.im[0] = 0;
    this.im[FE_BINS - 1] = 0;
    for (let k = FE_BINS; k < FE_N_FFT; k++) {
      this.re[k] = this.re[FE_N_FFT - k];
      this.im[k] = -this.im[FE_N_FFT - k];
    }
    fft(this.re, this.im, 1);

    const o = this.frameIndex * FE_HOP;
    const localOffset = o - this.bufStart;
    for (let n = 0; n < FE_N_FFT; n++) {
      const idx = localOffset + n;
      this.acc[idx] += (this.re[n] / FE_N_FFT) * WINDOW[n];
      this.env[idx] += WINDOW[n] * WINDOW[n];
    }
    this.frameIndex++;

    // Samples in [bufStart, bufStart + FE_HOP - 1] will not be touched by any future frame.
    const finalizedEnd = this.bufStart + FE_HOP;
    const outStartGlobal = FE_PAD + this.written;
    const outEndGlobal = Math.min(finalizedEnd, FE_PAD + this.totalLength);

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

    this.acc.copyWithin(0, FE_HOP);
    this.acc.fill(0, FE_N_FFT - FE_HOP);
    this.env.copyWithin(0, FE_HOP);
    this.env.fill(0, FE_N_FFT - FE_HOP);
    this.bufStart += FE_HOP;

    return count;
  }

  /**
   * Overlap-adds one `[FE_BINS, 2]` frame and returns any newly finalized
   * output samples (up to `FE_HOP` per frame after the initial `FE_PAD` offset),
   * or `null` if no output samples are finalized yet.
   */
  pushFrame(spec513x2: Float32Array): Float32Array | null {
    const count = this.pushFrameInto(spec513x2, this.scratch);
    return count > 0 ? this.scratch.slice(0, count) : null;
  }

  /**
   * Flushes any remaining un-emitted samples up to `totalLength`.
   */
  flush(): Float32Array {
    const remaining = this.totalLength - this.written;
    if (remaining <= 0) return new Float32Array(0);

    const outStartGlobal = FE_PAD + this.written;
    const localStart = outStartGlobal - this.bufStart;
    const available = Math.max(0, Math.min(remaining, FE_N_FFT - localStart));
    const out = new Float32Array(remaining);

    for (let i = 0; i < available; i++) {
      const e = this.env[localStart + i];
      out[i] = e > 1e-11 ? this.acc[localStart + i] / e : 0;
    }
    this.written += remaining;
    return out;
  }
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
