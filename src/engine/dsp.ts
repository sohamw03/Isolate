// Apache-2.0 License
// Ported from voice-isolator-webgpu (vi.js) by Inworld AI / mrfakename.
// Voice isolation pipeline around the neural network: STFT, overlapping 8s windows, iSTFT.

export const SR = 48000;
export const N_FFT = 2048;
export const HOP = 480;
export const BINS = N_FFT / 2 + 1;
export const CHUNK = 8 * SR; // checkpoint window
export const OVERLAP = 2 * SR; // and crossfade

const WINDOW = new Float64Array(N_FFT);
for (let n = 0; n < N_FFT; n++) {
  WINDOW[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT); // periodic Hann
}

// radix-2 FFT tables
const LOG2 = Math.log2(N_FFT);
const REV = new Uint32Array(N_FFT);
for (let i = 0; i < N_FFT; i++) {
  let r = 0;
  for (let b = 0; b < LOG2; b++) r |= ((i >> b) & 1) << (LOG2 - 1 - b);
  REV[i] = r;
}
const COS = new Float64Array(N_FFT / 2);
const SIN = new Float64Array(N_FFT / 2);
for (let i = 0; i < N_FFT / 2; i++) {
  COS[i] = Math.cos((2 * Math.PI * i) / N_FFT);
  SIN[i] = Math.sin((2 * Math.PI * i) / N_FFT);
}

// In-place complex FFT; sign -1 forward, +1 inverse (unscaled).
function fft(re: Float64Array, im: Float64Array, sign: -1 | 1): void {
  for (let i = 0; i < N_FFT; i++) {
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
  for (let size = 2; size <= N_FFT; size <<= 1) {
    const half = size >> 1;
    const step = N_FFT / size;
    for (let start = 0; start < N_FFT; start += size) {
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

export function frameCount(length: number): number {
  return 1 + Math.floor(length / HOP);
}

// torch.stft(center=True, reflect padding when longer than n_fft/2, else zeros) -> Float32Array [T, BINS, 2]
export function stft(x: Float32Array): Float32Array {
  const L = x.length;
  const pad = N_FFT / 2;
  const reflect = L > pad;
  const at = (i: number): number => {
    const j = i - pad;
    if (j >= 0 && j < L) return x[j];
    if (!reflect) return 0;
    return j < 0 ? x[-j] : x[2 * L - 2 - j];
  };
  const T = frameCount(L);
  const out = new Float32Array(T * BINS * 2);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  for (let t = 0; t < T; t++) {
    const o = t * HOP;
    for (let n = 0; n < N_FFT; n++) {
      re[n] = at(o + n) * WINDOW[n];
      im[n] = 0;
    }
    fft(re, im, -1);
    const base = t * BINS * 2;
    for (let k = 0; k < BINS; k++) {
      out[base + 2 * k] = re[k];
      out[base + 2 * k + 1] = im[k];
    }
  }
  return out;
}

// torch.istft(center=True, length) of [T, BINS, 2] -> Float64Array(length)
export function istft(spec: Float32Array, T: number, length: number): Float64Array {
  const total = N_FFT + HOP * (T - 1);
  const acc = new Float64Array(total);
  const env = new Float64Array(total);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  for (let t = 0; t < T; t++) {
    const base = t * BINS * 2;
    for (let k = 0; k < BINS; k++) {
      re[k] = spec[base + 2 * k];
      im[k] = spec[base + 2 * k + 1];
    }
    im[0] = 0;
    im[BINS - 1] = 0; // a real signal's DC and Nyquist bins
    for (let k = BINS; k < N_FFT; k++) {
      re[k] = re[N_FFT - k];
      im[k] = -im[N_FFT - k];
    }
    fft(re, im, 1);
    const o = t * HOP;
    for (let n = 0; n < N_FFT; n++) {
      acc[o + n] += (re[n] / N_FFT) * WINDOW[n];
      env[o + n] += WINDOW[n] * WINDOW[n];
    }
  }
  const y = new Float64Array(length);
  const start = N_FFT / 2;
  for (let i = 0; i < length && start + i < total; i++) {
    const e = env[start + i];
    y[i] = e > 1e-11 ? acc[start + i] / e : 0;
  }
  return y;
}

export type WindowRunner = (spec: Float32Array, frames: number) => Promise<Float32Array>;

// One window: voice = audio + istft(network(stft(audio))).
async function isolateWindow(x: Float32Array, run: WindowRunner): Promise<Float64Array> {
  const T = frameCount(x.length);
  const correction = await run(stft(x), T);
  const delta = istft(correction, T, x.length);
  const y = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = x[i] + delta[i];
  return y;
}

export function windowStarts(n: number): number[] {
  if (n <= CHUNK) return [0];
  const starts: number[] = [];
  for (let s = 0; s < n - CHUNK; s += CHUNK - OVERLAP) starts.push(s);
  starts.push(n - CHUNK);
  return starts;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new DOMException('Cancelled', 'AbortError');
  }
}

// VoiceIsolatorNetwork.enhance: full windows, linear crossfades, the last window ending at the clip's end.
// Pipelines next-window CPU STFT while current window executes on GPU.
export async function isolate(
  x: Float32Array,
  run: WindowRunner,
  onWindow: (completed: number, total: number) => void = () => {},
  signal?: AbortSignal,
): Promise<Float32Array> {
  const n = x.length;
  const starts = windowStarts(n);
  if (starts.length === 1) {
    throwIfAborted(signal);
    onWindow(0, 1);
    const y = await isolateWindow(x, run);
    throwIfAborted(signal);
    onWindow(1, 1);
    return Float32Array.from(y);
  }
  const out = new Float64Array(n);
  const weight = new Float64Array(n);
  const ramp = (i: number): number => i / (OVERLAP - 1); // torch.linspace(0, 1, overlap)
  let nextSpec: Float32Array | null = stft(x.subarray(starts[0], starts[0] + CHUNK));
  const chunkT = frameCount(CHUNK);
  for (let index = 0; index < starts.length; index++) {
    throwIfAborted(signal);
    onWindow(index, starts.length);
    const start = starts[index];
    const end = start + CHUNK;
    const curChunk = x.subarray(start, end);
    const curSpec = nextSpec!;
    nextSpec = null;
    const gpuPromise = run(curSpec, chunkT);
    if (index + 1 < starts.length) {
      const ns = starts[index + 1];
      nextSpec = stft(x.subarray(ns, ns + CHUNK));
    }
    const correction = await gpuPromise;
    const delta = istft(correction, chunkT, CHUNK);
    const w = new Float64Array(CHUNK).fill(1);
    if (index > 0) {
      const fadeIn = starts[index - 1] + CHUNK - OVERLAP - start;
      for (let i = 0; i < fadeIn; i++) w[i] = 0;
      for (let i = 0; i < OVERLAP; i++) w[fadeIn + i] = ramp(i);
    }
    if (end < n) {
      for (let i = 0; i < OVERLAP; i++) w[CHUNK - OVERLAP + i] = 1 - ramp(i);
    }
    for (let i = 0; i < CHUNK; i++) {
      out[start + i] += (curChunk[i] + delta[i]) * w[i];
      weight[start + i] += w[i];
    }
  }
  throwIfAborted(signal);
  onWindow(starts.length, starts.length);
  const voice = new Float32Array(n);
  for (let i = 0; i < n; i++) voice[i] = out[i] / Math.max(weight[i], 1e-6);
  return voice;
}

// Memory-compact variant of isolate() using Float32Array accumulators and a single reused window weight buffer.
export async function isolateCompact(
  x: Float32Array,
  run: WindowRunner,
  onWindow: (completed: number, total: number) => void = () => {},
  signal?: AbortSignal,
): Promise<Float32Array> {
  const n = x.length;
  const starts = windowStarts(n);
  if (starts.length === 1) {
    throwIfAborted(signal);
    onWindow(0, 1);
    const y = await isolateWindow(x, run);
    throwIfAborted(signal);
    onWindow(1, 1);
    return Float32Array.from(y);
  }
  const out = new Float32Array(n);
  const weight = new Float32Array(n);
  const w = new Float32Array(CHUNK);
  const ramp = (i: number): number => i / (OVERLAP - 1);
  let nextSpec: Float32Array | null = stft(x.subarray(starts[0], starts[0] + CHUNK));
  const chunkT = frameCount(CHUNK);
  for (let index = 0; index < starts.length; index++) {
    throwIfAborted(signal);
    onWindow(index, starts.length);
    const start = starts[index];
    const end = start + CHUNK;
    const curChunk = x.subarray(start, end);
    const curSpec = nextSpec!;
    nextSpec = null;
    const gpuPromise = run(curSpec, chunkT);
    if (index + 1 < starts.length) {
      const ns = starts[index + 1];
      nextSpec = stft(x.subarray(ns, ns + CHUNK));
    }
    const correction = await gpuPromise;
    const delta = istft(correction, chunkT, CHUNK);
    w.fill(1);
    if (index > 0) {
      const fadeIn = starts[index - 1] + CHUNK - OVERLAP - start;
      for (let i = 0; i < fadeIn; i++) w[i] = 0;
      for (let i = 0; i < OVERLAP; i++) w[fadeIn + i] = ramp(i);
    }
    if (end < n) {
      for (let i = 0; i < OVERLAP; i++) w[CHUNK - OVERLAP + i] = 1 - ramp(i);
    }
    for (let i = 0; i < CHUNK; i++) {
      out[start + i] += (curChunk[i] + delta[i]) * w[i];
      weight[start + i] += w[i];
    }
  }
  throwIfAborted(signal);
  onWindow(starts.length, starts.length);
  for (let i = 0; i < n; i++) out[i] = out[i] / Math.max(weight[i], 1e-6);
  return out;
}

// Constant-memory streaming isolation over chunked I/O, finalizing each crossfade region as soon as complete.
export async function isolateStreaming(
  totalSamples: number,
  readChunk: (start: number, length: number) => Promise<Float32Array> | Float32Array,
  writeFinalized: (offset: number, voiceSlice: Float32Array, inputSlice: Float32Array) => Promise<void> | void,
  run: WindowRunner,
  onWindow: (completed: number, total: number) => void = () => {},
  signal?: AbortSignal,
): Promise<void> {
  const starts = windowStarts(totalSamples);
  if (starts.length === 1) {
    throwIfAborted(signal);
    onWindow(0, 1);
    const input = await readChunk(0, totalSamples);
    const y = await isolateWindow(input, run);
    throwIfAborted(signal);
    onWindow(1, 1);
    await writeFinalized(0, Float32Array.from(y), input);
    return;
  }

  const tailOut = new Float64Array(OVERLAP);
  const tailWeight = new Float64Array(OVERLAP);
  const tailInput = new Float32Array(OVERLAP);
  const midVoice = new Float32Array(CHUNK - OVERLAP);
  let tailOffset = 0;

  const ramp = (i: number): number => i / (OVERLAP - 1);

  for (let index = 0; index < starts.length; index++) {
    throwIfAborted(signal);
    onWindow(index, starts.length);
    const start = starts[index];
    const end = start + CHUNK;
    const input = await readChunk(start, CHUNK);
    const y = await isolateWindow(input, run);
    throwIfAborted(signal);

    if (index === 0) {
      const solidLen = CHUNK - OVERLAP;
      const firstVoice = new Float32Array(solidLen);
      for (let i = 0; i < solidLen; i++) {
        firstVoice[i] = y[i];
      }
      await writeFinalized(0, firstVoice, input.subarray(0, solidLen));

      for (let i = 0; i < OVERLAP; i++) {
        const wOut = 1 - ramp(i);
        tailOut[i] = y[solidLen + i] * wOut;
        tailWeight[i] = wOut;
        tailInput[i] = input[solidLen + i];
      }
      tailOffset = solidLen;
    } else if (end < totalSamples) {
      const solidLen = CHUNK - OVERLAP;
      for (let i = 0; i < OVERLAP; i++) {
        const wIn = ramp(i);
        midVoice[i] = (tailOut[i] + y[i] * wIn) / Math.max(tailWeight[i] + wIn, 1e-6);
      }
      for (let i = OVERLAP; i < solidLen; i++) {
        midVoice[i] = y[i];
      }
      await writeFinalized(start, midVoice, input.subarray(0, solidLen));

      for (let i = 0; i < OVERLAP; i++) {
        const wOut = 1 - ramp(i);
        tailOut[i] = y[solidLen + i] * wOut;
        tailWeight[i] = wOut;
        tailInput[i] = input[solidLen + i];
      }
      tailOffset = start + solidLen;
    } else {
      const fadeIn = tailOffset - start;
      const finalLen = CHUNK - fadeIn;
      const finalVoice = new Float32Array(finalLen);
      for (let i = 0; i < OVERLAP; i++) {
        const wIn = ramp(i);
        finalVoice[i] = (tailOut[i] + y[fadeIn + i] * wIn) / Math.max(tailWeight[i] + wIn, 1e-6);
      }
      for (let i = OVERLAP; i < finalLen; i++) {
        finalVoice[i] = y[fadeIn + i];
      }
      await writeFinalized(tailOffset, finalVoice, input.subarray(fadeIn, CHUNK));
    }
  }

  throwIfAborted(signal);
  onWindow(starts.length, starts.length);
}

// Normalized 0..1 peak envelope for waveform rendering.
export function computePeaks(samples: Float32Array, bins = 240): Float32Array {
  if (bins <= 0) return new Float32Array(0);
  const peaks = new Float32Array(bins);
  const len = samples.length;
  if (len === 0) return peaks;

  let maxPeak = 0;
  for (let b = 0; b < bins; b++) {
    const start = Math.floor((b * len) / bins);
    const end = Math.min(len, Math.max(start + 1, Math.floor(((b + 1) * len) / bins)));
    let binMax = 0;
    for (let i = start; i < end; i++) {
      const v = Math.abs(samples[i]);
      if (v > binMax) binMax = v;
    }
    peaks[b] = binMax;
    if (binMax > maxPeak) maxPeak = binMax;
  }

  if (maxPeak > 0) {
    for (let b = 0; b < bins; b++) {
      peaks[b] /= maxPeak;
    }
  }
  return peaks;
}

// Normalized 0..1 peak envelope of (input - voice) in a single pass with zero full-length background allocation.
export function computeResidualPeaks(
  input: Float32Array,
  voice: Float32Array,
  bins = 240,
): Float32Array {
  if (bins <= 0) return new Float32Array(0);
  const peaks = new Float32Array(bins);
  const len = Math.min(input.length, voice.length);
  if (len === 0) return peaks;

  let maxPeak = 0;
  for (let b = 0; b < bins; b++) {
    const start = Math.floor((b * len) / bins);
    const end = Math.min(len, Math.max(start + 1, Math.floor(((b + 1) * len) / bins)));
    let binMax = 0;
    for (let i = start; i < end; i++) {
      const v = Math.abs(input[i] - voice[i]);
      if (v > binMax) binMax = v;
    }
    peaks[b] = binMax;
    if (binMax > maxPeak) maxPeak = binMax;
  }

  if (maxPeak > 0) {
    for (let b = 0; b < bins; b++) {
      peaks[b] /= maxPeak;
    }
  }
  return peaks;
}

// Incremental peak envelope accumulator for streaming/OPFS pipelines.
export class StreamingPeaksAccumulator {
  private readonly totalSamples: number;
  private readonly bins: number;
  private readonly peaks: Float32Array;

  constructor(totalSamples: number, bins = 240) {
    this.totalSamples = Math.max(0, totalSamples);
    this.bins = Math.max(0, bins);
    this.peaks = new Float32Array(this.bins);
  }

  push(offset: number, samples: Float32Array): void {
    const len = this.totalSamples;
    const bins = this.bins;
    if (len === 0 || bins === 0 || samples.length === 0) return;

    const chunkStart = Math.max(0, offset);
    const chunkEnd = Math.min(len, offset + samples.length);
    if (chunkStart >= chunkEnd) return;

    const firstBin = Math.max(0, Math.floor((chunkStart * bins) / len) - 1);
    const lastBin = Math.min(bins - 1, Math.floor((chunkEnd * bins) / len));

    for (let b = firstBin; b <= lastBin; b++) {
      const bStart = Math.floor((b * len) / bins);
      const bEnd = Math.min(len, Math.max(bStart + 1, Math.floor(((b + 1) * len) / bins)));
      const overlapStart = Math.max(bStart, chunkStart);
      const overlapEnd = Math.min(bEnd, chunkEnd);
      if (overlapStart >= overlapEnd) continue;

      let binMax = this.peaks[b];
      for (let i = overlapStart; i < overlapEnd; i++) {
        const v = Math.abs(samples[i - offset]);
        if (v > binMax) binMax = v;
      }
      this.peaks[b] = binMax;
    }
  }

  finalize(): Float32Array {
    const out = new Float32Array(this.peaks);
    let maxPeak = 0;
    for (let b = 0; b < out.length; b++) {
      if (out[b] > maxPeak) maxPeak = out[b];
    }
    if (maxPeak > 0) {
      for (let b = 0; b < out.length; b++) {
        out[b] /= maxPeak;
      }
    }
    return out;
  }
}
