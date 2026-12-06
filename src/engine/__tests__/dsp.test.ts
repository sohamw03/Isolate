import { describe, expect, it } from 'vitest';
import {
  BINS,
  CHUNK,
  OVERLAP,
  SR,
  StreamingPeaksAccumulator,
  computePeaks,
  computeResidualPeaks,
  frameCount,
  isolate,
  isolateCompact,
  isolateStreaming,
  istft,
  stft,
  windowStarts,
} from '../dsp';

function rmsError(a: Float32Array | Float64Array, b: Float32Array | Float64Array): number {
  expect(a.length).toBe(b.length);
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum / a.length);
}

function makeSignal(length: number): Float32Array {
  const x = new Float32Array(length);
  // Deterministic PRNG for reproducible noise
  let seed = 1337;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };
  for (let i = 0; i < length; i++) {
    const t = i / SR;
    x[i] =
      0.4 * Math.sin(2 * Math.PI * 220 * t) +
      0.25 * Math.sin(2 * Math.PI * 1320 * t + 0.7) +
      0.15 * Math.cos(2 * Math.PI * 4400 * t) +
      0.1 * nextRand();
  }
  return x;
}

describe('dsp', () => {
  it('roundtrips stft and istft on a 9600-sample multi-tone + noise signal', () => {
    const x = makeSignal(9600);
    const T = frameCount(x.length);
    const spec = stft(x);
    expect(spec.length).toBe(T * BINS * 2);
    const y = istft(spec, T, x.length);
    expect(rmsError(x, y)).toBeLessThan(1e-5);
  });

  it('roundtrips stft and istft on a short 500-sample signal (< N_FFT/2)', () => {
    const x = makeSignal(500);
    const T = frameCount(x.length);
    const spec = stft(x);
    const y = istft(spec, T, x.length);
    expect(rmsError(x, y)).toBeLessThan(1e-5);
  });

  it('computes windowStarts for 3s, 8s, 10s, and 20s lengths', () => {
    expect(windowStarts(3 * SR)).toEqual([0]);
    expect(windowStarts(8 * SR)).toEqual([0]);
    expect(windowStarts(10 * SR)).toEqual([0, 10 * SR - CHUNK]);

    const step = CHUNK - OVERLAP;
    expect(windowStarts(20 * SR)).toEqual([0, step, 2 * step]);
  });

  it('roundtrips isolate with zero-correction mock on 10s (480000 samples)', async () => {
    const x = makeSignal(10 * SR);
    const progressCalls: Array<[number, number]> = [];
    const y = await isolate(
      x,
      async (_spec, frames) => new Float32Array(frames * BINS * 2),
      (completed, total) => progressCalls.push([completed, total]),
    );
    expect(y.length).toBe(x.length);
    expect(rmsError(x, y)).toBeLessThan(1e-5);
    expect(progressCalls).toEqual([
      [0, 2],
      [1, 2],
      [2, 2],
    ]);
  });

  it('aborts isolate when AbortSignal is triggered', async () => {
    const x = makeSignal(10 * SR);
    const controller = new AbortController();
    controller.abort();
    await expect(
      isolate(
        x,
        async (_spec, frames) => new Float32Array(frames * BINS * 2),
        undefined,
        controller.signal,
      ),
    ).rejects.toMatchObject({ name: 'AbortError' });
  });

  it('computes normalized [0, 1] peak envelopes and returns zeros for silent input', () => {
    const sig = makeSignal(4800);
    const peaks = computePeaks(sig, 240);
    expect(peaks.length).toBe(240);
    let maxVal = 0;
    for (let i = 0; i < peaks.length; i++) {
      expect(peaks[i]).toBeGreaterThanOrEqual(0);
      expect(peaks[i]).toBeLessThanOrEqual(1);
      if (peaks[i] > maxVal) maxVal = peaks[i];
    }
    expect(maxVal).toBeCloseTo(1, 5);

    const silent = new Float32Array(4800);
    const silentPeaks = computePeaks(silent, 240);
    expect(silentPeaks.length).toBe(240);
    for (let i = 0; i < silentPeaks.length; i++) {
      expect(silentPeaks[i]).toBe(0);
    }
  });

  it('isolateCompact matches isolate on a 10s (480000-sample) non-trivial signal', async () => {
    const x = makeSignal(10 * SR);
    const mockRun = async (spec: Float32Array) => {
      const out = new Float32Array(spec.length);
      for (let i = 0; i < spec.length; i++) {
        out[i] = -0.35 * spec[i];
      }
      return out;
    };

    const ref = await isolate(x, mockRun);
    const compact = await isolateCompact(x, mockRun);

    expect(compact.length).toBe(ref.length);
    expect(rmsError(ref, compact)).toBeLessThan(1e-5);
  });

  it('isolateStreaming matches isolate on 10s (480000) and 15.3s (734400) signals and reconstructs input', async () => {
    const mockRun = async (spec: Float32Array) => {
      const out = new Float32Array(spec.length);
      for (let i = 0; i < spec.length; i++) {
        out[i] = -0.35 * spec[i];
      }
      return out;
    };

    for (const length of [10 * SR, 734400]) {
      const x = makeSignal(length);
      const ref = await isolate(x, mockRun);

      const streamedVoice = new Float32Array(length);
      const streamedBg = new Float32Array(length);
      const writtenMask = new Uint8Array(length);
      let nextExpectedOffset = 0;
      let overlapCount = 0;

      await isolateStreaming(
        length,
        (start, len) => x.subarray(start, start + len),
        (offset, voiceSlice, inputSlice) => {
          expect(offset).toBe(nextExpectedOffset);
          expect(voiceSlice.length).toBe(inputSlice.length);
          nextExpectedOffset += voiceSlice.length;

          for (let i = 0; i < voiceSlice.length; i++) {
            if (writtenMask[offset + i] !== 0) overlapCount++;
            writtenMask[offset + i] = 1;
            streamedVoice[offset + i] = voiceSlice[i];
            streamedBg[offset + i] = inputSlice[i] - voiceSlice[i];
          }
        },
        mockRun,
      );

      expect(overlapCount).toBe(0);
      expect(nextExpectedOffset).toBe(length);
      let missingCount = 0;
      for (let i = 0; i < length; i++) {
        if (writtenMask[i] !== 1) missingCount++;
      }
      expect(missingCount).toBe(0);

      expect(rmsError(ref, streamedVoice)).toBeLessThan(1e-6);

      const reconstructed = new Float32Array(length);
      for (let i = 0; i < length; i++) {
        reconstructed[i] = streamedVoice[i] + streamedBg[i];
      }
      expect(rmsError(x, reconstructed)).toBeLessThan(1e-6);
    }
  });

  it('computeResidualPeaks and StreamingPeaksAccumulator match computePeaks', () => {
    const input = makeSignal(73440);
    const voice = new Float32Array(input.length);
    const background = new Float32Array(input.length);
    for (let i = 0; i < input.length; i++) {
      voice[i] = 0.65 * input[i];
      background[i] = input[i] - voice[i];
    }

    const expectedBgPeaks = computePeaks(background, 240);
    const residualPeaks = computeResidualPeaks(input, voice, 240);
    expect(rmsError(expectedBgPeaks, residualPeaks)).toBeLessThan(1e-6);

    const acc = new StreamingPeaksAccumulator(input.length, 240);
    const sliceSizes = [10000, 23456, 17777, 22207];
    let offset = 0;
    for (const size of sliceSizes) {
      acc.push(offset, background.subarray(offset, offset + size));
      offset += size;
    }
    expect(offset).toBe(input.length);
    const streamedPeaks = acc.finalize();
    expect(rmsError(expectedBgPeaks, streamedPeaks)).toBeLessThan(1e-6);
  });
});
