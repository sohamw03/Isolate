import { describe, expect, it } from 'vitest';
import {
  FE_BINS,
  FE_HOP,
  FE_N_FFT,
  FE_SR,
  FeStreamingAnalyzer,
  FeStreamingSynthesizer,
  computeParallelSegments,
  feFrameCount,
  feIstft,
  feStft,
  stitchParallelSegments,
} from '../fastenhancer-dsp';

function computeRmsDiff(a: Float32Array, b: Float32Array): number {
  expect(a.length).toBe(b.length);
  let sumSq = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sumSq += d * d;
  }
  return Math.sqrt(sumSq / Math.max(1, a.length));
}

function makeTestSignal(length: number): Float32Array {
  const x = new Float32Array(length);
  // Deterministic LCG pseudo-random noise + multi-tone signal
  let state = 123456789;
  for (let i = 0; i < length; i++) {
    state = (1664525 * state + 1013904223) >>> 0;
    const noise = (state / 0xffffffff) * 2 - 1;
    const t = i / FE_SR;
    const tone =
      0.35 * Math.sin(2 * Math.PI * 220 * t) +
      0.25 * Math.sin(2 * Math.PI * 880 * t) +
      0.15 * Math.cos(2 * Math.PI * 3100 * t);
    x[i] = Math.max(-1, Math.min(1, tone + 0.1 * noise));
  }
  return x;
}

describe('fastenhancer-dsp', () => {
  it('exports expected STFT constants', () => {
    expect(FE_SR).toBe(48000);
    expect(FE_N_FFT).toBe(1024);
    expect(FE_HOP).toBe(320);
    expect(FE_BINS).toBe(513);
  });

  it('roundtrips 9600-sample multi-tone + noise signal via feStft/feIstft with RMS < 1e-6', () => {
    const x = makeTestSignal(9600);
    const T = feFrameCount(x.length);
    const spec = feStft(x);
    expect(spec.length).toBe(T * FE_BINS * 2);

    const y = feIstft(spec, T, x.length);
    expect(y.length).toBe(x.length);
    expect(computeRmsDiff(x, y)).toBeLessThan(1e-6);
  });

  it('roundtrips short signal (400 < 512) via feStft/feIstft with RMS < 1e-6', () => {
    const x = makeTestSignal(400);
    const T = feFrameCount(x.length);
    const spec = feStft(x);
    const y = feIstft(spec, T, x.length);
    expect(y.length).toBe(x.length);
    expect(computeRmsDiff(x, y)).toBeLessThan(1e-6);
  });

  it.each([48000, 51234])(
    'roundtrips %i samples via FeStreamingAnalyzer + FeStreamingSynthesizer with RMS < 1e-6',
    (length) => {
      const x = makeTestSignal(length);
      const analyzer = new FeStreamingAnalyzer(x.length);
      const synth = new FeStreamingSynthesizer(x.length);
      const frameSpec = new Float32Array(FE_BINS * 2);
      const out = new Float32Array(x.length);
      let written = 0;

      // Feed in irregular chunks to exercise chunk boundary handling
      const chunkSize = 7919;
      for (let offset = 0; offset < x.length; offset += chunkSize) {
        analyzer.pushChunk(x.subarray(offset, Math.min(x.length, offset + chunkSize)));
        while (analyzer.nextFrame(frameSpec)) {
          const slice = synth.pushFrame(frameSpec);
          if (slice && slice.length > 0) {
            out.set(slice, written);
            written += slice.length;
          }
        }
      }

      const tail = synth.flush();
      if (tail.length > 0) {
        out.set(tail, written);
        written += tail.length;
      }

      expect(written).toBe(x.length);
      expect(computeRmsDiff(x, out)).toBeLessThan(1e-6);

      // Also verify streaming output matches full-buffer feIstft(feStft(x))
      const T = feFrameCount(x.length);
      const batch = feIstft(feStft(x), T, x.length);
      expect(computeRmsDiff(batch, out)).toBeLessThan(1e-6);
    },
  );

  it('pushFrameInto matches pushFrame sample-for-sample with zero allocations', () => {
    const x = makeTestSignal(16000);
    const analyzerA = new FeStreamingAnalyzer(x.length);
    const analyzerB = new FeStreamingAnalyzer(x.length);
    const synthA = new FeStreamingSynthesizer(x.length);
    const synthB = new FeStreamingSynthesizer(x.length);

    const frameSpecA = new Float32Array(FE_BINS * 2);
    const frameSpecB = new Float32Array(FE_BINS * 2);
    const outScratch = new Float32Array(FE_HOP);
    const outA = new Float32Array(x.length);
    const outB = new Float32Array(x.length);
    let writtenA = 0;
    let writtenB = 0;

    analyzerA.pushChunk(x);
    analyzerB.pushChunk(x);

    while (analyzerA.nextFrame(frameSpecA) && analyzerB.nextFrame(frameSpecB)) {
      const sliceA = synthA.pushFrame(frameSpecA);
      if (sliceA && sliceA.length > 0) {
        outA.set(sliceA, writtenA);
        writtenA += sliceA.length;
      }

      const countB = synthB.pushFrameInto(frameSpecB, outScratch);
      expect(countB).toBe(sliceA ? sliceA.length : 0);
      if (countB > 0) {
        outB.set(outScratch.subarray(0, countB), writtenB);
        writtenB += countB;
      }
    }

    const tailA = synthA.flush();
    const tailB = synthB.flush();
    outA.set(tailA, writtenA);
    outB.set(tailB, writtenB);
    writtenA += tailA.length;
    writtenB += tailB.length;

    expect(writtenA).toBe(x.length);
    expect(writtenB).toBe(x.length);
    expect(computeRmsDiff(outA, outB)).toBe(0);
  });

  it('computeParallelSegments returns 1 segment for short audio or 1 worker', () => {
    const shortTotal = FE_SR * 20;
    const shortSegs = computeParallelSegments(shortTotal, 4);
    expect(shortSegs).toEqual([
      {
        partIndex: 0,
        segStart: 0,
        segEnd: shortTotal,
        readStart: 0,
        readEnd: shortTotal,
        discardPrefix: 0,
        xfadeOutSamples: 0,
      },
    ]);

    const longTotal = FE_SR * 60;
    const singleSegs = computeParallelSegments(longTotal, 1);
    expect(singleSegs).toEqual([
      {
        partIndex: 0,
        segStart: 0,
        segEnd: longTotal,
        readStart: 0,
        readEnd: longTotal,
        discardPrefix: 0,
        xfadeOutSamples: 0,
      },
    ]);
  });

  it('computeParallelSegments splits 60s across 4 workers with warmup and xfade overlap', () => {
    const total = FE_SR * 60;
    const segs = computeParallelSegments(total, 4);
    expect(segs).toHaveLength(4);

    for (let k = 0; k < segs.length; k++) {
      const s = segs[k];
      expect(s.partIndex).toBe(k);
      expect(s.segStart).toBe(k === 0 ? 0 : segs[k - 1].segEnd);
      expect(s.discardPrefix).toBe(k === 0 ? 0 : 72000);
      expect(s.readStart).toBe(s.segStart - s.discardPrefix);
      expect(s.xfadeOutSamples).toBe(k === 3 ? 0 : 2400);
      expect(s.readEnd).toBe(s.segEnd + s.xfadeOutSamples);
    }
    expect(segs[3].segEnd).toBe(total);
  });

  it('stitchParallelSegments reconstructs a 60s sine wave seamlessly with maxAbsDiff < 1e-6', () => {
    const total = FE_SR * 60;
    const full = new Float32Array(total);
    for (let i = 0; i < total; i++) {
      full[i] = Math.sin((2 * Math.PI * 440 * i) / FE_SR);
    }

    const segs = computeParallelSegments(total, 4);
    const parts = segs.map((s) => ({
      samples: full.slice(s.segStart, s.readEnd),
      segStart: s.segStart,
      segEnd: s.segEnd,
      xfadeOutSamples: s.xfadeOutSamples,
    }));

    const stitched = stitchParallelSegments(parts, total);
    expect(stitched.length).toBe(total);

    let maxAbsDiff = 0;
    for (let i = 0; i < total; i++) {
      const d = Math.abs(stitched[i] - full[i]);
      if (d > maxAbsDiff) maxAbsDiff = d;
    }
    expect(maxAbsDiff).toBeLessThan(1e-6);
  });
});
