import { describe, expect, it } from 'vitest';
import {
  DPDF_BINS,
  DPDF_HOP,
  DPDF_LOOKAHEAD_SAMPLES,
  DPDF_N_FFT,
  DPDF_SR,
  DPDF_WINDOW,
  DpdfStreamingAnalyzer,
  DpdfStreamingSynthesizer,
  computeParallelSegments,
  dpdfFrameCount,
  dpdfIstft,
  dpdfStft,
  fft960,
  parseDpdfInitStateFromOnnx,
  stitchParallelSegments,
} from '../dpdfnet-dsp';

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
  let state = 123456789;
  for (let i = 0; i < length; i++) {
    state = (1664525 * state + 1013904223) >>> 0;
    const noise = (state / 0xffffffff) * 2 - 1;
    const t = i / DPDF_SR;
    const tone =
      0.35 * Math.sin(2 * Math.PI * 220 * t) +
      0.25 * Math.sin(2 * Math.PI * 880 * t) +
      0.15 * Math.cos(2 * Math.PI * 3100 * t);
    x[i] = Math.max(-1, Math.min(1, tone + 0.1 * noise));
  }
  return x;
}

function encodeVarint(value: number): number[] {
  const out: number[] = [];
  let v = value >>> 0;
  while (v >= 0x80) {
    out.push((v & 0x7f) | 0x80);
    v >>>= 7;
  }
  out.push(v);
  return out;
}

function encodeStringField(fieldNumber: number, text: string): Uint8Array {
  const bytes = new TextEncoder().encode(text);
  const tag = encodeVarint((fieldNumber << 3) | 2);
  const len = encodeVarint(bytes.length);
  const out = new Uint8Array(tag.length + len.length + bytes.length);
  out.set(tag, 0);
  out.set(len, tag.length);
  out.set(bytes, tag.length + len.length);
  return out;
}

function buildCraftedOnnxMetadata(entries: Record<string, string>): Uint8Array {
  const chunks: Uint8Array[] = [];
  for (const [k, v] of Object.entries(entries)) {
    const kf = encodeStringField(1, k);
    const vf = encodeStringField(2, v);
    const entryLen = kf.length + vf.length;
    const tag = encodeVarint((14 << 3) | 2);
    const len = encodeVarint(entryLen);
    const msg = new Uint8Array(tag.length + len.length + entryLen);
    msg.set(tag, 0);
    msg.set(len, tag.length);
    msg.set(kf, tag.length + len.length);
    msg.set(vf, tag.length + len.length + kf.length);
    chunks.push(msg);
  }
  const total = chunks.reduce((acc, c) => acc + c.length, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

describe('dpdfnet-dsp', () => {
  it('exports expected STFT constants', () => {
    expect(DPDF_SR).toBe(48000);
    expect(DPDF_N_FFT).toBe(960);
    expect(DPDF_HOP).toBe(480);
    expect(DPDF_BINS).toBe(481);
    expect(DPDF_LOOKAHEAD_SAMPLES).toBe(1920);
  });

  it('satisfies Vorbis window COLA property', () => {
    for (let i = 0; i < DPDF_HOP; i++) {
      const sumSq = DPDF_WINDOW[i] ** 2 + DPDF_WINDOW[i + DPDF_HOP] ** 2;
      expect(Math.abs(sumSq - 1)).toBeLessThan(1e-12);
    }
  });

  it('roundtrips 960-point complex FFT + iFFT with RMS < 1e-12', () => {
    const origRe = new Float64Array(DPDF_N_FFT);
    const origIm = new Float64Array(DPDF_N_FFT);
    let state = 987654321;
    for (let i = 0; i < DPDF_N_FFT; i++) {
      state = (1664525 * state + 1013904223) >>> 0;
      origRe[i] = (state / 0xffffffff) * 2 - 1;
      state = (1664525 * state + 1013904223) >>> 0;
      origIm[i] = (state / 0xffffffff) * 2 - 1;
    }

    const re = new Float64Array(origRe);
    const im = new Float64Array(origIm);
    fft960(re, im, -1);
    fft960(re, im, 1);

    let sumSq = 0;
    for (let i = 0; i < DPDF_N_FFT; i++) {
      const dr = re[i] / DPDF_N_FFT - origRe[i];
      const di = im[i] / DPDF_N_FFT - origIm[i];
      sumSq += dr * dr + di * di;
    }
    expect(Math.sqrt(sumSq / DPDF_N_FFT)).toBeLessThan(1e-12);
  });

  it('roundtrips 9600-sample and short 400-sample signals via dpdfStft/dpdfIstft with RMS < 1e-6', () => {
    for (const length of [9600, 400]) {
      const x = makeTestSignal(length);
      const T = dpdfFrameCount(x.length);
      const spec = dpdfStft(x);
      expect(spec.length).toBe(T * DPDF_BINS * 2);

      const y = dpdfIstft(spec, T, x.length, 0);
      expect(y.length).toBe(x.length);
      expect(computeRmsDiff(x, y)).toBeLessThan(1e-6);
    }
  });

  it('roundtrips 48000 samples via DpdfStreamingAnalyzer + DpdfStreamingSynthesizer(L, 0) with RMS < 1e-6', () => {
    const x = makeTestSignal(48000);
    const analyzer = new DpdfStreamingAnalyzer(x.length);
    const synth = new DpdfStreamingSynthesizer(x.length, 0);
    const frameSpec = new Float32Array(DPDF_BINS * 2);
    const out = new Float32Array(x.length);
    let written = 0;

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

    const T = dpdfFrameCount(x.length);
    const batch = dpdfIstft(dpdfStft(x), T, x.length, 0);
    expect(computeRmsDiff(batch, out)).toBeLessThan(1e-6);
  });

  it('pushFrameInto matches pushFrame sample-for-sample with zero allocations', () => {
    const x = makeTestSignal(16000);
    const analyzerA = new DpdfStreamingAnalyzer(x.length);
    const analyzerB = new DpdfStreamingAnalyzer(x.length);
    const synthA = new DpdfStreamingSynthesizer(x.length, 0);
    const synthB = new DpdfStreamingSynthesizer(x.length, 0);

    const frameSpecA = new Float32Array(DPDF_BINS * 2);
    const frameSpecB = new Float32Array(DPDF_BINS * 2);
    const outScratch = new Float32Array(DPDF_HOP);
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

  it('compensates 4-frame lookahead delay in DpdfStreamingSynthesizer(L, DPDF_LOOKAHEAD_SAMPLES)', () => {
    const x = makeTestSignal(19200);
    const T = dpdfFrameCount(x.length, DPDF_LOOKAHEAD_SAMPLES);
    const spec = dpdfStft(x, DPDF_LOOKAHEAD_SAMPLES);
    const frameSize = DPDF_BINS * 2;
    const delayedSpec = new Float32Array(spec.length);
    // Simulate 4-hop (1920-sample) model lookahead delay
    for (let t = 4; t < T; t++) {
      delayedSpec.set(spec.subarray((t - 4) * frameSize, (t - 3) * frameSize), t * frameSize);
    }

    const synth = new DpdfStreamingSynthesizer(x.length, DPDF_LOOKAHEAD_SAMPLES);
    const out = new Float32Array(x.length);
    const scratch = new Float32Array(DPDF_HOP);
    let written = 0;
    for (let t = 0; t < T; t++) {
      const count = synth.pushFrameInto(
        delayedSpec.subarray(t * frameSize, (t + 1) * frameSize),
        scratch,
      );
      if (count > 0) {
        out.set(scratch.subarray(0, count), written);
        written += count;
      }
    }
    const tail = synth.flush();
    out.set(tail, written);
    written += tail.length;

    expect(written).toBe(x.length);
    expect(computeRmsDiff(x, out)).toBeLessThan(1e-6);
  });

  it('parses DPDFNet initial state metadata from crafted ONNX protobuf bytes', () => {
    const bytes = buildCraftedOnnxMetadata({
      state_size: '8',
      erb_norm_state_size: '3',
      spec_norm_state_size: '2',
      erb_norm_init: '-1.5,0.25,3.75',
      spec_norm_init: '0.125,-0.5',
    });

    const state = parseDpdfInitStateFromOnnx(bytes);
    expect(state.length).toBe(8);
    expect(Array.from(state)).toEqual([-1.5, 0.25, 3.75, 0.125, -0.5, 0, 0, 0]);
  });

  it('computeParallelSegments returns 1 segment for short audio or 1 worker', () => {
    const shortTotal = DPDF_SR * 20;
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

    const longTotal = DPDF_SR * 60;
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
    const total = DPDF_SR * 60;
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
    const total = DPDF_SR * 60;
    const full = new Float32Array(total);
    for (let i = 0; i < total; i++) {
      full[i] = Math.sin((2 * Math.PI * 440 * i) / DPDF_SR);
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
