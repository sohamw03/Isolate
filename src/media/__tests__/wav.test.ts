import { afterEach, describe, expect, it, vi } from 'vitest';
import { encodeWav16, encodeWavFloat32, mixVoiceWithOriginal } from '../wav';
import { computeBackgroundStem, selectProcessingMode } from '../decode';
import {
  mergeOpfsPartFiles,
  readOpfsPcmSlice,
  writeOpfsWavFromPcm,
} from '../opfs-store';

function readAscii(view: DataView, offset: number, length: number): string {
  let out = '';
  for (let i = 0; i < length; i++) {
    out += String.fromCharCode(view.getUint8(offset + i));
  }
  return out;
}

describe('WAV encoding', () => {
  it('encodes 16-bit mono 48 kHz WAV with valid RIFF/WAVE header and exact byte length', async () => {
    const samples = new Float32Array([0, 0.5, -0.5, 1.0, -1.0]);
    const blob = encodeWav16(samples, 48000);

    expect(blob.type).toBe('audio/wav');
    expect(blob.size).toBe(44 + samples.length * 2);

    const view = new DataView(await blob.arrayBuffer());
    expect(readAscii(view, 0, 4)).toBe('RIFF');
    expect(view.getUint32(4, true)).toBe(36 + samples.length * 2);
    expect(readAscii(view, 8, 4)).toBe('WAVE');
    expect(readAscii(view, 12, 4)).toBe('fmt ');
    expect(view.getUint32(16, true)).toBe(16);
    expect(view.getUint16(20, true)).toBe(1); // PCM
    expect(view.getUint16(22, true)).toBe(1); // mono
    expect(view.getUint32(24, true)).toBe(48000);
    expect(view.getUint32(28, true)).toBe(96000); // byteRate = 48000 * 2
    expect(view.getUint16(32, true)).toBe(2); // blockAlign
    expect(view.getUint16(34, true)).toBe(16); // bitsPerSample
    expect(readAscii(view, 36, 4)).toBe('data');
    expect(view.getUint32(40, true)).toBe(samples.length * 2);

    expect(view.getInt16(44, true)).toBe(0);
    expect(view.getInt16(46, true)).toBe(Math.round(0.5 * 0x7fff));
    expect(view.getInt16(48, true)).toBe(Math.round(-0.5 * 0x8000));
    expect(view.getInt16(50, true)).toBe(0x7fff);
    expect(view.getInt16(52, true)).toBe(-0x8000);
  });

  it('applies soft peak scaling when peak > 1.0 in encodeWav16 so nothing clips', async () => {
    const samples = new Float32Array([2.0, -1.0, 0.5, -2.0]);
    const blob = encodeWav16(samples, 48000);
    const view = new DataView(await blob.arrayBuffer());

    // Peak is 2.0, so scale = 0.5: [1.0, -0.5, 0.25, -1.0]
    expect(view.getInt16(44, true)).toBe(0x7fff);
    expect(view.getInt16(46, true)).toBe(Math.round(-0.5 * 0x8000));
    expect(view.getInt16(48, true)).toBe(Math.round(0.25 * 0x7fff));
    expect(view.getInt16(50, true)).toBe(-0x8000);
  });

  it('encodes 32-bit IEEE float mono WAV with format tag 3 and exact byte length', async () => {
    const samples = new Float32Array([0.125, -0.75, 1.5, -1.25]);
    const blob = encodeWavFloat32(samples, 48000);

    expect(blob.type).toBe('audio/wav');
    expect(blob.size).toBe(44 + samples.length * 4);

    const view = new DataView(await blob.arrayBuffer());
    expect(readAscii(view, 0, 4)).toBe('RIFF');
    expect(view.getUint32(4, true)).toBe(36 + samples.length * 4);
    expect(readAscii(view, 8, 4)).toBe('WAVE');
    expect(view.getUint16(20, true)).toBe(3); // IEEE float
    expect(view.getUint16(22, true)).toBe(1); // mono
    expect(view.getUint32(24, true)).toBe(48000);
    expect(view.getUint32(28, true)).toBe(192000); // byteRate = 48000 * 4
    expect(view.getUint16(32, true)).toBe(4); // blockAlign
    expect(view.getUint16(34, true)).toBe(32); // bitsPerSample
    expect(view.getUint32(40, true)).toBe(samples.length * 4);

    for (let i = 0; i < samples.length; i++) {
      expect(view.getFloat32(44 + i * 4, true)).toBeCloseTo(samples[i], 6);
    }
  });

  it('preserves residual conservation: voice[i] + (input[i] - voice[i]) === input[i]', () => {
    const input = new Float32Array([0.42, -0.87, 0.1337, -0.0005, 0.9999]);
    const voice = new Float32Array([0.31, -0.52, 0.1, -0.0002, 0.75]);
    const background = new Float32Array(input.length);

    for (let i = 0; i < input.length; i++) {
      background[i] = input[i] - voice[i];
      expect(voice[i] + background[i]).toBeCloseTo(input[i], 6);
    }
  });

  it('mixVoiceWithOriginal blends voice and original by strength', () => {
    const voice = new Float32Array([0.4, -0.2, 0.8]);
    const original = new Float32Array([0.8, 0.2, 0.0]);

    expect(mixVoiceWithOriginal(voice, original, 1)).toBe(voice);
    expect(mixVoiceWithOriginal(voice, original, 0)).toBe(original);

    const mixed = mixVoiceWithOriginal(voice, original, 0.75);
    expect(mixed[0]).toBeCloseTo(0.75 * 0.4 + 0.25 * 0.8, 6);
    expect(mixed[1]).toBeCloseTo(0.75 * -0.2 + 0.25 * 0.2, 6);
    expect(mixed[2]).toBeCloseTo(0.75 * 0.8 + 0.25 * 0.0, 6);
  });
});

describe('Processing mode selection & background stem', () => {
  it('selects standard, compact, and streaming tiers based on duration and OPFS availability', () => {
    expect(selectProcessingMode(300, true)).toBe('standard');
    expect(selectProcessingMode(300, false)).toBe('standard');
    expect(selectProcessingMode(600, true)).toBe('standard');
    expect(selectProcessingMode(600, false)).toBe('standard');

    expect(selectProcessingMode(601, true)).toBe('compact');
    expect(selectProcessingMode(601, false)).toBe('compact');
    expect(selectProcessingMode(1800, true)).toBe('compact');
    expect(selectProcessingMode(1800, false)).toBe('compact');

    expect(selectProcessingMode(1801, true)).toBe('streaming');
    expect(selectProcessingMode(1801, false)).toBe('compact');
  });

  it('computes background stem as input minus voice', () => {
    const input = new Float32Array([0.5, -0.25, 0.8, -0.9]);
    const voice = new Float32Array([0.3, -0.1, 0.2, -0.4]);
    const background = computeBackgroundStem(input, voice);

    expect(background.length).toBe(input.length);
    for (let i = 0; i < input.length; i++) {
      expect(background[i]).toBeCloseTo(input[i] - voice[i], 6);
      expect(voice[i] + background[i]).toBeCloseTo(input[i], 6);
    }
  });
});

function createMockOpfsRoot() {
  const dirs = new Map<string, Map<string, Uint8Array>>();

  function makeDirHandle(name: string, store: Map<string, Uint8Array>): FileSystemDirectoryHandle {
    return {
      kind: 'directory',
      name,
      async getDirectoryHandle(subName: string, opts?: { create?: boolean }) {
        let sub = dirs.get(subName);
        if (!sub) {
          if (!opts?.create) throw new DOMException('Not found', 'NotFoundError');
          sub = new Map<string, Uint8Array>();
          dirs.set(subName, sub);
        }
        return makeDirHandle(subName, sub);
      },
      async getFileHandle(fileName: string, opts?: { create?: boolean }) {
        if (!store.has(fileName)) {
          if (!opts?.create) throw new DOMException('Not found', 'NotFoundError');
          store.set(fileName, new Uint8Array(0));
        }
        return {
          kind: 'file',
          name: fileName,
          async getFile() {
            const bytes = store.get(fileName) ?? new Uint8Array(0);
            return new File([bytes.slice()], fileName);
          },
          async createWritable() {
            const chunks: Uint8Array[] = [];
            return {
              async write(data: BufferSource | Blob | string) {
                if (data instanceof ArrayBuffer) {
                  chunks.push(new Uint8Array(data.slice(0)));
                } else if (ArrayBuffer.isView(data)) {
                  chunks.push(new Uint8Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)));
                }
              },
              async close() {
                const total = chunks.reduce((sum, c) => sum + c.byteLength, 0);
                const merged = new Uint8Array(total);
                let offset = 0;
                for (const c of chunks) {
                  merged.set(c, offset);
                  offset += c.byteLength;
                }
                store.set(fileName, merged);
              },
              async abort() {
                chunks.length = 0;
              },
            } as unknown as FileSystemWritableFileStream;
          },
        } as unknown as FileSystemFileHandle;
      },
      async removeEntry(entryName: string) {
        if (!store.delete(entryName)) {
          throw new DOMException('Not found', 'NotFoundError');
        }
      },
    } as unknown as FileSystemDirectoryHandle;
  }

  const rootStore = new Map<string, Uint8Array>();
  dirs.set('isolate-sessions', new Map<string, Uint8Array>());
  return {
    dirs,
    root: makeDirHandle('root', rootStore),
  };
}

describe('OPFS part merging and knownPeak WAV export', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('merges part files with linear crossfade, computes peaks, and deletes temp part files', async () => {
    const { dirs, root } = createMockOpfsRoot();
    vi.stubGlobal('navigator', {
      storage: {
        getDirectory: async () => root,
      },
    });

    const sessionId = 'test-session';
    const sessionStore = new Map<string, Uint8Array>();
    dirs.set(sessionId, sessionStore);

    // Part 0: segLen = 4, xfadeOutSamples = 3 -> 7 samples total
    // Part 1: segLen = 5, xfadeOutSamples = 0 -> 5 samples total
    const v0 = new Float32Array([0.1, 0.2, 0.3, 0.4, 1.0, 1.0, 1.0]);
    const b0 = new Float32Array([0.05, 0.05, 0.05, 0.05, 0.2, 0.2, 0.2]);
    const v1 = new Float32Array([0.0, 0.5, 2.0, 0.6, 0.7]);
    const b1 = new Float32Array([0.8, 0.4, 0.0, 0.1, 0.2]);

    sessionStore.set('voice_part_0.f32', new Uint8Array(v0.buffer.slice(0)));
    sessionStore.set('bg_part_0.f32', new Uint8Array(b0.buffer.slice(0)));
    sessionStore.set('voice_part_1.f32', new Uint8Array(v1.buffer.slice(0)));
    sessionStore.set('bg_part_1.f32', new Uint8Array(b1.buffer.slice(0)));

    const totalSamples = 9;
    const { voicePeaks, backgroundPeaks, voicePeak } = await mergeOpfsPartFiles(
      sessionId,
      [
        { partIndex: 0, segStart: 0, segEnd: 4, xfadeOutSamples: 3 },
        { partIndex: 1, segStart: 4, segEnd: 9, xfadeOutSamples: 0 },
      ],
      totalSamples,
      9,
    );

    expect(voicePeak).toBeCloseTo(2.0, 6);
    expect(voicePeaks.length).toBe(9);
    expect(backgroundPeaks.length).toBe(9);

    const mergedVoice = await readOpfsPcmSlice(sessionId, 'voice.f32', 0, totalSamples);
    const mergedBg = await readOpfsPcmSlice(sessionId, 'background.f32', 0, totalSamples);

    // Expected voice:
    // [0..3]: 0.1, 0.2, 0.3, 0.4
    // [4..6] seam: t = 0, 0.5, 1.0 between [1.0, 1.0, 1.0] and [0.0, 0.5, 2.0] => [1.0, 0.75, 2.0]
    // [7..8]: 0.6, 0.7
    const expectedVoice = [0.1, 0.2, 0.3, 0.4, 1.0, 0.75, 2.0, 0.6, 0.7];
    const expectedBg = [0.05, 0.05, 0.05, 0.05, 0.2, 0.3, 0.0, 0.1, 0.2];

    for (let i = 0; i < totalSamples; i++) {
      expect(mergedVoice[i]).toBeCloseTo(expectedVoice[i], 5);
      expect(mergedBg[i]).toBeCloseTo(expectedBg[i], 5);
    }

    // Temp part files must be deleted
    expect(sessionStore.has('voice_part_0.f32')).toBe(false);
    expect(sessionStore.has('bg_part_0.f32')).toBe(false);
    expect(sessionStore.has('voice_part_1.f32')).toBe(false);
    expect(sessionStore.has('bg_part_1.f32')).toBe(false);

    // writeOpfsWavFromPcm with knownPeak skips Pass 1 and matches Pass 1 result
    const wavWithPeak = await writeOpfsWavFromPcm(
      sessionId,
      'voice.f32',
      'voice-known.wav',
      totalSamples,
      48000,
      voicePeak,
    );
    const wavScanned = await writeOpfsWavFromPcm(
      sessionId,
      'voice.f32',
      'voice-scanned.wav',
      totalSamples,
      48000,
    );
    expect(new Uint8Array(await wavWithPeak.arrayBuffer())).toEqual(
      new Uint8Array(await wavScanned.arrayBuffer()),
    );
  });
});
