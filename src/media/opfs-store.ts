const OPFS_ROOT_DIR = 'isolate-sessions';
const CHUNK_SAMPLES = 262144; // 1 MiB of Float32 mono PCM

/**
 * Returns whether the Origin Private File System (OPFS) API is available in the current context.
 */
export function isOpfsAvailable(): boolean {
  return (
    typeof navigator !== 'undefined' &&
    typeof navigator.storage?.getDirectory === 'function'
  );
}

async function getSessionsRootDir(create = true): Promise<FileSystemDirectoryHandle> {
  if (!isOpfsAvailable()) {
    throw new Error('Origin Private File System (OPFS) is not available in this browser.');
  }
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle(OPFS_ROOT_DIR, { create });
}

function generateSessionId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

/**
 * Creates a new unique OPFS session directory under `isolate-sessions`.
 */
export async function createOpfsSession(): Promise<{
  sessionId: string;
  dir: FileSystemDirectoryHandle;
}> {
  const root = await getSessionsRootDir(true);
  const sessionId = generateSessionId();
  const dir = await root.getDirectoryHandle(sessionId, { create: true });
  return { sessionId, dir };
}

/**
 * Opens an existing OPFS session directory by id.
 */
export async function getOpfsSessionDir(
  sessionId: string,
): Promise<FileSystemDirectoryHandle> {
  const root = await getSessionsRootDir(false);
  return root.getDirectoryHandle(sessionId, { create: false });
}

/**
 * Deletes an OPFS session directory and all its contents, ignoring `NotFoundError`.
 */
export async function deleteOpfsSession(sessionId: string): Promise<void> {
  if (!isOpfsAvailable()) return;
  try {
    const root = await getSessionsRootDir(false);
    await root.removeEntry(sessionId, { recursive: true });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'NotFoundError') {
      return;
    }
    throw err;
  }
}

/**
 * Removes stale session directories under `isolate-sessions`, optionally preserving one active session.
 */
export async function cleanupStaleOpfsSessions(keepSessionId?: string): Promise<void> {
  if (!isOpfsAvailable()) return;
  let root: FileSystemDirectoryHandle;
  try {
    root = await getSessionsRootDir(false);
  } catch (err) {
    if (err instanceof DOMException && err.name === 'NotFoundError') {
      return;
    }
    throw err;
  }

  const dirWithEntries = root as FileSystemDirectoryHandle & {
    entries(): AsyncIterableIterator<[string, FileSystemHandle]>;
  };

  for await (const [name, handle] of dirWithEntries.entries()) {
    if (handle.kind !== 'directory' || name === keepSessionId) {
      continue;
    }
    try {
      await root.removeEntry(name, { recursive: true });
    } catch {
      // Ignore locked or already-removed stale session entries.
    }
  }
}

/**
 * Retrieves a `File` handle snapshot from an OPFS session directory.
 */
export async function getOpfsFile(
  sessionId: string,
  filename: string,
): Promise<File> {
  const dir = await getOpfsSessionDir(sessionId);
  const handle = await dir.getFileHandle(filename, { create: false });
  return handle.getFile();
}

/**
 * Reads a slice of Float32 mono PCM samples from an OPFS file without loading the entire file.
 */
export async function readOpfsPcmSlice(
  sessionId: string,
  filename: string,
  startSample: number,
  count: number,
): Promise<Float32Array> {
  if (count <= 0) {
    return new Float32Array(0);
  }
  const file = await getOpfsFile(sessionId, filename);
  const safeStart = Math.max(0, startSample);
  const buf = await file.slice(safeStart * 4, (safeStart + count) * 4).arrayBuffer();
  return new Float32Array(buf);
}

function buildWavHeader(sampleCount: number, sampleRate: number): Uint8Array<ArrayBuffer> {
  const dataByteLength = sampleCount * 2;
  const buffer = new ArrayBuffer(44);
  const view = new DataView(buffer);

  writeAscii(view, 0, 'RIFF');
  view.setUint32(4, 36 + dataByteLength, true);
  writeAscii(view, 8, 'WAVE');
  writeAscii(view, 12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeAscii(view, 36, 'data');
  view.setUint32(40, dataByteLength, true);

  return new Uint8Array(buffer);
}

function writeAscii(view: DataView, offset: number, text: string): void {
  for (let i = 0; i < text.length; i++) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}

function asByteSlice(samples: Float32Array): BufferSource {
  return new Uint8Array(samples.buffer, samples.byteOffset, samples.byteLength) as BufferSource;
}

async function readFloatSlice(
  file: File,
  startSample: number,
  count: number,
): Promise<Float32Array> {
  if (count <= 0) {
    return new Float32Array(0);
  }
  const buf = await file.slice(startSample * 4, (startSample + count) * 4).arrayBuffer();
  return new Float32Array(buf);
}

/**
 * Streams a Float32 mono PCM file in OPFS into a normalized 16-bit mono WAV file in the same session.
 */
export async function writeOpfsWavFromPcm(
  sessionId: string,
  pcmFilename: string,
  wavFilename: string,
  totalSamples: number,
  sampleRate = 48000,
  knownPeak?: number,
): Promise<File> {
  const dir = await getOpfsSessionDir(sessionId);
  const pcmHandle = await dir.getFileHandle(pcmFilename, { create: false });
  const pcmFile = await pcmHandle.getFile();

  const availableSamples = Math.floor(pcmFile.size / 4);
  const sampleCount = Math.max(0, Math.min(totalSamples, availableSamples));

  let peak: number;
  if (knownPeak !== undefined && Number.isFinite(knownPeak)) {
    peak = knownPeak;
  } else {
    // Pass 1: find peak amplitude across 1 MiB slices for safe normalization.
    peak = 0;
    for (let offset = 0; offset < sampleCount; offset += CHUNK_SAMPLES) {
      const count = Math.min(CHUNK_SAMPLES, sampleCount - offset);
      const buf = await pcmFile.slice(offset * 4, (offset + count) * 4).arrayBuffer();
      const slice = new Float32Array(buf);
      for (let i = 0; i < slice.length; i++) {
        const sample = slice[i];
        if (!Number.isFinite(sample)) continue;
        const abs = Math.abs(sample);
        if (abs > peak) {
          peak = abs;
        }
      }
    }
  }

  const scale = peak > 1 ? 1 / peak : 1;

  // Pass 2: stream-write WAV header and 16-bit PCM slices sequentially.
  const wavHandle = await dir.getFileHandle(wavFilename, { create: true });
  const writable = await wavHandle.createWritable();

  try {
    const header = buildWavHeader(sampleCount, sampleRate);
    await writable.write(header as BufferSource);

    for (let offset = 0; offset < sampleCount; offset += CHUNK_SAMPLES) {
      const count = Math.min(CHUNK_SAMPLES, sampleCount - offset);
      const buf = await pcmFile.slice(offset * 4, (offset + count) * 4).arrayBuffer();
      const floats = new Float32Array(buf);
      const int16 = new Int16Array(floats.length);

      for (let i = 0; i < floats.length; i++) {
        const raw = floats[i];
        const normalized = Number.isFinite(raw) ? raw * scale : 0;
        const clamped = Math.max(-1, Math.min(1, normalized));
        int16[i] = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
      }

      await writable.write(int16 as BufferSource);
    }

    await writable.close();
  } catch (err) {
    await writable.abort().catch(() => {});
    throw err;
  }

  return wavHandle.getFile();
}

export async function writeMixedOpfsWav(
  sessionId: string,
  totalSamples: number,
  sampleRate: number,
  strength: number,
  wavFilename = 'voice_mixed.wav',
): Promise<File> {
  const s = Math.max(0, Math.min(1, Number.isFinite(strength) ? strength : 1));
  if (s >= 0.999) {
    return getOpfsFile(sessionId, 'voice.wav');
  }

  const dir = await getOpfsSessionDir(sessionId);
  const voiceHandle = await dir.getFileHandle('voice.f32');
  const inputHandle = await dir.getFileHandle('input.f32');
  const voiceFile = await voiceHandle.getFile();
  const inputFile = await inputHandle.getFile();
  const sampleCount = Math.min(
    totalSamples,
    Math.floor(voiceFile.size / 4),
    Math.floor(inputFile.size / 4),
  );
  const bgGain = 1 - s;

  let peak = 0;
  for (let offset = 0; offset < sampleCount; offset += CHUNK_SAMPLES) {
    const count = Math.min(CHUNK_SAMPLES, sampleCount - offset);
    const [vBuf, iBuf] = await Promise.all([
      voiceFile.slice(offset * 4, (offset + count) * 4).arrayBuffer(),
      inputFile.slice(offset * 4, (offset + count) * 4).arrayBuffer(),
    ]);
    const vFloats = new Float32Array(vBuf);
    const iFloats = new Float32Array(iBuf);
    for (let i = 0; i < count; i++) {
      const mixed = s * vFloats[i] + bgGain * iFloats[i];
      const abs = Math.abs(mixed);
      if (Number.isFinite(mixed) && abs > peak) {
        peak = abs;
      }
    }
  }

  const scale = peak > 1 ? 1 / peak : 1;
  const wavHandle = await dir.getFileHandle(wavFilename, { create: true });
  const writable = await wavHandle.createWritable();

  try {
    const header = buildWavHeader(sampleCount, sampleRate);
    await writable.write(header as BufferSource);

    for (let offset = 0; offset < sampleCount; offset += CHUNK_SAMPLES) {
      const count = Math.min(CHUNK_SAMPLES, sampleCount - offset);
      const [vBuf, iBuf] = await Promise.all([
        voiceFile.slice(offset * 4, (offset + count) * 4).arrayBuffer(),
        inputFile.slice(offset * 4, (offset + count) * 4).arrayBuffer(),
      ]);
      const vFloats = new Float32Array(vBuf);
      const iFloats = new Float32Array(iBuf);
      const int16 = new Int16Array(count);

      for (let i = 0; i < count; i++) {
        const raw = s * vFloats[i] + bgGain * iFloats[i];
        const normalized = Number.isFinite(raw) ? raw * scale : 0;
        const clamped = Math.max(-1, Math.min(1, normalized));
        int16[i] = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
      }

      await writable.write(int16 as BufferSource);
    }

    await writable.close();
  } catch (err) {
    await writable.abort().catch(() => {});
    throw err;
  }

  return wavHandle.getFile();
}

export interface PartSegmentSpec {
  partIndex: number;
  segStart: number;
  segEnd: number;
  xfadeOutSamples: number;
}

/**
 * Merges per-part OPFS Float32 PCM files (`voice_part_${k}.f32` and `bg_part_${k}.f32`)
 * into `voice.f32` and `background.f32` with linear crossfading at part boundaries,
 * computing normalized 240-bin waveform peaks and the raw voice peak amplitude.
 */
export async function mergeOpfsPartFiles(
  sessionId: string,
  parts: PartSegmentSpec[],
  totalSamples: number,
  bins = 240,
): Promise<{ voicePeaks: Float32Array; backgroundPeaks: Float32Array; voicePeak: number }> {
  const dir = await getOpfsSessionDir(sessionId);
  const voiceHandle = await dir.getFileHandle('voice.f32', { create: true });
  const bgHandle = await dir.getFileHandle('background.f32', { create: true });
  const voiceWritable = await voiceHandle.createWritable();
  const bgWritable = await bgHandle.createWritable();
  let voiceClosed = false;
  let bgClosed = false;

  const safeBins = Math.max(0, bins);
  const voicePeaks = new Float32Array(safeBins);
  const backgroundPeaks = new Float32Array(safeBins);
  let voicePeak = 0;
  let bgPeak = 0;
  let writtenSamples = 0;
  const denom = Math.max(1, totalSamples);

  const writePairChunk = async (vChunk: Float32Array, bChunk: Float32Array) => {
    const len = Math.min(vChunk.length, bChunk.length);
    if (len === 0) return;
    const vOut = vChunk.length === len ? vChunk : vChunk.subarray(0, len);
    const bOut = bChunk.length === len ? bChunk : bChunk.subarray(0, len);
    await voiceWritable.write(asByteSlice(vOut));
    await bgWritable.write(asByteSlice(bOut));

    for (let i = 0; i < len; i++) {
      const bin =
        safeBins > 0
          ? Math.min(safeBins - 1, Math.floor(((writtenSamples + i) * safeBins) / denom))
          : 0;
      const vSample = vOut[i];
      if (Number.isFinite(vSample)) {
        const vAbs = Math.abs(vSample);
        if (vAbs > voicePeak) voicePeak = vAbs;
        if (safeBins > 0 && vAbs > voicePeaks[bin]) voicePeaks[bin] = vAbs;
      }
      const bSample = bOut[i];
      if (Number.isFinite(bSample)) {
        const bAbs = Math.abs(bSample);
        if (bAbs > bgPeak) bgPeak = bAbs;
        if (safeBins > 0 && bAbs > backgroundPeaks[bin]) backgroundPeaks[bin] = bAbs;
      }
    }
    writtenSamples += len;
  };

  try {
    let prevXfade = 0;
    let prevVoiceTail: Float32Array = new Float32Array(0);
    let prevBgTail: Float32Array = new Float32Array(0);

    for (let idx = 0; idx < parts.length; idx++) {
      const p = parts[idx];
      const segLen = Math.max(0, p.segEnd - p.segStart);
      const xfadeOut = Math.max(0, p.xfadeOutSamples);
      const vPartHandle = await dir.getFileHandle(`voice_part_${p.partIndex}.f32`, { create: false });
      const bPartHandle = await dir.getFileHandle(`bg_part_${p.partIndex}.f32`, { create: false });
      const vPartFile = await vPartHandle.getFile();
      const bPartFile = await bPartHandle.getFile();

      const overlap = idx > 0 ? Math.min(prevXfade, segLen) : 0;

      if (overlap > 0) {
        const currVoiceHead = await readFloatSlice(vPartFile, 0, overlap);
        const currBgHead = await readFloatSlice(bPartFile, 0, overlap);
        const blendCount = Math.min(
          overlap,
          currVoiceHead.length,
          currBgHead.length,
          prevVoiceTail.length,
          prevBgTail.length,
        );
        const blendedVoice = new Float32Array(blendCount);
        const blendedBg = new Float32Array(blendCount);

        for (let i = 0; i < blendCount; i++) {
          const t = prevXfade > 1 ? i / (prevXfade - 1) : 1;
          blendedVoice[i] = prevVoiceTail[i] * (1 - t) + currVoiceHead[i] * t;
          blendedBg[i] = prevBgTail[i] * (1 - t) + currBgHead[i] * t;
        }
        await writePairChunk(blendedVoice, blendedBg);
      }

      for (let offset = overlap; offset < segLen; offset += CHUNK_SAMPLES) {
        const count = Math.min(CHUNK_SAMPLES, segLen - offset);
        const vChunk = await readFloatSlice(vPartFile, offset, count);
        const bChunk = await readFloatSlice(bPartFile, offset, count);
        await writePairChunk(vChunk, bChunk);
      }

      if (xfadeOut > 0) {
        prevVoiceTail = await readFloatSlice(vPartFile, segLen, xfadeOut);
        prevBgTail = await readFloatSlice(bPartFile, segLen, xfadeOut);
        prevXfade = xfadeOut;
      } else {
        prevVoiceTail = new Float32Array(0);
        prevBgTail = new Float32Array(0);
        prevXfade = 0;
      }
    }

    if (voicePeak > 0) {
      const inv = 1 / voicePeak;
      for (let i = 0; i < safeBins; i++) {
        voicePeaks[i] *= inv;
      }
    }
    if (bgPeak > 0) {
      const inv = 1 / bgPeak;
      for (let i = 0; i < safeBins; i++) {
        backgroundPeaks[i] *= inv;
      }
    }

    await voiceWritable.close();
    voiceClosed = true;
    await bgWritable.close();
    bgClosed = true;

    return { voicePeaks, backgroundPeaks, voicePeak };
  } catch (err) {
    if (!voiceClosed) {
      await voiceWritable.abort().catch(() => {});
    }
    if (!bgClosed) {
      await bgWritable.abort().catch(() => {});
    }
    throw err;
  } finally {
    for (const p of parts) {
      await dir.removeEntry(`voice_part_${p.partIndex}.f32`).catch(() => {});
      await dir.removeEntry(`bg_part_${p.partIndex}.f32`).catch(() => {});
    }
  }
}
