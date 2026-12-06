/// <reference lib="webworker" />

import * as ort from 'onnxruntime-web/wasm';
import type { EngineStatus, ProcessProgress, ProcessingMode, QualityMode } from '../types';
import { getOpfsSessionDir, readOpfsPcmSlice, writeOpfsWavFromPcm } from '../media/opfs-store';
import { StreamingPeaksAccumulator, computePeaks, computeResidualPeaks } from './dsp';
import {
  FE_BINS,
  FE_HOP,
  FeStreamingAnalyzer,
  FeStreamingSynthesizer,
  feFrameCount,
} from './fastenhancer-dsp';

ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

const MODEL_URL = '/models/fastenhancer_m_spec.onnx';
const CACHE_SIZE = 72 * 72; // 5184
const CACHE_COUNT = 4;
const OPFS_CHUNK_SAMPLES = 192000; // ~4s at 48 kHz
const PROGRESS_INTERVAL_MS = 150;
const YIELD_INTERVAL_MS = 500;

interface SyncAccessHandle {
  read(buffer: ArrayBufferView | ArrayBuffer, options?: { at?: number }): number;
  write(buffer: ArrayBufferView | ArrayBuffer, options?: { at?: number }): number;
  flush(): void;
  close(): void;
}

type OpfsFileHandle = FileSystemFileHandle & {
  createSyncAccessHandle?: () => Promise<SyncAccessHandle>;
};

export type FastWorkerRequest =
  | { type: 'init'; modelBytes?: Uint8Array }
  | { type: 'process'; id: number; mode: 'standard' | 'compact'; samples: Float32Array }
  | { type: 'process-opfs'; id: number; sessionId: string; totalSamples: number; sampleRate: number }
  | {
      type: 'process-segment';
      id: number;
      samples: Float32Array;
      discardPrefix: number;
      keepLength: number;
    }
  | {
      type: 'process-segment-opfs';
      id: number;
      sessionId: string;
      partIndex: number;
      readStart: number;
      readEnd: number;
      discardPrefix: number;
      keepLength: number;
    }
  | { type: 'cancel'; id: number }
  | { type: 'dispose' };

export type FastWorkerResponse =
  | { type: 'status'; status: EngineStatus }
  | { type: 'progress'; id: number; progress: ProcessProgress }
  | {
      type: 'result';
      id: number;
      mode: ProcessingMode;
      quality: QualityMode;
      totalSamples: number;
      voice: Float32Array | null;
      background: Float32Array | null;
      voicePeaks: Float32Array;
      backgroundPeaks: Float32Array;
      opfsSessionId?: string;
      elapsedSeconds: number;
      windowsProcessed: number;
    }
  | {
      type: 'segment-result';
      id: number;
      voice: Float32Array;
      framesProcessed: number;
    }
  | {
      type: 'opfs-segment-done';
      id: number;
      partIndex: number;
      framesProcessed: number;
    }
  | { type: 'error'; id: number; error: string; aborted?: boolean };

const workerScope = self as unknown as DedicatedWorkerGlobalScope;

let session: ort.InferenceSession | null = null;
let disposed = false;
const activeControllers = new Map<number, AbortController>();

const yieldChannel = typeof MessageChannel !== 'undefined' ? new MessageChannel() : null;
const yieldQueue: (() => void)[] = [];
if (yieldChannel) {
  yieldChannel.port1.onmessage = () => {
    const resolve = yieldQueue.shift();
    resolve?.();
  };
}

function yieldImmediate(): Promise<void> {
  if (!yieldChannel) {
    return Promise.resolve();
  }
  return new Promise<void>((resolve) => {
    yieldQueue.push(resolve);
    yieldChannel.port2.postMessage(null);
  });
}

function postStatus(status: EngineStatus): void {
  workerScope.postMessage({ type: 'status', status } satisfies FastWorkerResponse);
}

function postProgress(id: number, windowIndex: number, totalWindows: number): void {
  workerScope.postMessage({
    type: 'progress',
    id,
    progress: {
      windowIndex,
      totalWindows,
      fraction: totalWindows > 0 ? Math.min(1, windowIndex / totalWindows) : 1,
    },
  } satisfies FastWorkerResponse);
}

function safeCloseSyncHandle(handle: SyncAccessHandle | null): SyncAccessHandle | null {
  if (!handle) return null;
  try {
    handle.close();
  } catch {
    // Ignore close errors during cleanup.
  }
  return null;
}

function clampToUnit(v: number): number {
  if (v > 1) return 1;
  if (v < -1) return -1;
  return Number.isFinite(v) ? v : 0;
}

interface ModelRunState {
  specInBuf: Float32Array;
  specOutBuf: Float32Array;
  specInTensor: ort.Tensor;
  cacheBufs: Float32Array[];
  cacheTensors: ort.Tensor[];
  feeds: Record<string, ort.Tensor>;
}

function createModelRunState(): ModelRunState {
  const specInBuf = new Float32Array(FE_BINS * 2);
  const specOutBuf = new Float32Array(FE_BINS * 2);
  const specInTensor = new ort.Tensor('float32', specInBuf, [1, FE_BINS, 1, 2]);
  const cacheBufs: Float32Array[] = [];
  const cacheTensors: ort.Tensor[] = [];
  const feeds: Record<string, ort.Tensor> = { spec_in: specInTensor };

  for (let i = 0; i < CACHE_COUNT; i++) {
    const buf = new Float32Array(CACHE_SIZE);
    const tensor = new ort.Tensor('float32', buf, [1, 72, 72]);
    cacheBufs.push(buf);
    cacheTensors.push(tensor);
    feeds[`cache_in_${i}`] = tensor;
  }

  return { specInBuf, specOutBuf, specInTensor, cacheBufs, cacheTensors, feeds };
}

function disposeRunState(state: ModelRunState): void {
  state.specInTensor.dispose();
  for (const t of state.cacheTensors) {
    t.dispose();
  }
}

async function runSingleFrame(
  activeSession: ort.InferenceSession,
  state: ModelRunState,
): Promise<void> {
  const outputs = await activeSession.run(state.feeds);
  const specOut = outputs['spec_out'];
  const cacheOut0 = outputs['cache_out_0'];
  const cacheOut1 = outputs['cache_out_1'];
  const cacheOut2 = outputs['cache_out_2'];
  const cacheOut3 = outputs['cache_out_3'];
  try {
    if (!specOut) {
      throw new Error('Model output missing spec_out.');
    }
    state.specOutBuf.set(specOut.data as Float32Array);

    if (!cacheOut0 || !cacheOut1 || !cacheOut2 || !cacheOut3) {
      throw new Error('Model output missing cache_out.');
    }
    state.cacheBufs[0].set(cacheOut0.data as Float32Array);
    state.cacheBufs[1].set(cacheOut1.data as Float32Array);
    state.cacheBufs[2].set(cacheOut2.data as Float32Array);
    state.cacheBufs[3].set(cacheOut3.data as Float32Array);
  } finally {
    specOut?.dispose();
    cacheOut0?.dispose();
    cacheOut1?.dispose();
    cacheOut2?.dispose();
    cacheOut3?.dispose();
  }
}

async function fetchModelBytes(): Promise<Uint8Array> {
  const response = await fetch(MODEL_URL, { cache: 'no-store' });
  if (!response.ok) {
    throw new Error(`Failed to fetch FastEnhancer model (${response.status} ${response.statusText}).`);
  }

  const totalBytes = Number(response.headers.get('content-length') || 0);
  if (!response.body) {
    const buf = new Uint8Array(await response.arrayBuffer());
    postStatus({
      phase: 'downloading',
      progress: 1,
      loadedBytes: buf.byteLength,
      totalBytes: buf.byteLength,
      cached: false,
    });
    return buf;
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loadedBytes = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value && value.byteLength > 0) {
      chunks.push(value);
      loadedBytes += value.byteLength;
      postStatus({
        phase: 'downloading',
        progress: totalBytes > 0 ? Math.min(1, loadedBytes / totalBytes) : 0,
        loadedBytes,
        totalBytes,
        cached: false,
      });
    }
  }

  const combined = new Uint8Array(loadedBytes);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return combined;
}

async function handleInit(providedModelBytes?: Uint8Array): Promise<void> {
  if (session) {
    postStatus({
      phase: 'ready',
      backend: 'wasm-simd',
    });
    return;
  }

  disposed = false;
  postStatus({ phase: 'checking' });

  try {
    let modelBytes: Uint8Array;
    if (providedModelBytes && providedModelBytes.byteLength > 0) {
      modelBytes = providedModelBytes;
    } else {
      postStatus({ phase: 'downloading', progress: 0, loadedBytes: 0, totalBytes: 0 });
      modelBytes = await fetchModelBytes();
      if (disposed) return;
    }

    postStatus({ phase: 'compiling', cached: false });
    const created = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });

    if (disposed) {
      await created.release();
      return;
    }

    session = created;
    postStatus({
      phase: 'ready',
      backend: 'wasm-simd',
      cached: false,
    });
  } catch (err) {
    postStatus({
      phase: 'error',
      error: err instanceof Error ? err.message : String(err),
    });
  }
}

async function handleProcess(
  id: number,
  mode: 'standard' | 'compact',
  samples: Float32Array,
): Promise<void> {
  if (!session) {
    workerScope.postMessage({
      type: 'error',
      id,
      error: 'FastEnhancer engine is not initialized.',
    } satisfies FastWorkerResponse);
    return;
  }

  const activeSession = session;
  const controller = new AbortController();
  activeControllers.set(id, controller);

  const startedAt = performance.now();
  const totalFrames = feFrameCount(samples.length);
  const state = createModelRunState();
  const frameOutScratch = new Float32Array(FE_HOP);

  try {
    postProgress(id, 0, totalFrames);

    const analyzer = new FeStreamingAnalyzer(samples.length);
    const synth = new FeStreamingSynthesizer(samples.length);
    const voice = new Float32Array(samples.length);
    let written = 0;
    let frameIndex = 0;
    let lastProgressAt = startedAt;
    let lastYieldAt = startedAt;

    analyzer.pushChunk(samples);

    while (analyzer.nextFrame(state.specInBuf)) {
      if (controller.signal.aborted) {
        throw new DOMException('Cancelled', 'AbortError');
      }

      await runSingleFrame(activeSession, state);

      const count = synth.pushFrameInto(state.specOutBuf, frameOutScratch);
      if (count > 0) {
        for (let i = 0; i < count; i++) {
          voice[written + i] = clampToUnit(frameOutScratch[i]);
        }
        written += count;
      }

      frameIndex++;
      const now = performance.now();
      if (now - lastProgressAt >= PROGRESS_INTERVAL_MS) {
        lastProgressAt = now;
        postProgress(id, frameIndex, totalFrames);
      }
      if (now - lastYieldAt >= YIELD_INTERVAL_MS) {
        lastYieldAt = now;
        await yieldImmediate();
      }
    }

    const tail = synth.flush();
    if (tail.length > 0) {
      for (let i = 0; i < tail.length; i++) {
        voice[written + i] = clampToUnit(tail[i]);
      }
      written += tail.length;
    }

    postProgress(id, totalFrames, totalFrames);

    const elapsedSeconds = (performance.now() - startedAt) / 1000;

    if (mode === 'compact') {
      const voicePeaks = computePeaks(voice, 240);
      const backgroundPeaks = computeResidualPeaks(samples, voice, 240);

      workerScope.postMessage(
        {
          type: 'result',
          id,
          mode: 'compact',
          quality: 'fast',
          totalSamples: samples.length,
          voice,
          background: null,
          voicePeaks,
          backgroundPeaks,
          elapsedSeconds,
          windowsProcessed: totalFrames,
        } satisfies FastWorkerResponse,
        [voice.buffer, voicePeaks.buffer, backgroundPeaks.buffer],
      );
      return;
    }

    const background = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
      background[i] = samples[i] - voice[i];
    }

    const voicePeaks = computePeaks(voice, 240);
    const backgroundPeaks = computePeaks(background, 240);

    workerScope.postMessage(
      {
        type: 'result',
        id,
        mode: 'standard',
        quality: 'fast',
        totalSamples: samples.length,
        voice,
        background,
        voicePeaks,
        backgroundPeaks,
        elapsedSeconds,
        windowsProcessed: totalFrames,
      } satisfies FastWorkerResponse,
      [voice.buffer, background.buffer, voicePeaks.buffer, backgroundPeaks.buffer],
    );
  } catch (err) {
    const aborted = err instanceof DOMException && err.name === 'AbortError';
    workerScope.postMessage({
      type: 'error',
      id,
      error: aborted ? 'Cancelled' : err instanceof Error ? err.message : String(err),
      aborted,
    } satisfies FastWorkerResponse);
  } finally {
    disposeRunState(state);
    activeControllers.delete(id);
  }
}

async function handleProcessSegment(
  id: number,
  samples: Float32Array,
  discardPrefix: number,
  keepLength: number,
): Promise<void> {
  if (!session) {
    workerScope.postMessage({
      type: 'error',
      id,
      error: 'FastEnhancer engine is not initialized.',
    } satisfies FastWorkerResponse);
    return;
  }

  const activeSession = session;
  const controller = new AbortController();
  activeControllers.set(id, controller);

  const totalFrames = feFrameCount(samples.length);
  const state = createModelRunState();
  const frameOutScratch = new Float32Array(FE_HOP);

  try {
    postProgress(id, 0, totalFrames);

    const analyzer = new FeStreamingAnalyzer(samples.length);
    const synth = new FeStreamingSynthesizer(samples.length);
    const voice = new Float32Array(keepLength);
    const keepEnd = discardPrefix + keepLength;
    let emittedOffset = 0;
    let frameIndex = 0;
    let lastProgressAt = performance.now();
    let lastYieldAt = lastProgressAt;

    analyzer.pushChunk(samples);

    while (analyzer.nextFrame(state.specInBuf)) {
      if (controller.signal.aborted) {
        throw new DOMException('Cancelled', 'AbortError');
      }

      await runSingleFrame(activeSession, state);

      const count = synth.pushFrameInto(state.specOutBuf, frameOutScratch);
      if (count > 0) {
        const blockEnd = emittedOffset + count;
        if (blockEnd > discardPrefix && emittedOffset < keepEnd) {
          const startIdx = Math.max(0, discardPrefix - emittedOffset);
          const endIdx = Math.min(count, keepEnd - emittedOffset);
          for (let i = startIdx; i < endIdx; i++) {
            voice[emittedOffset + i - discardPrefix] = clampToUnit(frameOutScratch[i]);
          }
        }
        emittedOffset = blockEnd;
      }

      frameIndex++;
      const now = performance.now();
      if (now - lastProgressAt >= PROGRESS_INTERVAL_MS) {
        lastProgressAt = now;
        postProgress(id, frameIndex, totalFrames);
      }
      if (now - lastYieldAt >= YIELD_INTERVAL_MS) {
        lastYieldAt = now;
        await yieldImmediate();
      }
    }

    const tail = synth.flush();
    if (tail.length > 0) {
      const blockEnd = emittedOffset + tail.length;
      if (blockEnd > discardPrefix && emittedOffset < keepEnd) {
        const startIdx = Math.max(0, discardPrefix - emittedOffset);
        const endIdx = Math.min(tail.length, keepEnd - emittedOffset);
        for (let i = startIdx; i < endIdx; i++) {
          voice[emittedOffset + i - discardPrefix] = clampToUnit(tail[i]);
        }
      }
    }

    postProgress(id, totalFrames, totalFrames);

    workerScope.postMessage(
      {
        type: 'segment-result',
        id,
        voice,
        framesProcessed: totalFrames,
      } satisfies FastWorkerResponse,
      [voice.buffer],
    );
  } catch (err) {
    const aborted = err instanceof DOMException && err.name === 'AbortError';
    workerScope.postMessage({
      type: 'error',
      id,
      error: aborted ? 'Cancelled' : err instanceof Error ? err.message : String(err),
      aborted,
    } satisfies FastWorkerResponse);
  } finally {
    disposeRunState(state);
    activeControllers.delete(id);
  }
}

async function handleProcessSegmentOpfs(
  id: number,
  sessionId: string,
  partIndex: number,
  readStart: number,
  readEnd: number,
  discardPrefix: number,
  keepLength: number,
): Promise<void> {
  if (!session) {
    workerScope.postMessage({
      type: 'error',
      id,
      error: 'FastEnhancer engine is not initialized.',
    } satisfies FastWorkerResponse);
    return;
  }

  const activeSession = session;
  const controller = new AbortController();
  activeControllers.set(id, controller);

  const segmentLength = Math.max(0, readEnd - readStart);
  const totalFrames = feFrameCount(segmentLength);
  const state = createModelRunState();
  const frameOutScratch = new Float32Array(FE_HOP);

  try {
    const dir = await getOpfsSessionDir(sessionId);
    const voiceHandle = (await dir.getFileHandle(`voice_part_${partIndex}.f32`, {
      create: true,
    })) as OpfsFileHandle;
    const bgHandle = (await dir.getFileHandle(`bg_part_${partIndex}.f32`, {
      create: true,
    })) as OpfsFileHandle;

    let voiceSync: SyncAccessHandle | null = null;
    let bgSync: SyncAccessHandle | null = null;
    let voiceWritable: FileSystemWritableFileStream | null = null;
    let bgWritable: FileSystemWritableFileStream | null = null;

    try {
      if (
        typeof voiceHandle.createSyncAccessHandle === 'function' &&
        typeof bgHandle.createSyncAccessHandle === 'function'
      ) {
        try {
          voiceSync = await voiceHandle.createSyncAccessHandle();
          bgSync = await bgHandle.createSyncAccessHandle();
        } catch {
          voiceSync = safeCloseSyncHandle(voiceSync);
          bgSync = safeCloseSyncHandle(bgSync);
        }
      }

      if (!voiceSync || !bgSync) {
        voiceWritable = await voiceHandle.createWritable();
        bgWritable = await bgHandle.createWritable();
      }

      const analyzer = new FeStreamingAnalyzer(segmentLength);
      const synth = new FeStreamingSynthesizer(segmentLength);
      const pendingVoice = new Float32Array(OPFS_CHUNK_SAMPLES + 1024);
      const bgScratch = new Float32Array(OPFS_CHUNK_SAMPLES + 1024);
      const keepEnd = discardPrefix + keepLength;
      let pendingCount = 0;
      let emittedOffset = 0;
      let partWrittenOffset = 0;
      let frameIndex = 0;
      let lastProgressAt = performance.now();
      let lastYieldAt = lastProgressAt;

      const flushPending = async (countToFlush: number) => {
        if (countToFlush <= 0) return;
        const voiceSlice = pendingVoice.subarray(0, countToFlush);
        const inputSlice = await readOpfsPcmSlice(
          sessionId,
          'input.f32',
          readStart + discardPrefix + partWrittenOffset,
          countToFlush,
        );
        const bgSlice = bgScratch.subarray(0, countToFlush);
        for (let i = 0; i < countToFlush; i++) {
          bgSlice[i] = inputSlice[i] - voiceSlice[i];
        }

        if (voiceSync && bgSync) {
          voiceSync.write(voiceSlice, { at: partWrittenOffset * 4 });
          bgSync.write(bgSlice, { at: partWrittenOffset * 4 });
        } else if (voiceWritable && bgWritable) {
          await voiceWritable.write({
            type: 'write',
            position: partWrittenOffset * 4,
            data: new Float32Array(voiceSlice) as BufferSource,
          });
          await bgWritable.write({
            type: 'write',
            position: partWrittenOffset * 4,
            data: new Float32Array(bgSlice) as BufferSource,
          });
        }

        partWrittenOffset += countToFlush;
        if (pendingCount > countToFlush) {
          pendingVoice.copyWithin(0, countToFlush, pendingCount);
        }
        pendingCount -= countToFlush;
      };

      const appendKept = async (buf: Float32Array, count: number) => {
        if (count <= 0) return;
        const blockEnd = emittedOffset + count;
        if (blockEnd > discardPrefix && emittedOffset < keepEnd) {
          const startIdx = Math.max(0, discardPrefix - emittedOffset);
          const endIdx = Math.min(count, keepEnd - emittedOffset);
          for (let i = startIdx; i < endIdx; i++) {
            pendingVoice[pendingCount++] = clampToUnit(buf[i]);
          }
          if (pendingCount >= OPFS_CHUNK_SAMPLES) {
            await flushPending(pendingCount);
          }
        }
        emittedOffset = blockEnd;
      };

      postProgress(id, 0, totalFrames);

      const processAvailableFrames = async () => {
        while (analyzer.nextFrame(state.specInBuf)) {
          if (controller.signal.aborted) {
            throw new DOMException('Cancelled', 'AbortError');
          }

          await runSingleFrame(activeSession, state);

          const count = synth.pushFrameInto(state.specOutBuf, frameOutScratch);
          await appendKept(frameOutScratch, count);

          frameIndex++;
          const now = performance.now();
          if (now - lastProgressAt >= PROGRESS_INTERVAL_MS) {
            lastProgressAt = now;
            postProgress(id, frameIndex, totalFrames);
          }
          if (now - lastYieldAt >= YIELD_INTERVAL_MS) {
            lastYieldAt = now;
            await yieldImmediate();
          }
        }
      };

      if (segmentLength === 0) {
        await processAvailableFrames();
      } else {
        for (let offset = readStart; offset < readEnd; offset += OPFS_CHUNK_SAMPLES) {
          if (controller.signal.aborted) {
            throw new DOMException('Cancelled', 'AbortError');
          }
          const readLen = Math.min(OPFS_CHUNK_SAMPLES, readEnd - offset);
          const chunk = await readOpfsPcmSlice(sessionId, 'input.f32', offset, readLen);
          analyzer.pushChunk(chunk);
          await processAvailableFrames();
        }
      }

      const tail = synth.flush();
      await appendKept(tail, tail.length);
      await flushPending(pendingCount);

      postProgress(id, totalFrames, totalFrames);

      if (voiceSync && bgSync) {
        voiceSync.flush();
        bgSync.flush();
      } else if (voiceWritable && bgWritable) {
        await voiceWritable.close();
        voiceWritable = null;
        await bgWritable.close();
        bgWritable = null;
      }
    } catch (err) {
      if (voiceWritable) {
        await voiceWritable.abort().catch(() => {});
        voiceWritable = null;
      }
      if (bgWritable) {
        await bgWritable.abort().catch(() => {});
        bgWritable = null;
      }
      throw err;
    } finally {
      voiceSync = safeCloseSyncHandle(voiceSync);
      bgSync = safeCloseSyncHandle(bgSync);
    }

    workerScope.postMessage({
      type: 'opfs-segment-done',
      id,
      partIndex,
      framesProcessed: totalFrames,
    } satisfies FastWorkerResponse);
  } catch (err) {
    const aborted = err instanceof DOMException && err.name === 'AbortError';
    workerScope.postMessage({
      type: 'error',
      id,
      error: aborted ? 'Cancelled' : err instanceof Error ? err.message : String(err),
      aborted,
    } satisfies FastWorkerResponse);
  } finally {
    disposeRunState(state);
    activeControllers.delete(id);
  }
}

async function handleProcessOpfs(
  id: number,
  sessionId: string,
  totalSamples: number,
  sampleRate: number,
): Promise<void> {
  if (!session) {
    workerScope.postMessage({
      type: 'error',
      id,
      error: 'FastEnhancer engine is not initialized.',
    } satisfies FastWorkerResponse);
    return;
  }

  const activeSession = session;
  const controller = new AbortController();
  activeControllers.set(id, controller);

  const startedAt = performance.now();
  const totalFrames = feFrameCount(totalSamples);
  const state = createModelRunState();
  const frameOutScratch = new Float32Array(FE_HOP);

  try {
    const dir = await getOpfsSessionDir(sessionId);
    const inputHandle = (await dir.getFileHandle('input.f32', { create: false })) as OpfsFileHandle;
    const voiceHandle = (await dir.getFileHandle('voice.f32', { create: true })) as OpfsFileHandle;
    const bgHandle = (await dir.getFileHandle('background.f32', { create: true })) as OpfsFileHandle;

    let inputSync: SyncAccessHandle | null = null;
    let voiceSync: SyncAccessHandle | null = null;
    let bgSync: SyncAccessHandle | null = null;
    let voiceWritable: FileSystemWritableFileStream | null = null;
    let bgWritable: FileSystemWritableFileStream | null = null;

    const voicePeaksAcc = new StreamingPeaksAccumulator(totalSamples, 240);
    const bgPeaksAcc = new StreamingPeaksAccumulator(totalSamples, 240);

    try {
      if (
        typeof inputHandle.createSyncAccessHandle === 'function' &&
        typeof voiceHandle.createSyncAccessHandle === 'function' &&
        typeof bgHandle.createSyncAccessHandle === 'function'
      ) {
        try {
          inputSync = await inputHandle.createSyncAccessHandle();
          voiceSync = await voiceHandle.createSyncAccessHandle();
          bgSync = await bgHandle.createSyncAccessHandle();
        } catch {
          inputSync = safeCloseSyncHandle(inputSync);
          voiceSync = safeCloseSyncHandle(voiceSync);
          bgSync = safeCloseSyncHandle(bgSync);
        }
      }

      const useSync = Boolean(inputSync && voiceSync && bgSync);
      if (!useSync) {
        voiceWritable = await voiceHandle.createWritable();
        bgWritable = await bgHandle.createWritable();
      }

      const analyzer = new FeStreamingAnalyzer(totalSamples);
      const synth = new FeStreamingSynthesizer(totalSamples);
      const pendingVoice = new Float32Array(OPFS_CHUNK_SAMPLES + 1024);
      let pendingCount = 0;
      let writtenOffset = 0;
      let frameIndex = 0;
      let lastProgressAt = performance.now();
      let lastYieldAt = lastProgressAt;

      const flushPendingVoice = async (countToFlush: number) => {
        if (countToFlush <= 0) return;
        const voiceSlice = pendingVoice.slice(0, countToFlush);
        let inputSlice: Float32Array;
        if (inputSync) {
          inputSlice = new Float32Array(countToFlush);
          inputSync.read(inputSlice, { at: writtenOffset * 4 });
        } else {
          inputSlice = await readOpfsPcmSlice(sessionId, 'input.f32', writtenOffset, countToFlush);
        }

        const bgSlice = new Float32Array(countToFlush);
        for (let i = 0; i < countToFlush; i++) {
          bgSlice[i] = inputSlice[i] - voiceSlice[i];
        }

        if (voiceSync && bgSync) {
          voiceSync.write(voiceSlice, { at: writtenOffset * 4 });
          bgSync.write(bgSlice, { at: writtenOffset * 4 });
        } else if (voiceWritable && bgWritable) {
          await voiceWritable.write({
            type: 'write',
            position: writtenOffset * 4,
            data: voiceSlice as BufferSource,
          });
          await bgWritable.write({
            type: 'write',
            position: writtenOffset * 4,
            data: bgSlice as BufferSource,
          });
        }

        voicePeaksAcc.push(writtenOffset, voiceSlice);
        bgPeaksAcc.push(writtenOffset, bgSlice);
        writtenOffset += countToFlush;

        if (pendingCount > countToFlush) {
          pendingVoice.copyWithin(0, countToFlush, pendingCount);
        }
        pendingCount -= countToFlush;
      };

      postProgress(id, 0, totalFrames);

      const processAvailableFrames = async () => {
        while (analyzer.nextFrame(state.specInBuf)) {
          if (controller.signal.aborted) {
            throw new DOMException('Cancelled', 'AbortError');
          }

          await runSingleFrame(activeSession, state);

          const count = synth.pushFrameInto(state.specOutBuf, frameOutScratch);
          if (count > 0) {
            for (let i = 0; i < count; i++) {
              pendingVoice[pendingCount + i] = clampToUnit(frameOutScratch[i]);
            }
            pendingCount += count;
            if (pendingCount >= OPFS_CHUNK_SAMPLES) {
              await flushPendingVoice(pendingCount);
            }
          }

          frameIndex++;
          const now = performance.now();
          if (now - lastProgressAt >= PROGRESS_INTERVAL_MS) {
            lastProgressAt = now;
            postProgress(id, frameIndex, totalFrames);
          }
          if (now - lastYieldAt >= YIELD_INTERVAL_MS) {
            lastYieldAt = now;
            await yieldImmediate();
          }
        }
      };

      if (totalSamples === 0) {
        await processAvailableFrames();
      } else {
        for (let readOffset = 0; readOffset < totalSamples; readOffset += OPFS_CHUNK_SAMPLES) {
          if (controller.signal.aborted) {
            throw new DOMException('Cancelled', 'AbortError');
          }
          const readLen = Math.min(OPFS_CHUNK_SAMPLES, totalSamples - readOffset);
          let chunk: Float32Array;
          if (inputSync) {
            chunk = new Float32Array(readLen);
            inputSync.read(chunk, { at: readOffset * 4 });
          } else {
            chunk = await readOpfsPcmSlice(sessionId, 'input.f32', readOffset, readLen);
          }

          analyzer.pushChunk(chunk);
          await processAvailableFrames();
        }
      }

      const tail = synth.flush();
      if (tail.length > 0) {
        for (let i = 0; i < tail.length; i++) {
          pendingVoice[pendingCount + i] = clampToUnit(tail[i]);
        }
        pendingCount += tail.length;
      }
      await flushPendingVoice(pendingCount);

      postProgress(id, totalFrames, totalFrames);

      if (voiceSync && bgSync) {
        voiceSync.flush();
        bgSync.flush();
      } else if (voiceWritable && bgWritable) {
        await voiceWritable.close();
        voiceWritable = null;
        await bgWritable.close();
        bgWritable = null;
      }
    } catch (err) {
      if (voiceWritable) {
        await voiceWritable.abort().catch(() => {});
        voiceWritable = null;
      }
      if (bgWritable) {
        await bgWritable.abort().catch(() => {});
        bgWritable = null;
      }
      throw err;
    } finally {
      inputSync = safeCloseSyncHandle(inputSync);
      voiceSync = safeCloseSyncHandle(voiceSync);
      bgSync = safeCloseSyncHandle(bgSync);
    }

    await writeOpfsWavFromPcm(sessionId, 'voice.f32', 'voice.wav', totalSamples, sampleRate);

    const voicePeaks = voicePeaksAcc.finalize();
    const backgroundPeaks = bgPeaksAcc.finalize();
    const elapsedSeconds = (performance.now() - startedAt) / 1000;

    workerScope.postMessage(
      {
        type: 'result',
        id,
        mode: 'streaming',
        quality: 'fast',
        totalSamples,
        voice: null,
        background: null,
        voicePeaks,
        backgroundPeaks,
        opfsSessionId: sessionId,
        elapsedSeconds,
        windowsProcessed: totalFrames,
      } satisfies FastWorkerResponse,
      [voicePeaks.buffer, backgroundPeaks.buffer],
    );
  } catch (err) {
    const aborted = err instanceof DOMException && err.name === 'AbortError';
    workerScope.postMessage({
      type: 'error',
      id,
      error: aborted ? 'Cancelled' : err instanceof Error ? err.message : String(err),
      aborted,
    } satisfies FastWorkerResponse);
  } finally {
    disposeRunState(state);
    activeControllers.delete(id);
  }
}

function handleDispose(): void {
  disposed = true;
  for (const controller of activeControllers.values()) {
    controller.abort();
  }
  activeControllers.clear();
  if (session) {
    const toRelease = session;
    session = null;
    void toRelease.release().catch(() => {});
  }
}

workerScope.onmessage = (event: MessageEvent<FastWorkerRequest>) => {
  const msg = event.data;
  switch (msg.type) {
    case 'init':
      void handleInit(msg.modelBytes);
      break;
    case 'process':
      void handleProcess(msg.id, msg.mode, msg.samples);
      break;
    case 'process-opfs':
      void handleProcessOpfs(msg.id, msg.sessionId, msg.totalSamples, msg.sampleRate);
      break;
    case 'process-segment':
      void handleProcessSegment(msg.id, msg.samples, msg.discardPrefix, msg.keepLength);
      break;
    case 'process-segment-opfs':
      void handleProcessSegmentOpfs(
        msg.id,
        msg.sessionId,
        msg.partIndex,
        msg.readStart,
        msg.readEnd,
        msg.discardPrefix,
        msg.keepLength,
      );
      break;
    case 'cancel':
      activeControllers.get(msg.id)?.abort();
      break;
    case 'dispose':
      handleDispose();
      break;
  }
};
