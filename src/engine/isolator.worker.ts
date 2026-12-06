/// <reference lib="webworker" />

import type { EngineStatus, ProcessProgress, ProcessingMode } from '../types';
import { getOpfsSessionDir, readOpfsPcmSlice, writeOpfsWavFromPcm } from '../media/opfs-store';
import {
  StreamingPeaksAccumulator,
  computePeaks,
  computeResidualPeaks,
  isolate,
  isolateCompact,
  isolateStreaming,
} from './dsp';
import { loadModelAssets } from './model-cache';
import { bytesNeeded, createEngine, type VoiceIsolatorEngine } from './webgpu-engine';

interface SyncAccessHandle {
  read(buffer: ArrayBufferView | ArrayBuffer, options?: { at?: number }): number;
  write(buffer: ArrayBufferView | ArrayBuffer, options?: { at?: number }): number;
  flush(): void;
  close(): void;
}

type OpfsFileHandle = FileSystemFileHandle & {
  createSyncAccessHandle?: () => Promise<SyncAccessHandle>;
};

export type WorkerRequest =
  | { type: 'init'; memoryBudgetBytes: number; mobile?: boolean }
  | { type: 'process'; id: number; mode: 'standard' | 'compact'; samples: Float32Array }
  | { type: 'process-opfs'; id: number; sessionId: string; totalSamples: number; sampleRate: number }
  | { type: 'cancel'; id: number }
  | { type: 'dispose' };

export type WorkerResponse =
  | { type: 'status'; status: EngineStatus }
  | { type: 'progress'; id: number; progress: ProcessProgress }
  | {
      type: 'result';
      id: number;
      mode: ProcessingMode;
      totalSamples: number;
      voice: Float32Array | null;
      background: Float32Array | null;
      voicePeaks: Float32Array;
      backgroundPeaks: Float32Array;
      opfsSessionId?: string;
      elapsedSeconds: number;
      windowsProcessed: number;
    }
  | { type: 'error'; id: number; error: string; aborted?: boolean };

const workerScope = self as unknown as DedicatedWorkerGlobalScope;

let device: GPUDevice | null = null;
let engine: VoiceIsolatorEngine | null = null;
let disposed = false;
const activeControllers = new Map<number, AbortController>();

function postStatus(status: EngineStatus): void {
  workerScope.postMessage({ type: 'status', status } satisfies WorkerResponse);
}

function buildRequiredLimits(adapter: GPUAdapter): Record<string, number> {
  const lim = adapter.limits;
  return {
    maxBufferSize: lim.maxBufferSize,
    maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
    maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize,
    maxComputeInvocationsPerWorkgroup: lim.maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupsPerDimension: lim.maxComputeWorkgroupsPerDimension,
  };
}

async function handleInit(memoryBudgetBytes: number, mobile = false): Promise<void> {
  if (engine) {
    postStatus({
      phase: 'ready',
      backend: engine.info.f16 ? 'webgpu-f16' : 'webgpu-f32',
    });
    return;
  }

  disposed = false;
  postStatus({ phase: 'checking' });

  const gpu = workerScope.navigator?.gpu;
  if (!gpu) {
    postStatus({ phase: 'error', error: 'NO_WORKER_WEBGPU' });
    return;
  }

  try {
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      postStatus({ phase: 'error', error: 'No WebGPU adapter available.' });
      return;
    }

    const supportsF16 = adapter.features.has('shader-f16');
    const requiredFeatures: GPUFeatureName[] = supportsF16 ? ['shader-f16'] : [];
    const gpuDevice = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits: buildRequiredLimits(adapter),
    });

    if (disposed) {
      gpuDevice.destroy();
      return;
    }

    device = gpuDevice;
    gpuDevice.lost.then((info) => {
      if (!disposed) {
        engine = null;
        device = null;
        postStatus({
          phase: 'error',
          error: info.message || 'WebGPU device was lost.',
        });
      }
    });

    postStatus({ phase: 'downloading', progress: 0, loadedBytes: 0, totalBytes: 0 });
    const { manifest, weights, cached } = await loadModelAssets((loaded, total) => {
      postStatus({
        phase: 'downloading',
        progress: total > 0 ? Math.min(1, loaded / total) : 0,
        loadedBytes: loaded,
        totalBytes: total,
        cached: false,
      });
    });

    if (disposed) return;

    const useF16 = supportsF16 && manifest.tensors['enc.w']?.dtype === 'f16';
    const minRows = Math.max(
      Math.floor((manifest.config.chunk_seconds * manifest.config.sample_rate) / manifest.config.hop) + 1,
      manifest.config.bands.length,
    );
    const est = bytesNeeded(manifest, { f16: useF16, rows: minRows });
    if (est.total > memoryBudgetBytes) {
      throw new Error(
        `Insufficient GPU memory budget (${Math.round(memoryBudgetBytes / 1048576)} MiB < ${Math.ceil(est.total / 1048576)} MiB required).`,
      );
    }

    const effectiveBudget = Math.min(memoryBudgetBytes, adapter.limits.maxBufferSize);
    postStatus({ phase: 'compiling', cached });
    const created = await createEngine(gpuDevice, manifest, weights, {
      f16: supportsF16,
      budget: effectiveBudget,
      mobile,
    });

    if (disposed) {
      created.destroy();
      return;
    }

    engine = created;
    postStatus({
      phase: 'ready',
      backend: created.info.f16 ? 'webgpu-f16' : 'webgpu-f32',
      cached,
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
  if (!engine) {
    workerScope.postMessage({
      type: 'error',
      id,
      error: 'Engine is not initialized.',
    } satisfies WorkerResponse);
    return;
  }

  const currentEngine = engine;
  const controller = new AbortController();
  activeControllers.set(id, controller);

  const startedAt = performance.now();
  let windowsProcessed = 0;

  try {
    const onWindow = (completed: number, total: number) => {
      windowsProcessed = total;
      workerScope.postMessage({
        type: 'progress',
        id,
        progress: {
          windowIndex: completed,
          totalWindows: total,
          fraction: total > 0 ? completed / total : 0,
        },
      } satisfies WorkerResponse);
    };

    const runWindow = (spec: Float32Array, frames: number) => currentEngine.run(spec, frames);

    if (mode === 'compact') {
      const voice = await isolateCompact(samples, runWindow, onWindow, controller.signal);
      const voicePeaks = computePeaks(voice, 240);
      const backgroundPeaks = computeResidualPeaks(samples, voice, 240);
      const elapsedSeconds = (performance.now() - startedAt) / 1000;

      workerScope.postMessage(
        {
          type: 'result',
          id,
          mode: 'compact',
          totalSamples: samples.length,
          voice,
          background: null,
          voicePeaks,
          backgroundPeaks,
          elapsedSeconds,
          windowsProcessed,
        } satisfies WorkerResponse,
        [voice.buffer, voicePeaks.buffer, backgroundPeaks.buffer],
      );
      return;
    }

    const voice = await isolate(samples, runWindow, onWindow, controller.signal);

    const background = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
      background[i] = samples[i] - voice[i];
    }

    const voicePeaks = computePeaks(voice, 240);
    const backgroundPeaks = computePeaks(background, 240);
    const elapsedSeconds = (performance.now() - startedAt) / 1000;

    workerScope.postMessage(
      {
        type: 'result',
        id,
        mode: 'standard',
        totalSamples: samples.length,
        voice,
        background,
        voicePeaks,
        backgroundPeaks,
        elapsedSeconds,
        windowsProcessed,
      } satisfies WorkerResponse,
      [voice.buffer, background.buffer, voicePeaks.buffer, backgroundPeaks.buffer],
    );
  } catch (err) {
    const aborted = err instanceof DOMException && err.name === 'AbortError';
    workerScope.postMessage({
      type: 'error',
      id,
      error: aborted ? 'Cancelled' : err instanceof Error ? err.message : String(err),
      aborted,
    } satisfies WorkerResponse);
  } finally {
    activeControllers.delete(id);
  }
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

async function handleProcessOpfs(
  id: number,
  sessionId: string,
  totalSamples: number,
  sampleRate: number,
): Promise<void> {
  if (!engine) {
    workerScope.postMessage({
      type: 'error',
      id,
      error: 'Engine is not initialized.',
    } satisfies WorkerResponse);
    return;
  }

  const currentEngine = engine;
  const controller = new AbortController();
  activeControllers.set(id, controller);

  const startedAt = performance.now();
  let windowsProcessed = 0;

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

      if (inputSync && voiceSync && bgSync) {
        const iSync = inputSync;
        const vSync = voiceSync;
        const bSync = bgSync;

        await isolateStreaming(
          totalSamples,
          (start, length) => {
            const buf = new Float32Array(length);
            if (length > 0) {
              iSync.read(buf, { at: start * 4 });
            }
            return buf;
          },
          (offset, voiceSlice, inputSlice) => {
            const len = voiceSlice.length;
            if (len === 0) return;
            const bgSlice = new Float32Array(len);
            for (let i = 0; i < len; i++) {
              bgSlice[i] = inputSlice[i] - voiceSlice[i];
            }
            vSync.write(voiceSlice, { at: offset * 4 });
            bSync.write(bgSlice, { at: offset * 4 });
            voicePeaksAcc.push(offset, voiceSlice);
            bgPeaksAcc.push(offset, bgSlice);
          },
          (spec, frames) => currentEngine.run(spec, frames),
          (completed, total) => {
            windowsProcessed = total;
            workerScope.postMessage({
              type: 'progress',
              id,
              progress: {
                windowIndex: completed,
                totalWindows: total,
                fraction: total > 0 ? completed / total : 0,
              },
            } satisfies WorkerResponse);
          },
          controller.signal,
        );

        vSync.flush();
        bSync.flush();
      } else {
        voiceWritable = await voiceHandle.createWritable();
        bgWritable = await bgHandle.createWritable();
        const vWritable = voiceWritable;
        const bWritable = bgWritable;

        try {
          await isolateStreaming(
            totalSamples,
            (start, length) => readOpfsPcmSlice(sessionId, 'input.f32', start, length),
            async (offset, voiceSlice, inputSlice) => {
              const len = voiceSlice.length;
              if (len === 0) return;
              const bgSlice = new Float32Array(len);
              for (let i = 0; i < len; i++) {
                bgSlice[i] = inputSlice[i] - voiceSlice[i];
              }
              await vWritable.write({
                type: 'write',
                position: offset * 4,
                data: voiceSlice as BufferSource,
              });
              await bWritable.write({
                type: 'write',
                position: offset * 4,
                data: bgSlice as BufferSource,
              });
              voicePeaksAcc.push(offset, voiceSlice);
              bgPeaksAcc.push(offset, bgSlice);
            },
            (spec, frames) => currentEngine.run(spec, frames),
            (completed, total) => {
              windowsProcessed = total;
              workerScope.postMessage({
                type: 'progress',
                id,
                progress: {
                  windowIndex: completed,
                  totalWindows: total,
                  fraction: total > 0 ? completed / total : 0,
                },
              } satisfies WorkerResponse);
            },
            controller.signal,
          );

          await vWritable.close();
          voiceWritable = null;
          await bWritable.close();
          bgWritable = null;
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
        }
      }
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
        totalSamples,
        voice: null,
        background: null,
        voicePeaks,
        backgroundPeaks,
        opfsSessionId: sessionId,
        elapsedSeconds,
        windowsProcessed,
      } satisfies WorkerResponse,
      [voicePeaks.buffer, backgroundPeaks.buffer],
    );
  } catch (err) {
    const aborted = err instanceof DOMException && err.name === 'AbortError';
    workerScope.postMessage({
      type: 'error',
      id,
      error: aborted ? 'Cancelled' : err instanceof Error ? err.message : String(err),
      aborted,
    } satisfies WorkerResponse);
  } finally {
    activeControllers.delete(id);
  }
}

function handleDispose(): void {
  disposed = true;
  for (const controller of activeControllers.values()) {
    controller.abort();
  }
  activeControllers.clear();
  if (engine) {
    engine.destroy();
    engine = null;
  }
  if (device) {
    device.destroy();
    device = null;
  }
}

workerScope.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  switch (msg.type) {
    case 'init':
      void handleInit(msg.memoryBudgetBytes, msg.mobile);
      break;
    case 'process':
      void handleProcess(msg.id, msg.mode, msg.samples);
      break;
    case 'process-opfs':
      void handleProcessOpfs(msg.id, msg.sessionId, msg.totalSamples, msg.sampleRate);
      break;
    case 'cancel':
      activeControllers.get(msg.id)?.abort();
      break;
    case 'dispose':
      handleDispose();
      break;
  }
};
