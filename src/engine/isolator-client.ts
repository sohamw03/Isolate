import type { EngineStatus, IsolationResult, ProcessProgress } from '../types';
import {
  getOpfsFile,
  getOpfsSessionDir,
  readOpfsPcmSlice,
  writeOpfsWavFromPcm,
} from '../media/opfs-store';
import {
  StreamingPeaksAccumulator,
  computePeaks,
  computeResidualPeaks,
  isolate as runIsolatePipeline,
  isolateCompact,
  isolateStreaming,
} from './dsp';
import { isMobileDevice } from './device';
import type { WorkerRequest, WorkerResponse } from './isolator.worker';
import { loadModelAssets } from './model-cache';
import { bytesNeeded, createEngine, type VoiceIsolatorEngine } from './webgpu-engine';

interface PendingJob {
  id: number;
  resolve: (result: IsolationResult) => void;
  reject: (err: unknown) => void;
  onProgress?: (p: ProcessProgress) => void;
  controller?: AbortController;
}

function getMemoryBudgetBytes(mobile: boolean): number {
  if (mobile) {
    return 448 * 1024 * 1024;
  }
  const gb = (navigator as unknown as { deviceMemory?: number }).deviceMemory || 8;
  return (gb >= 8 ? 1350 : 512) * 1024 * 1024;
}

export class IsolatorClient {
  private status: EngineStatus = { phase: 'idle' };
  private listeners = new Set<(s: EngineStatus) => void>();
  private worker: Worker | null = null;
  private mainDevice: GPUDevice | null = null;
  private mainEngine: VoiceIsolatorEngine | null = null;
  private initPromise: Promise<EngineStatus> | null = null;
  private initResolver: ((s: EngineStatus) => void) | null = null;
  private nextJobId = 1;
  private activeJob: PendingJob | null = null;
  private disposed = false;

  subscribeStatus(cb: (s: EngineStatus) => void): () => void {
    this.listeners.add(cb);
    return () => {
      this.listeners.delete(cb);
    };
  }

  getStatus(): EngineStatus {
    return this.status;
  }

  private setStatus(next: EngineStatus): void {
    this.status = next;
    for (const cb of this.listeners) {
      cb(next);
    }
  }

  async init(): Promise<EngineStatus> {
    if (this.status.phase === 'ready') {
      return this.status;
    }
    if (this.initPromise) {
      return this.initPromise;
    }

    this.disposed = false;
    const mobile = isMobileDevice();
    const budget = getMemoryBudgetBytes(mobile);

    this.initPromise = new Promise<EngineStatus>((resolve) => {
      this.initResolver = resolve;
      this.startWorkerInit(budget, mobile);
    });

    try {
      return await this.initPromise;
    } finally {
      this.initPromise = null;
      this.initResolver = null;
    }
  }

  private finishInit(status: EngineStatus): void {
    if (this.initResolver) {
      const resolve = this.initResolver;
      this.initResolver = null;
      resolve(status);
    }
  }

  private startWorkerInit(memoryBudgetBytes: number, mobile: boolean): void {
    if (typeof Worker === 'undefined') {
      void this.fallbackToMainThread(memoryBudgetBytes, mobile);
      return;
    }

    try {
      const worker = new Worker(new URL('./isolator.worker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker = worker;

      worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
        this.handleWorkerMessage(event.data, memoryBudgetBytes);
      };

      worker.onerror = (event: ErrorEvent) => {
        const error = event.message || 'WebGPU worker failed.';
        const errStatus: EngineStatus = { phase: 'error', error };
        this.setStatus(errStatus);
        if (this.activeJob) {
          const job = this.activeJob;
          this.activeJob = null;
          job.reject(new Error(error));
        }
        this.finishInit(errStatus);
      };

      worker.postMessage({ type: 'init', memoryBudgetBytes, mobile } satisfies WorkerRequest);
    } catch {
      void this.fallbackToMainThread(memoryBudgetBytes, mobile);
    }
  }

  private handleWorkerMessage(msg: WorkerResponse, memoryBudgetBytes: number): void {
    if (this.disposed) return;

    switch (msg.type) {
      case 'status': {
        if (msg.status.phase === 'error' && msg.status.error === 'NO_WORKER_WEBGPU') {
          this.worker?.terminate();
          this.worker = null;
          void this.fallbackToMainThread(memoryBudgetBytes, isMobileDevice());
          return;
        }
        this.setStatus(msg.status);
        if (msg.status.phase === 'ready' || msg.status.phase === 'error') {
          this.finishInit(msg.status);
        }
        break;
      }
      case 'progress': {
        if (this.activeJob && this.activeJob.id === msg.id) {
          this.activeJob.onProgress?.(msg.progress);
        }
        break;
      }
      case 'result': {
        if (this.activeJob && this.activeJob.id === msg.id) {
          const job = this.activeJob;
          this.activeJob = null;
          job.resolve({
            mode: msg.mode,
            totalSamples: msg.totalSamples,
            voice: msg.voice,
            background: msg.background,
            voicePeaks: msg.voicePeaks,
            backgroundPeaks: msg.backgroundPeaks,
            opfsSessionId: msg.opfsSessionId,
            elapsedSeconds: msg.elapsedSeconds,
            windowsProcessed: msg.windowsProcessed,
          });
        }
        break;
      }
      case 'error': {
        if (this.activeJob && this.activeJob.id === msg.id) {
          const job = this.activeJob;
          this.activeJob = null;
          if (msg.aborted) {
            job.reject(new DOMException('Cancelled', 'AbortError'));
          } else {
            job.reject(new Error(msg.error));
          }
        }
        break;
      }
    }
  }

  private async fallbackToMainThread(memoryBudgetBytes: number, mobile: boolean): Promise<void> {
    this.setStatus({ phase: 'checking' });

    const gpu = typeof navigator !== 'undefined' ? navigator.gpu : undefined;
    if (!gpu) {
      const errStatus: EngineStatus = {
        phase: 'error',
        error: 'WebGPU is not supported in this browser.',
      };
      this.setStatus(errStatus);
      this.finishInit(errStatus);
      return;
    }

    try {
      const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) {
        throw new Error('No WebGPU adapter available.');
      }

      const supportsF16 = adapter.features.has('shader-f16');
      const requiredFeatures: GPUFeatureName[] = supportsF16 ? ['shader-f16'] : [];
      const lim = adapter.limits;
      const device = await adapter.requestDevice({
        requiredFeatures,
        requiredLimits: {
          maxBufferSize: lim.maxBufferSize,
          maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
          maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize,
          maxComputeInvocationsPerWorkgroup: lim.maxComputeInvocationsPerWorkgroup,
          maxComputeWorkgroupsPerDimension: lim.maxComputeWorkgroupsPerDimension,
        },
      });

      if (this.disposed) {
        device.destroy();
        return;
      }

      this.mainDevice = device;
      device.lost.then((info) => {
        if (!this.disposed) {
          this.mainEngine = null;
          this.mainDevice = null;
          this.setStatus({
            phase: 'error',
            error: info.message || 'WebGPU device was lost.',
          });
        }
      });

      this.setStatus({ phase: 'downloading', progress: 0, loadedBytes: 0, totalBytes: 0 });
      const { manifest, weights, cached } = await loadModelAssets((loaded, total) => {
        this.setStatus({
          phase: 'downloading',
          progress: total > 0 ? Math.min(1, loaded / total) : 0,
          loadedBytes: loaded,
          totalBytes: total,
          cached: false,
        });
      });

      if (this.disposed) return;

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

      const effectiveBudget = Math.min(memoryBudgetBytes, lim.maxBufferSize);
      this.setStatus({ phase: 'compiling', cached });
      const engine = await createEngine(device, manifest, weights, {
        f16: supportsF16,
        budget: effectiveBudget,
        mobile,
      });

      if (this.disposed) {
        engine.destroy();
        return;
      }

      this.mainEngine = engine;
      const readyStatus: EngineStatus = {
        phase: 'ready',
        backend: engine.info.f16 ? 'webgpu-f16' : 'webgpu-f32',
        cached,
      };
      this.setStatus(readyStatus);
      this.finishInit(readyStatus);
    } catch (err) {
      const errStatus: EngineStatus = {
        phase: 'error',
        error: err instanceof Error ? err.message : String(err),
      };
      this.setStatus(errStatus);
      this.finishInit(errStatus);
    }
  }

  async isolate(
    samples: Float32Array,
    mode: 'standard' | 'compact' = 'standard',
    onProgress?: (p: ProcessProgress) => void,
  ): Promise<IsolationResult> {
    if (this.status.phase !== 'ready') {
      throw new Error('Engine is not ready.');
    }
    if (this.activeJob) {
      throw new Error('Another isolation job is already in progress.');
    }

    const id = this.nextJobId++;

    if (this.worker) {
      const worker = this.worker;
      // Clone samples so the caller's Float32Array buffer is never detached on transfer.
      const cloned = new Float32Array(samples);
      return new Promise<IsolationResult>((resolve, reject) => {
        this.activeJob = { id, resolve, reject, onProgress };
        worker.postMessage(
          { type: 'process', id, mode, samples: cloned } satisfies WorkerRequest,
          [cloned.buffer],
        );
      });
    }

    if (!this.mainEngine) {
      throw new Error('Engine is not initialized.');
    }

    const engine = this.mainEngine;
    const controller = new AbortController();
    const startedAt = performance.now();
    let windowsProcessed = 0;

    return new Promise<IsolationResult>((resolve, reject) => {
      this.activeJob = { id, resolve, reject, onProgress, controller };

      void (async () => {
        try {
          const onWindow = (completed: number, total: number) => {
            windowsProcessed = total;
            onProgress?.({
              windowIndex: completed,
              totalWindows: total,
              fraction: total > 0 ? completed / total : 0,
            });
          };
          const runWindow = (spec: Float32Array, frames: number) => engine.run(spec, frames);

          if (mode === 'compact') {
            const voice = await isolateCompact(samples, runWindow, onWindow, controller.signal);
            const voicePeaks = computePeaks(voice, 240);
            const backgroundPeaks = computeResidualPeaks(samples, voice, 240);
            const elapsedSeconds = (performance.now() - startedAt) / 1000;

            if (this.activeJob?.id === id) {
              this.activeJob = null;
            }
            resolve({
              mode: 'compact',
              totalSamples: samples.length,
              voice,
              background: null,
              voicePeaks,
              backgroundPeaks,
              elapsedSeconds,
              windowsProcessed,
            });
            return;
          }

          const voice = await runIsolatePipeline(
            samples,
            runWindow,
            onWindow,
            controller.signal,
          );

          const background = new Float32Array(samples.length);
          for (let i = 0; i < samples.length; i++) {
            background[i] = samples[i] - voice[i];
          }

          const voicePeaks = computePeaks(voice, 240);
          const backgroundPeaks = computePeaks(background, 240);
          const elapsedSeconds = (performance.now() - startedAt) / 1000;

          if (this.activeJob?.id === id) {
            this.activeJob = null;
          }
          resolve({
            mode: 'standard',
            totalSamples: samples.length,
            voice,
            background,
            voicePeaks,
            backgroundPeaks,
            elapsedSeconds,
            windowsProcessed,
          });
        } catch (err) {
          if (this.activeJob?.id === id) {
            this.activeJob = null;
          }
          reject(err);
        }
      })();
    });
  }

  async isolateOpfs(
    sessionId: string,
    totalSamples: number,
    sampleRate: number,
    onProgress?: (p: ProcessProgress) => void,
  ): Promise<IsolationResult> {
    if (this.status.phase !== 'ready') {
      throw new Error('Engine is not ready.');
    }
    if (this.activeJob) {
      throw new Error('Another isolation job is already in progress.');
    }

    const id = this.nextJobId++;

    if (this.worker) {
      const worker = this.worker;
      const result = await new Promise<IsolationResult>((resolve, reject) => {
        this.activeJob = { id, resolve, reject, onProgress };
        worker.postMessage({
          type: 'process-opfs',
          id,
          sessionId,
          totalSamples,
          sampleRate,
        } satisfies WorkerRequest);
      });
      const wavFile = await getOpfsFile(sessionId, 'voice.wav');
      return {
        ...result,
        voiceWavUrl: URL.createObjectURL(wavFile),
      };
    }

    if (!this.mainEngine) {
      throw new Error('Engine is not initialized.');
    }

    const engine = this.mainEngine;
    const controller = new AbortController();
    const startedAt = performance.now();
    let windowsProcessed = 0;

    return new Promise<IsolationResult>((resolve, reject) => {
      this.activeJob = { id, resolve, reject, onProgress, controller };

      void (async () => {
        let voiceWritable: FileSystemWritableFileStream | null = null;
        let bgWritable: FileSystemWritableFileStream | null = null;
        try {
          const dir = await getOpfsSessionDir(sessionId);
          const voiceHandle = await dir.getFileHandle('voice.f32', { create: true });
          const bgHandle = await dir.getFileHandle('background.f32', { create: true });
          voiceWritable = await voiceHandle.createWritable();
          bgWritable = await bgHandle.createWritable();

          const vWritable = voiceWritable;
          const bWritable = bgWritable;
          const voicePeaksAcc = new StreamingPeaksAccumulator(totalSamples, 240);
          const bgPeaksAcc = new StreamingPeaksAccumulator(totalSamples, 240);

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
            (spec, frames) => engine.run(spec, frames),
            (completed, total) => {
              windowsProcessed = total;
              onProgress?.({
                windowIndex: completed,
                totalWindows: total,
                fraction: total > 0 ? completed / total : 0,
              });
            },
            controller.signal,
          );

          await vWritable.close();
          voiceWritable = null;
          await bWritable.close();
          bgWritable = null;

          await writeOpfsWavFromPcm(sessionId, 'voice.f32', 'voice.wav', totalSamples, sampleRate);
          const wavFile = await getOpfsFile(sessionId, 'voice.wav');
          const elapsedSeconds = (performance.now() - startedAt) / 1000;

          if (this.activeJob?.id === id) {
            this.activeJob = null;
          }
          resolve({
            mode: 'streaming',
            totalSamples,
            voice: null,
            background: null,
            voicePeaks: voicePeaksAcc.finalize(),
            backgroundPeaks: bgPeaksAcc.finalize(),
            opfsSessionId: sessionId,
            voiceWavUrl: URL.createObjectURL(wavFile),
            elapsedSeconds,
            windowsProcessed,
          });
        } catch (err) {
          if (voiceWritable) {
            await voiceWritable.abort().catch(() => {});
          }
          if (bgWritable) {
            await bgWritable.abort().catch(() => {});
          }
          if (this.activeJob?.id === id) {
            this.activeJob = null;
          }
          reject(err);
        }
      })();
    });
  }

  cancel(): void {
    if (!this.activeJob) return;
    if (this.worker) {
      this.worker.postMessage({ type: 'cancel', id: this.activeJob.id } satisfies WorkerRequest);
    } else if (this.activeJob.controller) {
      this.activeJob.controller.abort();
    }
  }

  dispose(): void {
    this.disposed = true;
    this.cancel();

    if (this.activeJob) {
      const job = this.activeJob;
      this.activeJob = null;
      job.reject(new DOMException('Cancelled', 'AbortError'));
    }

    if (this.worker) {
      this.worker.postMessage({ type: 'dispose' } satisfies WorkerRequest);
      this.worker.terminate();
      this.worker = null;
    }

    if (this.mainEngine) {
      this.mainEngine.destroy();
      this.mainEngine = null;
    }

    if (this.mainDevice) {
      this.mainDevice.destroy();
      this.mainDevice = null;
    }

    this.setStatus({ phase: 'idle' });
  }
}
