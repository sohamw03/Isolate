import type { EngineStatus, IsolationResult, ProcessProgress } from '../types';
import { mergeOpfsPartFiles, writeOpfsWavFromPcm } from '../media/opfs-store';
import { isMobileDevice } from './device';
import { computePeaks, computeResidualPeaks } from './dsp';
import { computeParallelSegments, stitchParallelSegments } from './dpdfnet-dsp';
import type { DpdfWorkerRequest, DpdfWorkerResponse } from './dpdfnet.worker';

const MODEL_URL =
  'https://huggingface.co/Ceva-IP/DPDFNet/resolve/dd6818d00f50c836fed43a6243ebe49116de5964/onnx/dpdfnet8_48khz_hr.onnx';

type WorkerResultMsg = Extract<DpdfWorkerResponse, { type: 'result' }>;
type WorkerSegmentResultMsg = Extract<DpdfWorkerResponse, { type: 'segment-result' }>;
type WorkerOpfsSegmentDoneMsg = Extract<DpdfWorkerResponse, { type: 'opfs-segment-done' }>;
type WorkerErrorMsg = Extract<DpdfWorkerResponse, { type: 'error' }>;

interface JobHandler {
  workerIndex: number;
  onProgress?: (p: ProcessProgress) => void;
  onResult?: (msg: WorkerResultMsg) => void;
  onSegmentResult?: (msg: WorkerSegmentResultMsg) => void;
  onOpfsSegmentDone?: (msg: WorkerOpfsSegmentDoneMsg) => void;
  onError: (err: unknown) => void;
}

export class DpdfNetClient {
  private readonly maxWorkers = isMobileDevice()
    ? Math.min(2, Math.max(1, Math.floor(((typeof navigator !== 'undefined' ? navigator.hardwareConcurrency : 4) || 4) / 2)))
    : Math.min(
        12,
        Math.max(1, (typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4) - 1),
      );
  private status: EngineStatus = { phase: 'idle' };
  private listeners = new Set<(s: EngineStatus) => void>();
  private workers: Worker[] = [];
  private workerReady: boolean[] = [];
  private workerInitPromises: (Promise<void> | null)[] = [];
  private modelBytes: Uint8Array | null = null;
  private initPromise: Promise<EngineStatus> | null = null;
  private nextJobId = 1;
  private activeJobIds = new Set<number>();
  private jobHandlers = new Map<number, JobHandler>();
  private isRunning = false;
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

  private async fetchModelBytes(): Promise<Uint8Array> {
    const response = await fetch(MODEL_URL, { cache: 'no-store' });
    if (!response.ok) {
      throw new Error(
        `Failed to fetch DPDFNet-8 model (${response.status} ${response.statusText}).`,
      );
    }

    const totalBytes = Number(response.headers.get('content-length') || 0);
    if (!response.body) {
      const buf = new Uint8Array(await response.arrayBuffer());
      this.setStatus({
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
        this.setStatus({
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

  private spawnAndInitWorker(index: number, isPrimary: boolean): Promise<void> {
    const existing = this.workerInitPromises[index];
    if (existing) return existing;

    if (!this.modelBytes) {
      return Promise.reject(new Error('DPDFNet-8 model bytes are not loaded.'));
    }

    const bytesCopy = new Uint8Array(this.modelBytes);

    const promise = new Promise<void>((resolve, reject) => {
      let settled = false;
      const settleResolve = () => {
        if (settled) return;
        settled = true;
        resolve();
      };
      const settleReject = (err: Error) => {
        if (settled) return;
        settled = true;
        reject(err);
      };

      try {
        const worker = new Worker(new URL('./dpdfnet.worker.ts', import.meta.url), {
          type: 'module',
        });
        this.workers[index] = worker;
        this.workerReady[index] = false;

        worker.onmessage = (event: MessageEvent<DpdfWorkerResponse>) => {
          if (this.disposed) return;
          const msg = event.data;

          switch (msg.type) {
            case 'status': {
              if (isPrimary) {
                this.setStatus(msg.status);
              }
              if (msg.status.phase === 'ready') {
                this.workerReady[index] = true;
                settleResolve();
              } else if (msg.status.phase === 'error') {
                settleReject(new Error(msg.status.error || 'DPDFNet-8 worker init failed.'));
              }
              break;
            }
            case 'progress': {
              this.jobHandlers.get(msg.id)?.onProgress?.(msg.progress);
              break;
            }
            case 'result': {
              const handler = this.jobHandlers.get(msg.id);
              if (handler) {
                this.jobHandlers.delete(msg.id);
                this.activeJobIds.delete(msg.id);
                handler.onResult?.(msg);
              }
              break;
            }
            case 'segment-result': {
              const handler = this.jobHandlers.get(msg.id);
              if (handler) {
                this.jobHandlers.delete(msg.id);
                this.activeJobIds.delete(msg.id);
                handler.onSegmentResult?.(msg);
              }
              break;
            }
            case 'opfs-segment-done': {
              const handler = this.jobHandlers.get(msg.id);
              if (handler) {
                this.jobHandlers.delete(msg.id);
                this.activeJobIds.delete(msg.id);
                handler.onOpfsSegmentDone?.(msg);
              }
              break;
            }
            case 'error': {
              this.handleWorkerErrorMsg(msg);
              break;
            }
          }
        };

        worker.onerror = (event: ErrorEvent) => {
          const error = event.message || 'DPDFNet-8 worker failed.';
          const errObj = new Error(error);
          if (isPrimary) {
            this.setStatus({ phase: 'error', error });
          }
          for (const [jobId, handler] of this.jobHandlers.entries()) {
            if (handler.workerIndex === index) {
              this.jobHandlers.delete(jobId);
              this.activeJobIds.delete(jobId);
              handler.onError(errObj);
            }
          }
          settleReject(errObj);
        };

        worker.postMessage(
          { type: 'init', modelBytes: bytesCopy } satisfies DpdfWorkerRequest,
          [bytesCopy.buffer],
        );
      } catch (err) {
        const errObj = err instanceof Error ? err : new Error(String(err));
        if (isPrimary) {
          this.setStatus({ phase: 'error', error: errObj.message });
        }
        settleReject(errObj);
      }
    });

    this.workerInitPromises[index] = promise;
    return promise;
  }

  private handleWorkerErrorMsg(msg: WorkerErrorMsg): void {
    const handler = this.jobHandlers.get(msg.id);
    if (!handler) return;
    this.jobHandlers.delete(msg.id);
    this.activeJobIds.delete(msg.id);
    if (msg.aborted) {
      handler.onError(new DOMException('Cancelled', 'AbortError'));
    } else {
      handler.onError(new Error(msg.error));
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
    this.initPromise = (async () => {
      if (typeof Worker === 'undefined') {
        const errStatus: EngineStatus = {
          phase: 'error',
          error: 'Web Workers are not supported in this browser.',
        };
        this.setStatus(errStatus);
        return errStatus;
      }

      try {
        this.setStatus({ phase: 'checking' });
        this.setStatus({ phase: 'downloading', progress: 0, loadedBytes: 0, totalBytes: 0 });
        this.modelBytes = await this.fetchModelBytes();
        if (this.disposed) {
          return this.status;
        }
        await this.spawnAndInitWorker(0, true);
        return this.status;
      } catch (err) {
        const errStatus: EngineStatus = {
          phase: 'error',
          error: err instanceof Error ? err.message : String(err),
        };
        this.setStatus(errStatus);
        return errStatus;
      }
    })();

    try {
      return await this.initPromise;
    } finally {
      this.initPromise = null;
    }
  }

  private async ensurePoolWorkers(count: number): Promise<void> {
    const needed = Math.min(this.maxWorkers, Math.max(1, count));
    const initTasks: Promise<void>[] = [];
    for (let i = 1; i < needed; i++) {
      if (!this.workerReady[i]) {
        initTasks.push(this.spawnAndInitWorker(i, false));
      }
    }
    if (initTasks.length > 0) {
      await Promise.all(initTasks);
    }
  }

  async isolate(
    samples: Float32Array,
    mode: 'standard' | 'compact' = 'standard',
    onProgress?: (p: ProcessProgress) => void,
  ): Promise<IsolationResult> {
    if (this.status.phase !== 'ready' || !this.workers[0]) {
      throw new Error('DPDFNet-8 engine is not ready.');
    }
    if (this.isRunning) {
      throw new Error('Another isolation job is already in progress.');
    }

    this.isRunning = true;
    try {
      const segments = computeParallelSegments(samples.length, this.maxWorkers);

      if (segments.length === 1) {
        const id = this.nextJobId++;
        const worker = this.workers[0];
        const cloned = new Float32Array(samples);

        return await new Promise<IsolationResult>((resolve, reject) => {
          this.activeJobIds.add(id);
          this.jobHandlers.set(id, {
            workerIndex: 0,
            onProgress,
            onResult: (msg) => {
              resolve({
                mode: msg.mode,
                quality: msg.quality,
                totalSamples: msg.totalSamples,
                voice: msg.voice,
                background: msg.background,
                voicePeaks: msg.voicePeaks,
                backgroundPeaks: msg.backgroundPeaks,
                opfsSessionId: msg.opfsSessionId,
                elapsedSeconds: msg.elapsedSeconds,
                windowsProcessed: msg.windowsProcessed,
              });
            },
            onError: reject,
          });
          worker.postMessage(
            { type: 'process', id, mode, samples: cloned } satisfies DpdfWorkerRequest,
            [cloned.buffer],
          );
        });
      }

      const startedAt = performance.now();
      await this.ensurePoolWorkers(segments.length);

      const partProgress = segments.map(() => ({ windowIndex: 0, totalWindows: 0 }));
      const reportAggregatedProgress = () => {
        if (!onProgress) return;
        let sumWin = 0;
        let sumTotal = 0;
        for (const p of partProgress) {
          sumWin += p.windowIndex;
          sumTotal += p.totalWindows;
        }
        onProgress({
          windowIndex: sumWin,
          totalWindows: sumTotal,
          fraction: sumTotal > 0 ? Math.min(1, sumWin / sumTotal) : 1,
        });
      };

      const partPromises = segments.map((seg, k) => {
        const id = this.nextJobId++;
        const worker = this.workers[k];
        const slice = samples.slice(seg.readStart, seg.readEnd);
        const keepLength = seg.readEnd - seg.readStart - seg.discardPrefix;

        return new Promise<WorkerSegmentResultMsg>((resolve, reject) => {
          this.activeJobIds.add(id);
          this.jobHandlers.set(id, {
            workerIndex: k,
            onProgress: (p) => {
              partProgress[k] = { windowIndex: p.windowIndex, totalWindows: p.totalWindows };
              reportAggregatedProgress();
            },
            onSegmentResult: resolve,
            onError: reject,
          });
          worker.postMessage(
            {
              type: 'process-segment',
              id,
              samples: slice,
              discardPrefix: seg.discardPrefix,
              keepLength,
            } satisfies DpdfWorkerRequest,
            [slice.buffer],
          );
        });
      });

      const results = await Promise.all(partPromises);
      const voice = stitchParallelSegments(
        results.map((r, k) => ({
          samples: r.voice,
          segStart: segments[k].segStart,
          segEnd: segments[k].segEnd,
          xfadeOutSamples: segments[k].xfadeOutSamples,
        })),
        samples.length,
      );

      let totalFrames = 0;
      for (const r of results) {
        totalFrames += r.framesProcessed;
      }

      const voicePeaks = computePeaks(voice, 240);
      let background: Float32Array | null = null;
      let backgroundPeaks: Float32Array;

      if (mode === 'compact') {
        backgroundPeaks = computeResidualPeaks(samples, voice, 240);
      } else {
        background = new Float32Array(samples.length);
        for (let i = 0; i < samples.length; i++) {
          background[i] = samples[i] - voice[i];
        }
        backgroundPeaks = computePeaks(background, 240);
      }

      return {
        mode,
        quality: 'fast',
        totalSamples: samples.length,
        voice,
        background,
        voicePeaks,
        backgroundPeaks,
        elapsedSeconds: (performance.now() - startedAt) / 1000,
        windowsProcessed: totalFrames,
      };
    } finally {
      this.isRunning = false;
    }
  }

  async isolateOpfs(
    sessionId: string,
    totalSamples: number,
    sampleRate: number,
    onProgress?: (p: ProcessProgress) => void,
  ): Promise<IsolationResult> {
    if (this.status.phase !== 'ready' || !this.workers[0]) {
      throw new Error('DPDFNet-8 engine is not ready.');
    }
    if (this.isRunning) {
      throw new Error('Another isolation job is already in progress.');
    }

    this.isRunning = true;
    try {
      const startedAt = performance.now();
      const segments = computeParallelSegments(totalSamples, this.maxWorkers);

      if (segments.length > 1) {
        await this.ensurePoolWorkers(segments.length);
      }

      const partProgress = segments.map(() => ({ windowIndex: 0, totalWindows: 0 }));
      const reportAggregatedProgress = () => {
        if (!onProgress) return;
        let sumWin = 0;
        let sumTotal = 0;
        for (const p of partProgress) {
          sumWin += p.windowIndex;
          sumTotal += p.totalWindows;
        }
        const rawFraction = sumTotal > 0 ? Math.min(1, sumWin / sumTotal) : 1;
        onProgress({
          windowIndex: sumWin,
          totalWindows: sumTotal,
          fraction: 0.92 * rawFraction,
        });
      };

      const partPromises = segments.map((seg, k) => {
        const id = this.nextJobId++;
        const worker = this.workers[k];
        const keepLength = seg.readEnd - seg.readStart - seg.discardPrefix;

        return new Promise<WorkerOpfsSegmentDoneMsg>((resolve, reject) => {
          this.activeJobIds.add(id);
          this.jobHandlers.set(id, {
            workerIndex: k,
            onProgress: (p) => {
              partProgress[k] = { windowIndex: p.windowIndex, totalWindows: p.totalWindows };
              reportAggregatedProgress();
            },
            onOpfsSegmentDone: resolve,
            onError: reject,
          });
          worker.postMessage({
            type: 'process-segment-opfs',
            id,
            sessionId,
            partIndex: seg.partIndex,
            readStart: seg.readStart,
            readEnd: seg.readEnd,
            discardPrefix: seg.discardPrefix,
            keepLength,
          } satisfies DpdfWorkerRequest);
        });
      });

      const doneParts = await Promise.all(partPromises);
      let totalFrames = 0;
      for (const p of doneParts) {
        totalFrames += p.framesProcessed;
      }

      const { voicePeaks, backgroundPeaks, voicePeak } = await mergeOpfsPartFiles(
        sessionId,
        segments,
        totalSamples,
        240,
      );

      const wavFile = await writeOpfsWavFromPcm(
        sessionId,
        'voice.f32',
        'voice.wav',
        totalSamples,
        sampleRate,
        voicePeak,
      );
      const voiceWavUrl = URL.createObjectURL(wavFile);

      onProgress?.({
        windowIndex: totalFrames,
        totalWindows: totalFrames,
        fraction: 1,
      });

      return {
        mode: 'streaming',
        quality: 'fast',
        totalSamples,
        voice: null,
        background: null,
        voicePeaks,
        backgroundPeaks,
        opfsSessionId: sessionId,
        voiceWavUrl,
        elapsedSeconds: (performance.now() - startedAt) / 1000,
        windowsProcessed: totalFrames,
      };
    } finally {
      this.isRunning = false;
    }
  }

  cancel(): void {
    for (const id of this.activeJobIds) {
      const handler = this.jobHandlers.get(id);
      const worker = handler ? this.workers[handler.workerIndex] : undefined;
      worker?.postMessage({ type: 'cancel', id } satisfies DpdfWorkerRequest);
    }
  }

  dispose(): void {
    this.disposed = true;
    this.cancel();

    for (const [id, handler] of this.jobHandlers.entries()) {
      this.jobHandlers.delete(id);
      this.activeJobIds.delete(id);
      handler.onError(new DOMException('Cancelled', 'AbortError'));
    }

    for (const worker of this.workers) {
      if (worker) {
        worker.postMessage({ type: 'dispose' } satisfies DpdfWorkerRequest);
        worker.terminate();
      }
    }

    this.workers = [];
    this.workerReady = [];
    this.workerInitPromises = [];
    this.modelBytes = null;
    this.isRunning = false;

    this.setStatus({ phase: 'idle' });
  }
}
