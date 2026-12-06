import { ALL_FORMATS, AudioBufferSink, BlobSource, Input } from 'mediabunny';
import type { DecodeProgress, MediaAsset, ProcessingMode } from '../types';
import { createOpfsSession, deleteOpfsSession, isOpfsAvailable } from './opfs-store';

export const TARGET_SR = 48000;
export const STANDARD_MAX_SECONDS = 600;
export const COMPACT_MAX_SECONDS = 1800;

const VIDEO_EXT_RE = /\.(mp4|mov|webm|mkv|m4v|ogv)$/i;
const PEAKS_BINS = 240;
const OPFS_INPUT_PCM_FILENAME = 'input.f32';
const OPFS_WRITE_CHUNK_SAMPLES = 262144; // 1 MiB of Float32 mono PCM
const STAGING_SAMPLES = 1048576; // 4 MiB of Float32 mono PCM

export function selectProcessingMode(
  durationSeconds: number,
  opfsAvailable: boolean
): ProcessingMode {
  if (durationSeconds <= STANDARD_MAX_SECONDS) {
    return 'standard';
  }
  if (durationSeconds <= COMPACT_MAX_SECONDS) {
    return 'compact';
  }
  return opfsAvailable ? 'streaming' : 'compact';
}

export function computeBackgroundStem(input: Float32Array, voice: Float32Array): Float32Array {
  const out = new Float32Array(input.length);
  const len = Math.min(input.length, voice.length);
  for (let i = 0; i < len; i++) {
    out[i] = input[i] - voice[i];
  }
  for (let i = len; i < input.length; i++) {
    out[i] = input[i];
  }
  return out;
}

export function isVideoFile(file: File): boolean {
  return file.type.startsWith('video/') || VIDEO_EXT_RE.test(file.name);
}

export function stripExtension(name: string): string {
  const dot = name.lastIndexOf('.');
  return dot > 0 ? name.slice(0, dot) : name;
}

export function computeWaveformPeaks(samples: Float32Array, bins = PEAKS_BINS): Float32Array {
  if (bins <= 0) {
    return new Float32Array(0);
  }
  const peaks = new Float32Array(bins);
  const len = samples.length;
  if (len === 0) {
    return peaks;
  }

  let globalMax = 0;
  for (let i = 0; i < bins; i++) {
    const start = Math.floor((i * len) / bins);
    const end = Math.max(start + 1, Math.floor(((i + 1) * len) / bins));
    let binMax = 0;
    for (let j = start; j < end && j < len; j++) {
      const abs = Math.abs(samples[j]);
      if (abs > binMax) {
        binMax = abs;
      }
    }
    peaks[i] = binMax;
    if (binMax > globalMax) {
      globalMax = binMax;
    }
  }

  if (globalMax > 0) {
    const inv = 1 / globalMax;
    for (let i = 0; i < bins; i++) {
      peaks[i] *= inv;
    }
  }

  return peaks;
}

export async function probeDurationSeconds(file: File): Promise<number | null> {
  const input = new Input({
    formats: ALL_FORMATS,
    source: new BlobSource(file),
  });

  try {
    const duration = await input.computeDuration();
    if (Number.isFinite(duration) && duration > 0) {
      return duration;
    }
  } catch {
    // Fall back to HTMLMediaElement metadata probe below.
  } finally {
    input.dispose();
  }

  if (typeof document === 'undefined') {
    return null;
  }

  return new Promise<number | null>((resolve) => {
    const el = document.createElement(isVideoFile(file) ? 'video' : 'audio');
    const url = URL.createObjectURL(file);
    let settled = false;

    const cleanup = () => {
      el.removeEventListener('loadedmetadata', onLoaded);
      el.removeEventListener('error', onError);
      clearTimeout(timer);
      el.removeAttribute('src');
      el.load();
      URL.revokeObjectURL(url);
    };

    const finish = (value: number | null) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve(value);
    };

    const onLoaded = () => {
      finish(Number.isFinite(el.duration) && el.duration > 0 ? el.duration : null);
    };

    const onError = () => finish(null);
    const timer = setTimeout(() => finish(null), 5000);

    el.preload = 'metadata';
    el.addEventListener('loadedmetadata', onLoaded);
    el.addEventListener('error', onError);
    el.src = url;
  });
}

function downmixInto(buffer: AudioBuffer, target: Float32Array, offset: number): void {
  const { numberOfChannels, length } = buffer;
  if (length === 0) return;
  if (numberOfChannels === 1) {
    target.set(buffer.getChannelData(0), offset);
    return;
  }
  const invChannels = 1 / numberOfChannels;
  const ch0 = buffer.getChannelData(0);
  for (let i = 0; i < length; i++) {
    target[offset + i] = ch0[i] * invChannels;
  }
  for (let ch = 1; ch < numberOfChannels; ch++) {
    const data = buffer.getChannelData(ch);
    for (let i = 0; i < length; i++) {
      target[offset + i] += data[i] * invChannels;
    }
  }
}

function downmixToMono(buffer: AudioBuffer): Float32Array {
  const { numberOfChannels, length } = buffer;
  if (numberOfChannels === 1) {
    return new Float32Array(buffer.getChannelData(0));
  }
  const mono = new Float32Array(length);
  const invChannels = 1 / numberOfChannels;
  for (let ch = 0; ch < numberOfChannels; ch++) {
    const data = buffer.getChannelData(ch);
    for (let i = 0; i < length; i++) {
      mono[i] += data[i] * invChannels;
    }
  }
  return mono;
}

async function resampleMono(
  samples: Float32Array,
  sourceRate: number,
  targetRate: number
): Promise<Float32Array> {
  if (sourceRate === targetRate || samples.length === 0) {
    return samples;
  }
  const targetLength = Math.max(1, Math.round((samples.length * targetRate) / sourceRate));
  const ctx = new OfflineAudioContext(1, targetLength, targetRate);
  const srcBuffer = ctx.createBuffer(1, samples.length, sourceRate);
  srcBuffer.copyToChannel(new Float32Array(samples), 0);

  const source = ctx.createBufferSource();
  source.buffer = srcBuffer;
  source.connect(ctx.destination);
  source.start(0);

  const rendered = await ctx.startRendering();
  return new Float32Array(rendered.getChannelData(0));
}

async function decodeWithMediabunny(file: File): Promise<{ samples: Float32Array; sampleRate: number }> {
  const input = new Input({
    formats: ALL_FORMATS,
    source: new BlobSource(file),
  });

  try {
    const audioTrack = await input.getPrimaryAudioTrack();
    if (!audioTrack) {
      throw new Error('No audio track found in media file.');
    }

    const sink = new AudioBufferSink(audioTrack);
    const chunks: Float32Array[] = [];
    let totalLength = 0;
    let sourceSampleRate = TARGET_SR;

    for await (const wrapped of sink.buffers()) {
      const buf = wrapped.buffer;
      sourceSampleRate = buf.sampleRate;
      const mono = downmixToMono(buf);
      if (mono.length > 0) {
        chunks.push(mono);
        totalLength += mono.length;
      }
    }

    if (totalLength === 0) {
      throw new Error('Decoded audio track is empty.');
    }

    const merged = new Float32Array(totalLength);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }

    return { samples: merged, sampleRate: sourceSampleRate };
  } finally {
    input.dispose();
  }
}

function asByteSlice(samples: Float32Array): BufferSource {
  return new Uint8Array(samples.buffer, samples.byteOffset, samples.byteLength) as BufferSource;
}

async function streamDecodeToOpfs(
  file: File,
  estimatedDuration: number,
  onProgress?: (p: DecodeProgress) => void
): Promise<{ sessionId: string; totalSamples: number; peaks: Float32Array }> {
  const { sessionId, dir } = await createOpfsSession();
  const input = new Input({
    formats: ALL_FORMATS,
    source: new BlobSource(file),
  });

  const handle = await dir.getFileHandle(OPFS_INPUT_PCM_FILENAME, { create: true });
  const writable = await handle.createWritable();
  let writableClosed = false;

  try {
    const audioTrack = await input.getPrimaryAudioTrack();
    if (!audioTrack) {
      throw new Error('No audio track found in media file.');
    }

    const sink = new AudioBufferSink(audioTrack);
    const estimatedSamples = Math.max(1, Math.round(estimatedDuration * TARGET_SR));
    const peaks = new Float32Array(PEAKS_BINS);
    const staging = new Float32Array(STAGING_SAMPLES);
    let stagingLen = 0;
    let lastProgressAt = 0;
    let globalMax = 0;
    let totalSamples = 0;

    const updatePeaks = (samples: Float32Array, baseOffset: number) => {
      for (let i = 0; i < samples.length; i++) {
        const globalIdx = baseOffset + i;
        const bin = Math.min(
          PEAKS_BINS - 1,
          Math.floor((globalIdx * PEAKS_BINS) / estimatedSamples)
        );
        const abs = Math.abs(samples[i]);
        if (abs > peaks[bin]) {
          peaks[bin] = abs;
        }
        if (abs > globalMax) {
          globalMax = abs;
        }
      }
    };

    const flushStaging = async () => {
      if (stagingLen === 0) return;
      const chunk = staging.subarray(0, stagingLen);
      await writable.write(asByteSlice(chunk));
      updatePeaks(chunk, totalSamples);
      totalSamples += stagingLen;
      stagingLen = 0;
    };

    const appendToStaging = async (samples: Float32Array) => {
      let offset = 0;
      while (offset < samples.length) {
        if (stagingLen === STAGING_SAMPLES) {
          await flushStaging();
        }
        const take = Math.min(STAGING_SAMPLES - stagingLen, samples.length - offset);
        staging.set(samples.subarray(offset, offset + take), stagingLen);
        stagingLen += take;
        offset += take;
      }
    };

    for await (const wrapped of sink.buffers()) {
      const buf = wrapped.buffer;
      if (buf.length === 0) continue;

      if (buf.sampleRate === TARGET_SR) {
        if (stagingLen + buf.length > STAGING_SAMPLES) {
          await flushStaging();
        }
        if (buf.length > STAGING_SAMPLES) {
          const mono = downmixToMono(buf);
          for (let offset = 0; offset < mono.length; offset += STAGING_SAMPLES) {
            const slice = mono.subarray(offset, Math.min(mono.length, offset + STAGING_SAMPLES));
            await writable.write(asByteSlice(slice));
            updatePeaks(slice, totalSamples);
            totalSamples += slice.length;
          }
        } else {
          downmixInto(buf, staging, stagingLen);
          stagingLen += buf.length;
        }
      } else {
        const mono = downmixToMono(buf);
        const resampled = await resampleMono(mono, buf.sampleRate, TARGET_SR);
        if (resampled.length === 0) continue;
        await appendToStaging(resampled);
      }

      const now = performance.now();
      if (now - lastProgressAt >= 120) {
        lastProgressAt = now;
        const fraction = Math.min(0.99, (totalSamples + stagingLen) / estimatedSamples);
        onProgress?.({
          fraction,
          label: 'Reading file…',
        });
      }
    }

    await flushStaging();

    if (totalSamples === 0) {
      throw new Error('Decoded audio track is empty.');
    }

    if (globalMax > 0) {
      const inv = 1 / globalMax;
      for (let i = 0; i < PEAKS_BINS; i++) {
        peaks[i] *= inv;
      }
    }

    onProgress?.({ fraction: 1, label: 'Reading file…' });

    await writable.close();
    writableClosed = true;

    return { sessionId, totalSamples, peaks };
  } catch (err) {
    if (!writableClosed) {
      await writable.abort().catch(() => {});
    }
    await deleteOpfsSession(sessionId).catch(() => {});
    throw err;
  } finally {
    input.dispose();
  }
}

async function flushSamplesToOpfs(samples: Float32Array): Promise<string> {
  const { sessionId, dir } = await createOpfsSession();
  const handle = await dir.getFileHandle(OPFS_INPUT_PCM_FILENAME, { create: true });
  const writable = await handle.createWritable();
  let writableClosed = false;

  try {
    for (let offset = 0; offset < samples.length; offset += OPFS_WRITE_CHUNK_SAMPLES) {
      const end = Math.min(samples.length, offset + OPFS_WRITE_CHUNK_SAMPLES);
      await writable.write(asByteSlice(samples.subarray(offset, end)));
    }
    await writable.close();
    writableClosed = true;
    return sessionId;
  } catch (err) {
    if (!writableClosed) {
      await writable.abort().catch(() => {});
    }
    await deleteOpfsSession(sessionId).catch(() => {});
    throw err;
  }
}

function buildMediaAsset(
  file: File,
  duration: number,
  totalSamples: number,
  mode: ProcessingMode,
  samples: Float32Array | null,
  peaks: Float32Array,
  opfsSessionId?: string
): MediaAsset {
  const isVideo = isVideoFile(file);
  return {
    file,
    name: file.name,
    baseName: stripExtension(file.name),
    isVideo,
    mimeType: file.type || (isVideo ? 'video/mp4' : 'audio/wav'),
    objectUrl: URL.createObjectURL(file),
    sampleRate: TARGET_SR,
    duration,
    totalSamples,
    mode,
    samples,
    opfsSessionId,
    peaks,
  };
}

export async function decodeMediaFile(
  file: File,
  onProgress?: (p: DecodeProgress) => void
): Promise<MediaAsset> {
  const opfsAvailable = isOpfsAvailable();
  onProgress?.({ fraction: 0, label: 'Probing media…' });

  const probedDuration = await probeDurationSeconds(file);
  if (
    probedDuration != null &&
    selectProcessingMode(probedDuration, opfsAvailable) === 'streaming'
  ) {
    const streamed = await streamDecodeToOpfs(file, probedDuration, onProgress);
    const duration = streamed.totalSamples / TARGET_SR;
    onProgress?.({ fraction: 1, label: 'Ready' });
    return buildMediaAsset(
      file,
      duration,
      streamed.totalSamples,
      'streaming',
      null,
      streamed.peaks,
      streamed.sessionId
    );
  }

  onProgress?.({ fraction: 0.1, label: 'Decoding audio…' });
  let samples: Float32Array;
  let sourceRate = TARGET_SR;

  try {
    const arrayBuffer = await file.arrayBuffer();
    const ctx = new OfflineAudioContext(1, 1, TARGET_SR);
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    sourceRate = decoded.sampleRate;
    samples = downmixToMono(decoded);
  } catch {
    const fallback = await decodeWithMediabunny(file);
    sourceRate = fallback.sampleRate;
    samples = fallback.samples;
  }

  if (samples.length === 0) {
    throw new Error('Audio stream contains no samples.');
  }

  if (sourceRate !== TARGET_SR) {
    onProgress?.({ fraction: 0.75, label: 'Resampling to 48 kHz…' });
    samples = await resampleMono(samples, sourceRate, TARGET_SR);
  }

  const duration = samples.length / TARGET_SR;
  const actualMode = selectProcessingMode(duration, opfsAvailable);
  const peaks = computeWaveformPeaks(samples);

  if (actualMode === 'streaming') {
    onProgress?.({ fraction: 0.9, label: 'Buffering to OPFS…' });
    const sessionId = await flushSamplesToOpfs(samples);
    onProgress?.({ fraction: 1, label: 'Ready' });
    return buildMediaAsset(
      file,
      duration,
      samples.length,
      'streaming',
      null,
      peaks,
      sessionId
    );
  }

  onProgress?.({ fraction: 1, label: 'Ready' });
  return buildMediaAsset(file, duration, samples.length, actualMode, samples, peaks);
}
