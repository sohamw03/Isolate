import {
  ALL_FORMATS,
  AudioBufferSource,
  BlobSource,
  BufferTarget,
  Conversion,
  Input,
  Mp4OutputFormat,
  Output,
  QUALITY_HIGH,
  StreamTarget,
  type StreamTargetChunk,
  WebMOutputFormat,
  getFirstEncodableAudioCodec,
} from 'mediabunny';
import type { RemuxResult } from '../types';
import { getOpfsSessionDir, readOpfsPcmSlice } from './opfs-store';

export function canRemuxVideo(): boolean {
  return typeof AudioEncoder !== 'undefined';
}

function createMonoAudioBuffer(samples: Float32Array, sampleRate: number): AudioBuffer {
  const copy = new Float32Array(samples);
  if (typeof AudioBuffer === 'function') {
    const buffer = new AudioBuffer({
      numberOfChannels: 1,
      length: copy.length,
      sampleRate,
    });
    buffer.copyToChannel(copy, 0);
    return buffer;
  }
  const ctx = new OfflineAudioContext(1, copy.length, sampleRate);
  const buffer = ctx.createBuffer(1, copy.length, sampleRate);
  buffer.copyToChannel(copy, 0);
  return buffer;
}

async function selectRemuxFormat(
  videoCodec: string | null,
  sampleRate: number
): Promise<{ extension: 'mp4' | 'webm'; audioCodec: 'aac' | 'opus' }> {
  const useWebMDirect = videoCodec === 'vp8' || videoCodec === 'vp9';
  let extension: 'mp4' | 'webm' = useWebMDirect ? 'webm' : 'mp4';
  let audioCodec: 'aac' | 'opus' = 'opus';

  if (!useWebMDirect) {
    const encodable = await getFirstEncodableAudioCodec(['aac', 'opus'], {
      numberOfChannels: 1,
      sampleRate,
      bitrate: QUALITY_HIGH,
    });
    if (encodable === 'aac' || encodable === 'opus') {
      audioCodec = encodable;
    } else {
      extension = 'webm';
      audioCodec = 'opus';
    }
  }

  return { extension, audioCodec };
}

export async function remuxVideoWithAudio(
  videoFile: File,
  monoSamples: Float32Array,
  sampleRate: number,
  onProgress?: (fraction: number) => void
): Promise<RemuxResult> {
  if (!canRemuxVideo()) {
    throw new Error('WebCodecs AudioEncoder is not available in this browser.');
  }
  if (monoSamples.length === 0) {
    throw new Error('Cannot remux empty audio.');
  }

  const input = new Input({
    formats: ALL_FORMATS,
    source: new BlobSource(videoFile),
  });

  try {
    const videoTrack = await input.getPrimaryVideoTrack();
    if (!videoTrack) {
      throw new Error('No video track found in file.');
    }
    const videoCodec = await videoTrack.getCodec();
    const { extension, audioCodec } = await selectRemuxFormat(videoCodec, sampleRate);

    const target = new BufferTarget();
    const format = extension === 'webm' ? new WebMOutputFormat() : new Mp4OutputFormat();
    const output = new Output({ format, target });

    const conversion = await Conversion.init({
      input,
      output,
      audio: { discard: true },
      composable: true,
    });

    if (!conversion.isValid) {
      throw new Error(
        `Video remuxing is not supported for this stream configuration (${videoCodec ?? 'unknown codec'}).`
      );
    }

    const audioSource = new AudioBufferSource({
      codec: audioCodec,
      bitrate: QUALITY_HIGH,
    });
    output.addAudioTrack(audioSource);

    if (onProgress) {
      conversion.onProgress = (progress: number) => {
        onProgress(Math.max(0, Math.min(1, progress)));
      };
    }

    await output.start();

    const sliceFrames = sampleRate * 10;
    for (let offset = 0; offset < monoSamples.length; offset += sliceFrames) {
      const end = Math.min(monoSamples.length, offset + sliceFrames);
      const slice = monoSamples.subarray(offset, end);
      const sliceBuffer = createMonoAudioBuffer(slice, sampleRate);
      await audioSource.add(sliceBuffer);
    }
    audioSource.close();

    await conversion.execute();
    const mimeType = await output.getMimeType();
    await output.finalize();

    const outBuffer = target.buffer;
    if (!outBuffer) {
      throw new Error('Remuxing produced an empty output buffer.');
    }

    return {
      blob: new Blob([outBuffer], { type: mimeType }),
      extension,
      mimeType,
    };
  } finally {
    input.dispose();
  }
}

export async function remuxVideoFromOpfs(
  videoFile: File,
  sessionId: string,
  pcmFilename: string,
  totalSamples: number,
  sampleRate: number,
  onProgress?: (fraction: number) => void,
  strength = 1,
): Promise<RemuxResult> {
  if (!canRemuxVideo()) {
    throw new Error('WebCodecs AudioEncoder is not available in this browser.');
  }
  if (totalSamples <= 0) {
    throw new Error('Cannot remux empty audio.');
  }

  const input = new Input({
    formats: ALL_FORMATS,
    source: new BlobSource(videoFile),
  });

  let writable: FileSystemWritableFileStream | null = null;
  let writableFinalized = false;

  try {
    const videoTrack = await input.getPrimaryVideoTrack();
    if (!videoTrack) {
      throw new Error('No video track found in file.');
    }
    const videoCodec = await videoTrack.getCodec();
    const { extension, audioCodec } = await selectRemuxFormat(videoCodec, sampleRate);

    const dir = await getOpfsSessionDir(sessionId);
    const outHandle = await dir.getFileHandle(`remux_out.${extension}`, { create: true });
    writable = await outHandle.createWritable();

    const activeWritable = writable;
    const stream = new WritableStream<StreamTargetChunk>({
      write: (chunk) =>
        activeWritable.write({
          type: 'write',
          data: chunk.data as BufferSource,
          position: chunk.position,
        }),
      close: () => activeWritable.close(),
      abort: (reason) => activeWritable.abort(reason),
    });

    const target = new StreamTarget(stream, { chunked: true });
    const format =
      extension === 'webm'
        ? new WebMOutputFormat()
        : new Mp4OutputFormat({ fastStart: false });
    const output = new Output({ format, target });

    const conversion = await Conversion.init({
      input,
      output,
      audio: { discard: true },
      composable: true,
    });

    if (!conversion.isValid) {
      throw new Error(
        `Video remuxing is not supported for this stream configuration (${videoCodec ?? 'unknown codec'}).`
      );
    }

    const audioSource = new AudioBufferSource({
      codec: audioCodec,
      bitrate: QUALITY_HIGH,
    });
    output.addAudioTrack(audioSource);

    if (onProgress) {
      conversion.onProgress = (progress: number) => {
        onProgress(Math.max(0, Math.min(1, progress)));
      };
    }

    await output.start();

    const sliceFrames = sampleRate * 10;
    const s = Math.max(0, Math.min(1, Number.isFinite(strength) ? strength : 1));
    const needsMix = s < 0.999;
    const bgGain = 1 - s;
    for (let offset = 0; offset < totalSamples; offset += sliceFrames) {
      const count = Math.min(sliceFrames, totalSamples - offset);
      const slice = await readOpfsPcmSlice(sessionId, pcmFilename, offset, count);
      if (slice.length === 0) break;
      if (needsMix) {
        const origSlice = await readOpfsPcmSlice(sessionId, 'input.f32', offset, slice.length);
        const mixLen = Math.min(slice.length, origSlice.length);
        for (let i = 0; i < mixLen; i++) {
          slice[i] = s * slice[i] + bgGain * origSlice[i];
        }
      }
      const sliceBuffer = createMonoAudioBuffer(slice, sampleRate);
      await audioSource.add(sliceBuffer);
    }
    audioSource.close();

    await conversion.execute();
    const mimeType = await output.getMimeType();
    await output.finalize();
    writableFinalized = true;

    const outFile = await outHandle.getFile();
    return {
      blob: outFile,
      extension,
      mimeType,
    };
  } catch (err) {
    if (writable && !writableFinalized) {
      await writable.abort().catch(() => {});
    }
    throw err;
  } finally {
    input.dispose();
  }
}
