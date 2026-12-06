function writeWavHeader(
  view: DataView,
  audioFormat: 1 | 3,
  sampleRate: number,
  bitsPerSample: 16 | 32,
  dataBytes: number
): void {
  const numChannels = 1;
  const blockAlign = (numChannels * bitsPerSample) / 8;
  const byteRate = sampleRate * blockAlign;

  // RIFF chunk descriptor
  view.setUint32(0, 0x52494646, false); // "RIFF"
  view.setUint32(4, 36 + dataBytes, true);
  view.setUint32(8, 0x57415645, false); // "WAVE"

  // fmt sub-chunk
  view.setUint32(12, 0x666d7420, false); // "fmt "
  view.setUint32(16, 16, true); // Subchunk1Size = 16 for PCM/IEEE float
  view.setUint16(20, audioFormat, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);

  // data sub-chunk
  view.setUint32(36, 0x64617461, false); // "data"
  view.setUint32(40, dataBytes, true);
}

export function encodeWav16(samples: Float32Array, sampleRate = 48000): Blob {
  const dataBytes = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  writeWavHeader(view, 1, sampleRate, 16, dataBytes);

  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const abs = Math.abs(samples[i]);
    if (abs > peak) {
      peak = abs;
    }
  }
  const scale = peak > 1 ? 1 / peak : 1;

  for (let i = 0; i < samples.length; i++) {
    let s = samples[i] * scale;
    if (s > 1) s = 1;
    else if (s < -1) s = -1;
    else if (!Number.isFinite(s)) s = 0;

    const int16 = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
    view.setInt16(44 + i * 2, int16, true);
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

export function encodeWavFloat32(samples: Float32Array, sampleRate = 48000): Blob {
  const dataBytes = samples.length * 4;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  writeWavHeader(view, 3, sampleRate, 32, dataBytes);

  for (let i = 0; i < samples.length; i++) {
    view.setFloat32(44 + i * 4, samples[i], true);
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

export function mixVoiceWithOriginal(
  voice: Float32Array,
  original: Float32Array,
  strength: number,
): Float32Array {
  const s = Math.max(0, Math.min(1, Number.isFinite(strength) ? strength : 1));
  if (s >= 0.999) return voice;
  if (s <= 0.001) return original;
  const len = Math.min(voice.length, original.length);
  const out = new Float32Array(len);
  const bgGain = 1 - s;
  for (let i = 0; i < len; i++) {
    out[i] = s * voice[i] + bgGain * original[i];
  }
  return out;
}

export function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
