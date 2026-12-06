import type { ModelManifest } from './webgpu-engine';

export const MODEL_BASE =
  'https://huggingface.co/mrfakename/voice-isolator-wgsl/resolve/1f1415ffe6d7070bdcd61ac9f353285bfa1f2bc4/voice_isolator_offline.f16';

export async function fetchCachedBytes(
  url: string,
  onProgress?: (loaded: number, total: number) => void,
): Promise<{ bytes: Uint8Array; cached: boolean }> {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) {
    throw new Error(`Failed to fetch model asset (${res.status} ${res.statusText}): ${url}`);
  }

  const headerLen = Number(res.headers.get('content-length')) || 0;
  let bytes: Uint8Array;

  if (res.body) {
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;

    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        chunks.push(value);
        loaded += value.byteLength;
        onProgress?.(loaded, headerLen > 0 ? headerLen : loaded);
      }
    }

    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
    onProgress?.(loaded, headerLen > 0 ? headerLen : loaded);
  } else {
    const buf = await res.arrayBuffer();
    bytes = new Uint8Array(buf);
    onProgress?.(bytes.byteLength, bytes.byteLength);
  }

  return { bytes, cached: false };
}

export async function loadModelAssets(
  onProgress?: (loaded: number, total: number) => void,
): Promise<{ manifest: ModelManifest; weights: ArrayBuffer; cached: boolean }> {
  const manifestRes = await fetchCachedBytes(`${MODEL_BASE}.json`);
  const manifest = JSON.parse(new TextDecoder().decode(manifestRes.bytes)) as ModelManifest;

  const weightsRes = await fetchCachedBytes(`${MODEL_BASE}.bin`, onProgress);
  const weights =
    weightsRes.bytes.byteOffset === 0 && weightsRes.bytes.byteLength === weightsRes.bytes.buffer.byteLength
      ? (weightsRes.bytes.buffer as ArrayBuffer)
      : weightsRes.bytes.slice().buffer;

  return {
    manifest,
    weights,
    cached: manifestRes.cached && weightsRes.cached,
  };
}
