export type ThemeMode = 'dark' | 'light';
export type StemKind = 'original' | 'voice' | 'background';
export type ProcessingMode = 'standard' | 'compact' | 'streaming';
export type QualityMode = 'fast' | 'studio';

export interface DecodeProgress {
  fraction: number;
  label: string;
}

export type EnginePhase =
  | 'idle'
  | 'checking'
  | 'downloading'
  | 'compiling'
  | 'ready'
  | 'error';

export interface EngineStatus {
  phase: EnginePhase;
  backend?: 'wasm-simd' | 'webgpu-f16' | 'webgpu-f32';
  progress?: number; // 0..1 during download
  loadedBytes?: number;
  totalBytes?: number;
  cached?: boolean;
  error?: string;
}

export interface MediaAsset {
  file: File;
  name: string;
  baseName: string;
  isVideo: boolean;
  mimeType: string;
  objectUrl: string;
  sampleRate: number; // 48000
  duration: number;
  totalSamples: number;
  mode: ProcessingMode;
  samples: Float32Array | null; // Float32Array for standard/compact, null for streaming (OPFS)
  opfsSessionId?: string;
  peaks: Float32Array;   // 0..1 downsampled waveform envelope
}

export interface IsolationResult {
  mode: ProcessingMode;
  quality?: QualityMode;
  totalSamples: number;
  voice: Float32Array | null;
  background: Float32Array | null;
  voicePeaks: Float32Array;
  backgroundPeaks: Float32Array;
  opfsSessionId?: string;
  voiceWavUrl?: string;
  backgroundWavUrl?: string;
  elapsedSeconds: number;
  windowsProcessed: number;
}

export interface ProcessProgress {
  windowIndex: number;
  totalWindows: number;
  fraction: number; // 0..1
}

export interface RemuxResult {
  blob: Blob;
  extension: 'mp4' | 'webm';
  mimeType: string;
}
