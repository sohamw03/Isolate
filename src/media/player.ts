import type { StemKind } from '../types';

export interface PlayerState {
  playing: boolean;
  currentTime: number;
  duration: number;
  stem: StemKind;
}

type PlayerListener = (state: PlayerState) => void;

const STEMS: readonly StemKind[] = ['original', 'voice', 'background'];
const CROSSFADE_SECONDS = 0.015;
const VIDEO_DRIFT_THRESHOLD = 0.08;

export class StudioPlayer {
  private ctx: AudioContext | null = null;
  private buffers: Record<StemKind, AudioBuffer | null> = {
    original: null,
    voice: null,
    background: null,
  };
  private gains: Record<StemKind, GainNode | null> = {
    original: null,
    voice: null,
    background: null,
  };
  private sources: Record<StemKind, AudioBufferSourceNode | null> = {
    original: null,
    voice: null,
    background: null,
  };

  private streamingMode = false;
  private audioElements: Record<StemKind, HTMLAudioElement | null> = {
    original: null,
    voice: null,
    background: null,
  };
  private endedListeners: Record<StemKind, (() => void) | null> = {
    original: null,
    voice: null,
    background: null,
  };

  private activeStem: StemKind = 'original';
  private mixStrength = 1;
  private playing = false;
  private offset = 0;
  private playStartTime = 0;
  private duration = 0;
  private rafId: number | null = null;
  private video: HTMLVideoElement | null = null;
  private listeners = new Set<PlayerListener>();

  private getTargetGain(kind: StemKind): number {
    if (this.activeStem === 'original') {
      return kind === 'original' ? 1 : 0;
    }
    if (this.activeStem === 'background') {
      return kind === 'background' ? 1 : 0;
    }
    if (kind === 'voice') return this.mixStrength;
    if (kind === 'original') return 1 - this.mixStrength;
    return 0;
  }

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext();
      for (const kind of STEMS) {
        const gain = this.ctx.createGain();
        gain.gain.value = this.getTargetGain(kind);
        gain.connect(this.ctx.destination);
        this.gains[kind] = gain;
      }
    }
    return this.ctx;
  }

  private createBuffer(ctx: AudioContext, samples: Float32Array, sampleRate: number): AudioBuffer {
    const buffer = ctx.createBuffer(1, samples.length, sampleRate);
    buffer.copyToChannel(new Float32Array(samples), 0);
    return buffer;
  }

  loadStems(
    stems: { original: Float32Array; voice?: Float32Array; background?: Float32Array },
    sampleRate = 48000
  ): void {
    this.pause();
    this.teardownStreamingElements();
    this.streamingMode = false;

    const ctx = this.ensureContext();

    this.buffers.original =
      stems.original.length > 0 ? this.createBuffer(ctx, stems.original, sampleRate) : null;
    this.buffers.voice =
      stems.voice && stems.voice.length > 0
        ? this.createBuffer(ctx, stems.voice, sampleRate)
        : null;
    this.buffers.background =
      stems.background && stems.background.length > 0
        ? this.createBuffer(ctx, stems.background, sampleRate)
        : null;

    this.duration = stems.original.length / sampleRate;
    this.offset = 0;
    this.applyGainsImmediate();
    this.emit();
  }

  setStemBuffer(stem: StemKind, samples: Float32Array, sampleRate = 48000): void {
    if (this.streamingMode) {
      return;
    }
    const ctx = this.ensureContext();
    this.stopSingleSource(stem);

    this.buffers[stem] =
      samples.length > 0 ? this.createBuffer(ctx, samples, sampleRate) : null;

    if (this.playing && this.buffers[stem]) {
      const currentOffset = this.getCurrentTime();
      const gain = this.gains[stem];
      if (gain && currentOffset < this.duration) {
        const src = ctx.createBufferSource();
        src.buffer = this.buffers[stem];
        src.connect(gain);
        src.start(ctx.currentTime, currentOffset);
        this.sources[stem] = src;
      }
    }
  }

  loadStreamingUrls(
    urls: { original: string; voice?: string; background?: string },
    duration: number
  ): void {
    this.pause();
    this.stopSources();
    for (const kind of STEMS) {
      this.buffers[kind] = null;
    }
    this.teardownStreamingElements();

    this.streamingMode = true;
    this.duration = duration;
    this.offset = 0;

    for (const kind of STEMS) {
      const url = urls[kind];
      if (url) {
        this.audioElements[kind] = this.createStreamingAudioElement(kind, url);
      }
    }

    this.emit();
  }

  setStreamingStemUrl(stem: StemKind, url: string): void {
    if (!this.streamingMode) {
      return;
    }
    this.teardownStreamingElement(stem);
    const el = this.createStreamingAudioElement(stem, url);
    this.audioElements[stem] = el;
    el.currentTime = this.getCurrentTime();
    if (this.playing) {
      void el.play().catch(() => {});
    }
  }

  attachVideo(video: HTMLVideoElement | null): void {
    this.video = video;
    if (video) {
      video.muted = true;
      video.playsInline = true;
      video.currentTime = this.getCurrentTime();
    }
  }

  setStem(stem: StemKind): void {
    this.activeStem = stem;
    if (this.streamingMode) {
      for (const kind of STEMS) {
        const el = this.audioElements[kind];
        if (el) {
          el.volume = this.getTargetGain(kind);
        }
      }
    } else if (this.ctx) {
      const now = this.ctx.currentTime;
      for (const kind of STEMS) {
        const gainNode = this.gains[kind];
        if (!gainNode) continue;
        const param = gainNode.gain;
        param.cancelScheduledValues(now);
        param.setValueAtTime(param.value, now);
        param.linearRampToValueAtTime(this.getTargetGain(kind), now + CROSSFADE_SECONDS);
      }
    }
    this.emit();
  }

  setMixStrength(strength: number): void {
    const clamped = Math.max(0, Math.min(1, Number.isFinite(strength) ? strength : 1));
    this.mixStrength = clamped;
    if (this.streamingMode) {
      for (const kind of STEMS) {
        const el = this.audioElements[kind];
        if (el) {
          el.volume = this.getTargetGain(kind);
        }
      }
    } else if (this.ctx) {
      const now = this.ctx.currentTime;
      for (const kind of STEMS) {
        const gainNode = this.gains[kind];
        if (!gainNode) continue;
        const param = gainNode.gain;
        param.cancelScheduledValues(now);
        param.setValueAtTime(param.value, now);
        param.linearRampToValueAtTime(this.getTargetGain(kind), now + CROSSFADE_SECONDS);
      }
    }
  }

  async play(): Promise<void> {
    if (this.streamingMode) {
      if (this.playing || !this.audioElements.original) {
        return;
      }
      if (this.offset >= this.duration) {
        this.offset = 0;
      }
      this.playing = true;

      const playPromises: Promise<void>[] = [];
      for (const kind of STEMS) {
        const el = this.audioElements[kind];
        if (!el) continue;
        el.volume = this.getTargetGain(kind);
        el.currentTime = this.offset;
        playPromises.push(el.play().catch(() => {}));
      }
      await Promise.all(playPromises);

      if (this.video) {
        this.video.currentTime = this.offset;
        void this.video.play().catch(() => {});
      }

      this.startRaf();
      this.emit();
      return;
    }

    if (this.playing || !this.buffers.original) {
      return;
    }

    const ctx = this.ensureContext();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }

    if (this.offset >= this.duration) {
      this.offset = 0;
    }

    this.playing = true;
    this.startSources(ctx);

    if (this.video) {
      this.video.currentTime = this.offset;
      void this.video.play().catch(() => {});
    }

    this.startRaf();
    this.emit();
  }

  pause(): void {
    if (!this.playing) {
      return;
    }
    this.offset = this.getCurrentTime();
    this.playing = false;

    if (this.streamingMode) {
      this.pauseStreamingElements();
    } else {
      this.stopSources();
    }
    this.stopRaf();

    if (this.video && !this.video.paused) {
      this.video.pause();
    }
    this.emit();
  }

  async toggle(): Promise<void> {
    if (this.playing) {
      this.pause();
    } else {
      await this.play();
    }
  }

  seek(seconds: number): void {
    const clamped = Math.max(0, Math.min(this.duration, seconds));
    this.offset = clamped;

    if (this.streamingMode) {
      for (const kind of STEMS) {
        const el = this.audioElements[kind];
        if (el) {
          el.currentTime = clamped;
        }
      }
    } else if (this.playing && this.ctx) {
      this.stopSources();
      this.startSources(this.ctx);
    }

    if (this.video) {
      this.video.currentTime = clamped;
    }

    this.emit();
  }

  getCurrentTime(): number {
    if (this.streamingMode) {
      if (this.playing && this.audioElements.original) {
        return Math.max(0, Math.min(this.duration, this.audioElements.original.currentTime));
      }
      return this.offset;
    }

    if (this.playing && this.ctx) {
      const elapsed = this.ctx.currentTime - this.playStartTime;
      return Math.max(0, Math.min(this.duration, this.offset + elapsed));
    }
    return this.offset;
  }

  getDuration(): number {
    return this.duration;
  }

  isPlaying(): boolean {
    return this.playing;
  }

  subscribe(cb: PlayerListener): () => void {
    this.listeners.add(cb);
    cb(this.snapshot());
    return () => {
      this.listeners.delete(cb);
    };
  }

  dispose(): void {
    this.stopRaf();
    this.stopSources();
    this.teardownStreamingElements();
    this.streamingMode = false;
    this.playing = false;
    this.listeners.clear();
    this.video = null;
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }
    for (const kind of STEMS) {
      this.buffers[kind] = null;
      this.gains[kind] = null;
      this.sources[kind] = null;
    }
  }

  private createStreamingAudioElement(kind: StemKind, url: string): HTMLAudioElement {
    const el = new Audio(url);
    el.preload = 'auto';
    el.volume = this.getTargetGain(kind);

    if (kind === 'original') {
      const onEnded = () => {
        if (this.audioElements.original === el && this.playing) {
          this.playing = false;
          this.offset = 0;
          this.pauseStreamingElements();
          this.stopRaf();
          if (this.video && !this.video.paused) {
            this.video.pause();
          }
          this.emit();
        }
      };
      el.addEventListener('ended', onEnded);
      this.endedListeners[kind] = onEnded;
    }

    return el;
  }

  private pauseStreamingElements(): void {
    for (const kind of STEMS) {
      const el = this.audioElements[kind];
      if (el && !el.paused) {
        el.pause();
      }
    }
  }

  private teardownStreamingElement(kind: StemKind): void {
    const el = this.audioElements[kind];
    if (!el) return;

    const onEnded = this.endedListeners[kind];
    if (onEnded) {
      el.removeEventListener('ended', onEnded);
      this.endedListeners[kind] = null;
    }
    el.pause();
    el.removeAttribute('src');
    el.load();
    this.audioElements[kind] = null;
  }

  private teardownStreamingElements(): void {
    for (const kind of STEMS) {
      this.teardownStreamingElement(kind);
    }
  }

  private applyGainsImmediate(): void {
    const ctx = this.ctx;
    if (!ctx) return;
    const now = ctx.currentTime;
    for (const kind of STEMS) {
      const gainNode = this.gains[kind];
      if (!gainNode) continue;
      gainNode.gain.cancelScheduledValues(now);
      gainNode.gain.setValueAtTime(this.getTargetGain(kind), now);
    }
  }

  private startSources(ctx: AudioContext): void {
    const startAt = ctx.currentTime;
    this.playStartTime = startAt;

    for (const kind of STEMS) {
      const buffer = this.buffers[kind];
      const gain = this.gains[kind];
      if (!buffer || !gain) continue;

      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(gain);
      src.start(startAt, this.offset);
      this.sources[kind] = src;

      if (kind === 'original') {
        src.onended = () => {
          if (this.sources.original === src && this.playing) {
            this.playing = false;
            this.offset = 0;
            this.stopSources();
            this.stopRaf();
            if (this.video && !this.video.paused) {
              this.video.pause();
            }
            this.emit();
          }
        };
      }
    }
  }

  private stopSingleSource(kind: StemKind): void {
    const src = this.sources[kind];
    if (src) {
      src.onended = null;
      try {
        src.stop();
      } catch {
        // Ignore if source already stopped
      }
      src.disconnect();
      this.sources[kind] = null;
    }
  }

  private stopSources(): void {
    for (const kind of STEMS) {
      this.stopSingleSource(kind);
    }
  }

  private startRaf(): void {
    this.stopRaf();
    const tick = () => {
      if (!this.playing) return;
      const currentTime = this.getCurrentTime();

      if (this.streamingMode) {
        for (const kind of STEMS) {
          if (kind === 'original') continue;
          const el = this.audioElements[kind];
          if (el && el.readyState >= 2) {
            if (Math.abs(el.currentTime - currentTime) > VIDEO_DRIFT_THRESHOLD) {
              el.currentTime = currentTime;
            }
          }
        }
      }

      if (this.video && this.video.readyState >= 2) {
        if (Math.abs(this.video.currentTime - currentTime) > VIDEO_DRIFT_THRESHOLD) {
          this.video.currentTime = currentTime;
        }
      }

      this.emit();
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private stopRaf(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private snapshot(): PlayerState {
    return {
      playing: this.playing,
      currentTime: this.getCurrentTime(),
      duration: this.duration,
      stem: this.activeStem,
    };
  }

  private emit(): void {
    const state = this.snapshot();
    for (const cb of this.listeners) {
      cb(state);
    }
  }
}
