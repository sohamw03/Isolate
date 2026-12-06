import { useCallback, useEffect, useRef, useState } from 'react';
import type { PointerEvent } from 'react';

interface WaveformCanvasProps {
  peaks: Float32Array;
  currentTime: number;
  duration: number;
  onSeek: (seconds: number) => void;
  height?: number;
  tone?: 'accent' | 'muted';
  dimmed?: boolean;
}

function formatHoverTime(seconds: number): string {
  const clamped = Math.max(0, seconds);
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  return `${String(mins).padStart(2, '0')}:${secs.toFixed(1).padStart(4, '0')}`;
}

export function WaveformCanvas({
  peaks,
  currentTime,
  duration,
  onSeek,
  height = 88,
  tone = 'accent',
  dimmed = false,
}: WaveformCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [width, setWidth] = useState(0);
  const [hoverX, setHoverX] = useState<number | null>(null);
  const [dragging, setDragging] = useState(false);
  const [themeTick, setThemeTick] = useState(0);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry) {
        setWidth(Math.floor(entry.contentRect.width));
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const observer = new MutationObserver(() => {
      setThemeTick((t) => t + 1);
    });
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    });
    return () => observer.disconnect();
  }, []);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || width <= 0) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const styles = getComputedStyle(document.documentElement);
    const playedColor =
      tone === 'accent'
        ? styles.getPropertyValue('--accent').trim() || '#e5a93c'
        : styles.getPropertyValue('--ink-secondary').trim() || '#9a9aa3';
    const unplayedColor =
      styles.getPropertyValue('--border-strong').trim() ||
      'rgba(255,255,255,0.16)';
    const cursorColor =
      styles.getPropertyValue('--ink-muted').trim() || '#5f5f68';

    const barWidth = 2;
    const gap = 2;
    const step = barWidth + gap;
    const barCount = Math.max(1, Math.floor((width + gap) / step));
    const progress =
      duration > 0 ? Math.min(1, Math.max(0, currentTime / duration)) : 0;
    const playedX = progress * width;
    const centerY = height / 2;
    const maxBarHeight = Math.max(4, height - 8);

    for (let i = 0; i < barCount; i++) {
      const x = i * step;
      let peak = 0;
      if (peaks.length > 0) {
        const start = Math.floor((i / barCount) * peaks.length);
        const end = Math.max(
          start + 1,
          Math.floor(((i + 1) / barCount) * peaks.length),
        );
        for (let j = start; j < end && j < peaks.length; j++) {
          if (peaks[j] > peak) peak = peaks[j];
        }
      }
      const barH = Math.max(2, peak * maxBarHeight);
      const y = centerY - barH / 2;

      ctx.fillStyle = x <= playedX ? playedColor : unplayedColor;
      ctx.fillRect(x, y, barWidth, barH);
    }

    if (hoverX !== null && !dimmed) {
      ctx.fillStyle = cursorColor;
      ctx.fillRect(Math.round(hoverX), 0, 1, height);
    }
  }, [peaks, currentTime, duration, width, height, tone, dimmed, hoverX, themeTick]);

  useEffect(() => {
    draw();
  }, [draw]);

  const seekAtClientX = (clientX: number) => {
    const el = containerRef.current;
    if (!el || duration <= 0 || dimmed) return;
    const rect = el.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    onSeek(frac * duration);
  };

  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (dimmed || duration <= 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    seekAtClientX(e.clientX);
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    const el = containerRef.current;
    if (!el || dimmed) return;
    const rect = el.getBoundingClientRect();
    const localX = Math.min(rect.width, Math.max(0, e.clientX - rect.left));
    setHoverX(localX);
    if (dragging) {
      seekAtClientX(e.clientX);
    }
  };

  const handlePointerUp = (e: PointerEvent<HTMLDivElement>) => {
    if (dragging) {
      setDragging(false);
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    }
  };

  const handlePointerLeave = () => {
    setHoverX(null);
    setDragging(false);
  };

  const hoverSeconds =
    hoverX !== null && width > 0 && duration > 0
      ? (hoverX / width) * duration
      : null;

  return (
    <div
      ref={containerRef}
      className={`waveform-wrap${dimmed ? ' waveform-wrap--dimmed' : ''}`}
      style={{ height }}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerLeave={handlePointerLeave}
      aria-label="Audio waveform"
    >
      <canvas ref={canvasRef} className="waveform-canvas" />
      {hoverSeconds !== null && hoverX !== null && !dimmed && (
        <div
          className="waveform-tooltip"
          style={{
            left: `${Math.min(Math.max(hoverX, 24), Math.max(24, width - 24))}px`,
          }}
        >
          {formatHoverTime(hoverSeconds)}
        </div>
      )}
    </div>
  );
}
