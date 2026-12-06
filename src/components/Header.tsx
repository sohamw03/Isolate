import { useEffect, useRef, useState } from 'react';
import { Check, Moon, SlidersHorizontal, Sun } from 'lucide-react';
import type { EngineStatus, QualityMode, ThemeMode } from '../types';

interface HeaderProps {
  status: EngineStatus;
  theme: ThemeMode;
  quality: QualityMode;
  studioSupported: boolean;
  disabledQualitySwitch?: boolean;
  onToggleTheme: () => void;
  onChangeQuality: (mode: QualityMode) => void;
}

function formatEnginePill(status: EngineStatus): {
  label: string;
  dotClass: string;
  title?: string;
} {
  switch (status.phase) {
    case 'ready': {
      const backendLabel =
        status.backend === 'wasm-simd'
          ? 'wasm'
          : status.backend === 'webgpu-f16'
            ? 'f16'
            : 'f32';
      return {
        label: 'Ready',
        dotClass: 'engine-dot engine-dot--ready',
        title: `Ready (${backendLabel})`,
      };
    }
    case 'downloading': {
      const pct = Math.round((status.progress ?? 0) * 100);
      return {
        label: `Downloading… ${pct}%`,
        dotClass: 'engine-dot engine-dot--busy',
      };
    }
    case 'compiling':
      return {
        label: 'Almost ready…',
        dotClass: 'engine-dot engine-dot--busy',
      };
    case 'checking':
      return {
        label: 'Starting up…',
        dotClass: 'engine-dot engine-dot--busy',
      };
    case 'error':
      return {
        label: 'Not supported',
        dotClass: 'engine-dot engine-dot--error',
        title: status.error,
      };
    case 'idle':
    default:
      return {
        label: 'Ready',
        dotClass: 'engine-dot engine-dot--ready',
        title: 'Model downloads when you add a file',
      };
  }
}

export function Header({
  status,
  theme,
  quality,
  studioSupported,
  disabledQualitySwitch = false,
  onToggleTheme,
  onChangeQuality,
}: HeaderProps) {
  const pill = formatEnginePill(status);
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (disabledQualitySwitch) {
      setMenuOpen(false);
    }
  }, [disabledQualitySwitch]);

  useEffect(() => {
    if (!menuOpen) return;

    const handlePointerDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setMenuOpen(false);
      }
    };

    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [menuOpen]);

  const handleSelectQuality = (mode: QualityMode) => {
    if (disabledQualitySwitch) return;
    if (mode === 'studio' && !studioSupported) return;
    setMenuOpen(false);
    onChangeQuality(mode);
  };

  return (
    <header className="app-header">
      <div className="header-brand">
        <span className="wordmark">Isolate</span>
        {quality === 'studio' && <span className="tag-studio">Studio</span>}
      </div>

      <div className="header-controls">
        <div className="engine-pill" title={pill.title ?? pill.label}>
          <span className={pill.dotClass} aria-hidden="true" />
          <span>{pill.label}</span>
        </div>

        <div className="quality-menu-wrap" ref={menuRef}>
          <button
            type="button"
            className="icon-btn"
            onClick={() => setMenuOpen((prev) => !prev)}
            disabled={disabledQualitySwitch}
            aria-label="Cleaning quality"
            title="Cleaning quality"
            aria-expanded={menuOpen}
            aria-haspopup="menu"
          >
            <SlidersHorizontal size={15} />
          </button>

          {menuOpen && (
            <div
              className="quality-popover"
              role="menu"
              aria-label="Cleaning quality"
            >
              <div className="quality-popover-title">Cleaning quality</div>

              <button
                type="button"
                role="menuitemradio"
                aria-checked={quality === 'fast'}
                className={`quality-option${quality === 'fast' ? ' quality-option--active' : ''}`}
                onClick={() => handleSelectQuality('fast')}
              >
                <span className="quality-option-title">
                  <span>Standard</span>
                  {quality === 'fast' && <Check size={14} />}
                </span>
                <span className="quality-option-desc">
                  Works on any device (~14 MB)
                </span>
              </button>

              <button
                type="button"
                role="menuitemradio"
                aria-checked={quality === 'studio'}
                disabled={!studioSupported}
                className={`quality-option${quality === 'studio' ? ' quality-option--active' : ''}`}
                onClick={() => handleSelectQuality('studio')}
              >
                <span className="quality-option-title">
                  <span>Studio Quality</span>
                  {quality === 'studio' && <Check size={14} />}
                </span>
                <span className="quality-option-desc">
                  {studioSupported
                    ? 'Best for loud music & crowds · uses GPU (~130 MB)'
                    : 'WebGPU browser required'}
                </span>
              </button>
            </div>
          )}
        </div>

        <button
          type="button"
          className="icon-btn"
          onClick={onToggleTheme}
          aria-label={
            theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'
          }
          title={
            theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'
          }
        >
          {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
        </button>
      </div>
    </header>
  );
}
