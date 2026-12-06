import type { RefObject } from 'react';
import { AudioLines, Film, Pause, Play, RotateCcw } from 'lucide-react';
import type {
  EngineStatus,
  IsolationResult,
  MediaAsset,
  ProcessProgress,
  QualityMode,
  StemKind,
} from '../types';
import { WaveformCanvas } from './WaveformCanvas';

interface StudioStageProps {
  asset: MediaAsset;
  result: IsolationResult | null;
  engineStatus: EngineStatus;
  processing: boolean;
  processProgress: ProcessProgress | null;
  activeStem: StemKind;
  showBackground: boolean;
  playing: boolean;
  currentTime: number;
  duration: number;
  quality?: QualityMode;
  studioSupported?: boolean;
  videoRef: RefObject<HTMLVideoElement | null>;
  onTogglePlay: () => void;
  onSeek: (seconds: number) => void;
  onSelectStem: (stem: StemKind) => void;
  onCancel: () => void;
  onReset: () => void;
  onUpgradeToStudio?: () => void;
  mixStrength?: number;
  onChangeMixStrength?: (value: number) => void;
}

function formatDurationShort(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const hours = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours > 0) {
    return `${hours}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function formatTimecode(seconds: number): string {
  const clamped = Math.max(0, seconds);
  const hours = Math.floor(clamped / 3600);
  const mins = Math.floor((clamped % 3600) / 60);
  const secs = clamped % 60;
  const secStr = secs.toFixed(1).padStart(4, '0');
  if (hours > 0) {
    return `${hours}:${String(mins).padStart(2, '0')}:${secStr}`;
  }
  return `${String(mins).padStart(2, '0')}:${secStr}`;
}

function getProcessingSummary(
  engineStatus: EngineStatus,
  processProgress: ProcessProgress | null,
): { text: string; fraction: number } {
  if (engineStatus.phase === 'downloading') {
    const frac = engineStatus.progress ?? 0;
    const loadedMb = (engineStatus.loadedBytes ?? 0) / 1048576;
    const totalMb = (engineStatus.totalBytes ?? 0) / 1048576;
    const text =
      totalMb > 0
        ? `Downloading model… ${loadedMb.toFixed(1)} / ${totalMb.toFixed(1)} MB (${Math.round(frac * 100)}%)`
        : `Downloading model… ${Math.round(frac * 100)}%`;
    return {
      text,
      fraction: frac,
    };
  }
  if (engineStatus.phase === 'compiling') {
    return { text: 'Getting ready…', fraction: 0.98 };
  }
  if (engineStatus.phase === 'checking') {
    return { text: 'Starting up…', fraction: 0.05 };
  }
  if (processProgress) {
    return {
      text: `Cleaning audio… ${Math.round(processProgress.fraction * 100)}%`,
      fraction: processProgress.fraction,
    };
  }
  return { text: 'Getting your file ready…', fraction: 0.05 };
}

export function StudioStage({
  asset,
  result,
  engineStatus,
  processing,
  processProgress,
  activeStem,
  showBackground,
  playing,
  currentTime,
  duration,
  quality = 'fast',
  studioSupported = false,
  videoRef,
  onTogglePlay,
  onSeek,
  onSelectStem,
  onCancel,
  onReset,
  onUpgradeToStudio,
  mixStrength = 1,
  onChangeMixStrength,
}: StudioStageProps) {
  const isWaitingEngine =
    !result &&
    processing &&
    (engineStatus.phase === 'downloading' ||
      engineStatus.phase === 'compiling' ||
      engineStatus.phase === 'checking');
  const isProcessingView = processing || isWaitingEngine;

  const activePeaks =
    activeStem === 'voice' && result
      ? result.voicePeaks
      : activeStem === 'background' && result
        ? result.backgroundPeaks
        : asset.peaks;

  const statusInfo = getProcessingSummary(engineStatus, processProgress);

  return (
    <section className="studio-card" aria-label="Studio stage">
      <div className="studio-topbar">
        <div className="studio-file">
          <div className="studio-file-icon" aria-hidden="true">
            {asset.isVideo ? <Film size={15} /> : <AudioLines size={15} />}
          </div>
          <div className="studio-file-meta">
            <span className="studio-filename" title={asset.name}>
              {asset.name}
            </span>
            <span className="studio-specs">
              {asset.isVideo ? 'Video' : 'Audio'} ·{' '}
              {formatDurationShort(asset.duration)}
            </span>
          </div>
        </div>

        <button type="button" className="ghost-btn" onClick={onReset}>
          <RotateCcw size={12} />
          <span>New file</span>
        </button>
      </div>

      {asset.isVideo && (
        <div
          className="studio-video-frame"
          onClick={isProcessingView ? undefined : onTogglePlay}
          title={isProcessingView ? undefined : 'Click to play or pause'}
        >
          <video
            ref={videoRef}
            className="studio-video"
            src={asset.objectUrl}
            playsInline
            muted
          />
        </div>
      )}

      {isProcessingView ? (
        <div className="processing-block">
          <WaveformCanvas
            peaks={asset.peaks}
            currentTime={0}
            duration={duration}
            onSeek={() => {}}
            dimmed
          />
          <div
            className="progress-track"
            role="progressbar"
            aria-valuenow={Math.round(statusInfo.fraction * 100)}
            aria-valuemin={0}
            aria-valuemax={100}
          >
            <div
              className="progress-fill"
              style={{
                width: `${Math.min(100, Math.max(2, statusInfo.fraction * 100))}%`,
              }}
            />
          </div>
          <div className="processing-row">
            <span className="mono">{statusInfo.text}</span>
            <button type="button" className="ghost-btn" onClick={onCancel}>
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <>
          <div className="transport-row">
            <div className="transport-left">
              <button
                type="button"
                className="play-btn"
                onClick={onTogglePlay}
                aria-label={playing ? 'Pause (Space)' : 'Play (Space)'}
                title={playing ? 'Pause (Space)' : 'Play (Space)'}
              >
                {playing ? <Pause size={15} /> : <Play size={15} />}
              </button>

              <div className="timecode mono">
                <span className="timecode-current">
                  {formatTimecode(currentTime)}
                </span>{' '}
                / {formatTimecode(duration)}
              </div>
            </div>

            <div className="stem-switch" role="tablist" aria-label="Monitor stem">
              <button
                type="button"
                role="tab"
                aria-selected={activeStem === 'original'}
                className={`stem-pill${activeStem === 'original' ? ' stem-pill--active' : ''}`}
                onClick={() => onSelectStem('original')}
              >
                Original
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeStem === 'voice'}
                className={`stem-pill${activeStem === 'voice' ? ' stem-pill--active' : ''}`}
                disabled={!result}
                onClick={() => onSelectStem('voice')}
              >
                Clean Voice
              </button>
              {showBackground && result && (
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeStem === 'background'}
                  className={`stem-pill${activeStem === 'background' ? ' stem-pill--active' : ''}`}
                  onClick={() => onSelectStem('background')}
                >
                  Background
                </button>
              )}
            </div>
          </div>

          <WaveformCanvas
            peaks={activePeaks}
            currentTime={currentTime}
            duration={duration}
            onSeek={onSeek}
            tone={activeStem === 'background' ? 'muted' : 'accent'}
          />

          {result && onChangeMixStrength && (
            <div className="mix-control-row">
              <label htmlFor="noise-reduction-slider" className="mix-control-label">
                Noise reduction
              </label>
              <input
                id="noise-reduction-slider"
                type="range"
                min={0}
                max={100}
                step={1}
                value={Math.round(mixStrength * 100)}
                onChange={(e) => onChangeMixStrength(Number(e.target.value) / 100)}
                className="mix-slider"
                aria-label="Noise reduction"
              />
              <span className="mix-control-value mono">
                {Math.round(mixStrength * 100)}%
              </span>
            </div>
          )}

          {result && (
            <div className="telemetry-row">
              <span>
                Done in {result.elapsedSeconds.toFixed(1)}s · Processed
                privately on your device
              </span>
              {quality === 'fast' && studioSupported && onUpgradeToStudio && (
                <button
                  type="button"
                  className="upgrade-link"
                  onClick={onUpgradeToStudio}
                >
                  Need deeper cleaning? Try Studio Quality
                </button>
              )}
            </div>
          )}
        </>
      )}
    </section>
  );
}
