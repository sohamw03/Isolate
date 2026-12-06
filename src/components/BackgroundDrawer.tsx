import { useState } from 'react';
import { ChevronDown, Download } from 'lucide-react';
import type { IsolationResult, MediaAsset, StemKind } from '../types';
import { getOpfsFile } from '../media/opfs-store';
import { encodeWav16, triggerDownload } from '../media/wav';
import {
  canRemuxVideo,
  remuxVideoFromOpfs,
  remuxVideoWithAudio,
} from '../media/remux';
import { WaveformCanvas } from './WaveformCanvas';

interface BackgroundDrawerProps {
  asset: MediaAsset;
  result: IsolationResult;
  expanded: boolean;
  onToggleExpand: () => void;
  activeStem: StemKind;
  onSelectStem: (stem: StemKind) => void;
  currentTime: number;
  duration: number;
  onSeek: (seconds: number) => void;
  preparingBackground?: boolean;
  onEnsureBackground?: () => Promise<IsolationResult | null>;
}

export function BackgroundDrawer({
  asset,
  result,
  expanded,
  onToggleExpand,
  activeStem,
  onSelectStem,
  currentTime,
  duration,
  onSeek,
  preparingBackground = false,
  onEnsureBackground,
}: BackgroundDrawerProps) {
  const [remuxProgress, setRemuxProgress] = useState<number | null>(null);
  const [remuxError, setRemuxError] = useState<string | null>(null);

  const isListening = activeStem === 'background';
  const remuxSupported = canRemuxVideo();
  const isRemuxing = remuxProgress !== null;

  const handleToggleListen = () => {
    onSelectStem(isListening ? 'voice' : 'background');
  };

  const handleDownloadBackground = async () => {
    if (preparingBackground) return;
    setRemuxError(null);
    try {
      const readyResult = (await onEnsureBackground?.()) ?? result;
      if (readyResult.mode === 'streaming' && readyResult.opfsSessionId) {
        const file = await getOpfsFile(
          readyResult.opfsSessionId,
          'background.wav',
        );
        triggerDownload(file, `${asset.baseName}_background.wav`);
      } else if (readyResult.background) {
        const blob = encodeWav16(readyResult.background, asset.sampleRate);
        triggerDownload(blob, `${asset.baseName}_background.wav`);
      }
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Failed to export background WAV';
      setRemuxError(msg);
    }
  };

  const handleDownloadBackgroundVideo = async () => {
    if (!remuxSupported || isRemuxing || preparingBackground) return;
    setRemuxError(null);
    setRemuxProgress(0);
    try {
      let remuxed;
      if (result.mode === 'streaming' && result.opfsSessionId) {
        remuxed = await remuxVideoFromOpfs(
          asset.file,
          result.opfsSessionId,
          'background.f32',
          result.totalSamples,
          asset.sampleRate,
          (fraction) => setRemuxProgress(fraction),
        );
      } else {
        const readyResult = (await onEnsureBackground?.()) ?? result;
        if (!readyResult.background) {
          throw new Error('Background audio is not available.');
        }
        remuxed = await remuxVideoWithAudio(
          asset.file,
          readyResult.background,
          asset.sampleRate,
          (fraction) => setRemuxProgress(fraction),
        );
      }
      triggerDownload(
        remuxed.blob,
        `${asset.baseName}_background.${remuxed.extension}`,
      );
    } catch {
      setRemuxError(
        "Couldn't save the video in this browser. You can still save the background audio instead.",
      );
    } finally {
      setRemuxProgress(null);
    }
  };

  return (
    <section className="drawer" aria-label="Removed background sounds">
      <button
        type="button"
        className="drawer-toggle"
        aria-expanded={expanded}
        onClick={onToggleExpand}
      >
        <span>Removed background sounds</span>
        <ChevronDown
          size={15}
          className={`drawer-chevron${expanded ? ' drawer-chevron--open' : ''}`}
        />
      </button>

      {expanded && (
        <div className="drawer-body">
          <div className="drawer-header">
            <span className="drawer-label">
              Everything removed from your recording
              {preparingBackground ? ' · Getting ready…' : ''}
            </span>
            <button
              type="button"
              className={`drawer-listen-btn${isListening ? ' drawer-listen-btn--active' : ''}`}
              onClick={handleToggleListen}
            >
              {isListening ? 'Listening' : 'Listen'}
            </button>
          </div>

          <WaveformCanvas
            peaks={result.backgroundPeaks}
            currentTime={currentTime}
            duration={duration}
            onSeek={onSeek}
            height={48}
            tone="muted"
          />

          <div className="drawer-actions">
            <button
              type="button"
              className="secondary-btn"
              disabled={preparingBackground}
              onClick={() => void handleDownloadBackground()}
            >
              <Download size={14} />
              <span>Save Background Audio</span>
            </button>

            {asset.isVideo && remuxSupported && (
              <button
                type="button"
                className="secondary-btn"
                disabled={isRemuxing || preparingBackground}
                onClick={() => void handleDownloadBackgroundVideo()}
              >
                <Download size={14} />
                <span className={isRemuxing ? 'mono' : undefined}>
                  {isRemuxing
                    ? `Saving video… ${Math.round(remuxProgress * 100)}%`
                    : 'Save Video (Background Only)'}
                </span>
              </button>
            )}
          </div>

          {remuxError && (
            <p
              className="status-banner-detail"
              style={{ color: 'var(--danger)' }}
            >
              {remuxError}
            </p>
          )}
        </div>
      )}
    </section>
  );
}
