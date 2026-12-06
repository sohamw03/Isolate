import { useState } from 'react';
import { Download } from 'lucide-react';
import type { IsolationResult, MediaAsset } from '../types';
import { getOpfsFile, writeMixedOpfsWav } from '../media/opfs-store';
import { encodeWav16, mixVoiceWithOriginal, triggerDownload } from '../media/wav';
import {
  canRemuxVideo,
  remuxVideoFromOpfs,
  remuxVideoWithAudio,
} from '../media/remux';

interface ExportBarProps {
  asset: MediaAsset;
  result: IsolationResult;
  mixStrength?: number;
}

export function ExportBar({ asset, result, mixStrength = 1 }: ExportBarProps) {
  const [remuxProgress, setRemuxProgress] = useState<number | null>(null);
  const [remuxError, setRemuxError] = useState<string | null>(null);

  const remuxSupported = canRemuxVideo();
  const isRemuxing = remuxProgress !== null;

  const handleDownloadVoice = async () => {
    setRemuxError(null);
    try {
      if (result.mode === 'streaming' && result.opfsSessionId) {
        const file =
          mixStrength >= 0.999
            ? await getOpfsFile(result.opfsSessionId, 'voice.wav')
            : await writeMixedOpfsWav(
                result.opfsSessionId,
                result.totalSamples,
                asset.sampleRate,
                mixStrength,
              );
        triggerDownload(file, `${asset.baseName}_voice.wav`);
      } else if (result.voice) {
        const samples = asset.samples
          ? mixVoiceWithOriginal(result.voice, asset.samples, mixStrength)
          : result.voice;
        const blob = encodeWav16(samples, asset.sampleRate);
        triggerDownload(blob, `${asset.baseName}_voice.wav`);
      }
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Failed to export voice WAV';
      setRemuxError(msg);
    }
  };

  const handleDownloadVideo = async () => {
    if (!remuxSupported || isRemuxing) return;
    if (result.mode !== 'streaming' && !result.voice) return;
    setRemuxError(null);
    setRemuxProgress(0);
    try {
      const remuxed =
        result.mode === 'streaming' && result.opfsSessionId
          ? await remuxVideoFromOpfs(
              asset.file,
              result.opfsSessionId,
              'voice.f32',
              result.totalSamples,
              asset.sampleRate,
              (fraction) => setRemuxProgress(fraction),
              mixStrength,
            )
          : await remuxVideoWithAudio(
              asset.file,
              asset.samples
                ? mixVoiceWithOriginal(result.voice!, asset.samples, mixStrength)
                : result.voice!,
              asset.sampleRate,
              (fraction) => setRemuxProgress(fraction),
            );
      triggerDownload(remuxed.blob, `${asset.baseName}_clean.${remuxed.extension}`);
    } catch {
      setRemuxError(
        "Couldn't save the video in this browser. You can still save the cleaned audio instead.",
      );
    } finally {
      setRemuxProgress(null);
    }
  };

  return (
    <div>
      <div className="export-bar">
        {asset.isVideo && remuxSupported ? (
          <>
            <button
              type="button"
              className="primary-btn"
              disabled={isRemuxing}
              onClick={handleDownloadVideo}
            >
              <Download size={15} />
              <span className={isRemuxing ? 'mono' : undefined}>
                {isRemuxing
                  ? `Saving video… ${Math.round(remuxProgress * 100)}%`
                  : 'Save Clean Video'}
              </span>
            </button>

            <button
              type="button"
              className="secondary-btn"
              onClick={() => void handleDownloadVoice()}
            >
              <Download size={15} />
              <span>Save Clean Audio</span>
            </button>
          </>
        ) : (
          <>
            <button
              type="button"
              className="primary-btn"
              onClick={() => void handleDownloadVoice()}
            >
              <Download size={15} />
              <span>Save Clean Audio</span>
            </button>

            {asset.isVideo && !remuxSupported && (
              <button
                type="button"
                className="secondary-btn"
                disabled
                title="Your browser can't save video files directly — you can still save the cleaned audio."
              >
                <Download size={15} />
                <span>Save Clean Video</span>
              </button>
            )}
          </>
        )}
      </div>

      {remuxError && (
        <p className="status-banner-detail" style={{ color: 'var(--danger)' }}>
          {remuxError}
        </p>
      )}
    </div>
  );
}
