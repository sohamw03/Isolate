import { useCallback, useEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { DpdfNetClient } from './engine/dpdfnet-client';
import { IsolatorClient } from './engine/isolator-client';
import { computeBackgroundStem, decodeMediaFile } from './media/decode';
import {
  cleanupStaleOpfsSessions,
  deleteOpfsSession,
  writeOpfsWavFromPcm,
} from './media/opfs-store';
import { StudioPlayer } from './media/player';
import type {
  DecodeProgress,
  EngineStatus,
  IsolationResult,
  MediaAsset,
  ProcessProgress,
  QualityMode,
  StemKind,
  ThemeMode,
} from './types';
import { Header } from './components/Header';
import { DropZone } from './components/DropZone';
import { StudioStage } from './components/StudioStage';
import { ExportBar } from './components/ExportBar';
import { BackgroundDrawer } from './components/BackgroundDrawer';

function toFriendlyError(raw: string): string {
  if (/webgpu|adapter|gpu|shader|device/i.test(raw)) {
    return "This browser doesn't support local AI audio cleaning yet. Try opening this page in the latest Chrome or Edge on a computer.";
  }
  if (/no audio|empty|no samples/i.test(raw)) {
    return "This file doesn't seem to contain any sound.";
  }
  if (/decode|codec|format|unsupported/i.test(raw)) {
    return "We couldn't open this file. Try a common audio or video format like MP3, WAV, MP4, or MOV.";
  }
  if (/memory|budget|oom/i.test(raw)) {
    return "Your device doesn't have enough graphics memory free right now. Try closing a few tabs and reloading.";
  }
  return 'Something went wrong while cleaning this file. Please try again.';
}

function getInitialTheme(): ThemeMode {
  try {
    const stored = localStorage.getItem('isolate-theme');
    if (stored === 'light' || stored === 'dark') {
      return stored;
    }
    const attr = document.documentElement.dataset.theme;
    if (attr === 'light' || attr === 'dark') {
      return attr;
    }
  } catch {
    // Ignore storage access errors
  }
  return 'dark';
}

export function App() {
  const studioSupported =
    typeof navigator !== 'undefined' && 'gpu' in navigator;

  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [quality, setQuality] = useState<QualityMode>('fast');
  const [engineStatus, setEngineStatus] = useState<EngineStatus>({
    phase: 'idle',
  });
  const [asset, setAsset] = useState<MediaAsset | null>(null);
  const [result, setResult] = useState<IsolationResult | null>(null);
  const [decoding, setDecoding] = useState(false);
  const [decodeProgress, setDecodeProgress] = useState<DecodeProgress | null>(
    null,
  );
  const [processing, setProcessing] = useState(false);
  const [processProgress, setProcessProgress] =
    useState<ProcessProgress | null>(null);
  const [showBackground, setShowBackground] = useState(false);
  const [preparingBackground, setPreparingBackground] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [activeStem, setActiveStem] = useState<StemKind>('original');
  const [mixStrength, setMixStrength] = useState(1);

  const qualityRef = useRef<QualityMode>(quality);
  const fastClientRef = useRef<DpdfNetClient | null>(null);
  const studioClientRef = useRef<IsolatorClient | null>(null);
  const studioUnsubRef = useRef<(() => void) | null>(null);
  const playerRef = useRef<StudioPlayer | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const assetUrlRef = useRef<string | null>(null);
  const opfsSessionIdRef = useRef<string | null>(null);
  const voiceWavUrlRef = useRef<string | null>(null);
  const bgWavUrlRef = useRef<string | null>(null);
  const bgPreparePromiseRef = useRef<Promise<IsolationResult | null> | null>(
    null,
  );
  const runIdRef = useRef(0);

  const cleanupResultResources = useCallback(() => {
    if (voiceWavUrlRef.current) {
      URL.revokeObjectURL(voiceWavUrlRef.current);
      voiceWavUrlRef.current = null;
    }
    if (bgWavUrlRef.current) {
      URL.revokeObjectURL(bgWavUrlRef.current);
      bgWavUrlRef.current = null;
    }
    bgPreparePromiseRef.current = null;
  }, []);

  const cleanupMediaResources = useCallback(() => {
    if (assetUrlRef.current) {
      URL.revokeObjectURL(assetUrlRef.current);
      assetUrlRef.current = null;
    }
    if (opfsSessionIdRef.current) {
      const sessionId = opfsSessionIdRef.current;
      opfsSessionIdRef.current = null;
      void deleteOpfsSession(sessionId);
    }
    cleanupResultResources();
  }, [cleanupResultResources]);

  const getOrCreateStudioClient = useCallback((): IsolatorClient => {
    if (studioClientRef.current) {
      return studioClientRef.current;
    }
    const studioClient = new IsolatorClient();
    studioClientRef.current = studioClient;
    studioUnsubRef.current?.();
    studioUnsubRef.current = studioClient.subscribeStatus((next) => {
      if (qualityRef.current === 'studio') {
        setEngineStatus(next);
      }
    });
    return studioClient;
  }, []);

  // Sync theme to documentElement & localStorage
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem('isolate-theme', theme);
    } catch {
      // Ignore storage access errors
    }
  }, [theme]);

  // Initialize DpdfNetClient (default Standard) & StudioPlayer lifecycle
  useEffect(() => {
    void cleanupStaleOpfsSessions();

    const fastClient = new DpdfNetClient();
    const player = new StudioPlayer();
    fastClientRef.current = fastClient;
    playerRef.current = player;

    setEngineStatus(fastClient.getStatus());
    const unsubFastStatus = fastClient.subscribeStatus((next: EngineStatus) => {
      if (qualityRef.current === 'fast') {
        setEngineStatus(next);
      }
    });

    const unsubPlayer = player.subscribe((state) => {
      setPlaying(state.playing);
      setCurrentTime(state.currentTime);
      setDuration(state.duration);
      setActiveStem(state.stem);
    });

    return () => {
      unsubFastStatus();
      studioUnsubRef.current?.();
      studioUnsubRef.current = null;
      unsubPlayer();
      fastClient.dispose();
      studioClientRef.current?.dispose();
      player.dispose();
      fastClientRef.current = null;
      studioClientRef.current = null;
      playerRef.current = null;
      cleanupMediaResources();
    };
  }, [cleanupMediaResources]);

  // Attach video element when video asset renders
  useEffect(() => {
    const player = playerRef.current;
    if (!player) return;
    if (asset?.isVideo && videoRef.current) {
      player.attachVideo(videoRef.current);
    } else {
      player.attachVideo(null);
    }
  }, [asset, processing]);

  const ensureBackgroundReady = useCallback(async (): Promise<IsolationResult | null> => {
    if (!asset || !result) return null;
    if (result.mode === 'standard') return result;
    if (result.mode === 'compact' && result.background) return result;
    if (result.mode === 'streaming' && result.backgroundWavUrl) return result;
    if (bgPreparePromiseRef.current) return bgPreparePromiseRef.current;

    const currentRun = runIdRef.current;
    const promise = (async (): Promise<IsolationResult | null> => {
      if (result.mode === 'compact') {
        if (!asset.samples || !result.voice) return result;
        const bg = computeBackgroundStem(asset.samples, result.voice);
        if (runIdRef.current !== currentRun) return null;
        playerRef.current?.setStemBuffer('background', bg, asset.sampleRate);
        const updated: IsolationResult = { ...result, background: bg };
        setResult(updated);
        return updated;
      }

      if (result.mode === 'streaming') {
        const sessionId = result.opfsSessionId ?? asset.opfsSessionId;
        if (!sessionId) return result;
        setPreparingBackground(true);
        try {
          const bgFile = await writeOpfsWavFromPcm(
            sessionId,
            'background.f32',
            'background.wav',
            result.totalSamples,
            asset.sampleRate,
          );
          if (runIdRef.current !== currentRun) return null;
          const url = URL.createObjectURL(bgFile);
          if (bgWavUrlRef.current) {
            URL.revokeObjectURL(bgWavUrlRef.current);
          }
          bgWavUrlRef.current = url;
          playerRef.current?.setStreamingStemUrl('background', url);
          const updated: IsolationResult = { ...result, backgroundWavUrl: url };
          setResult(updated);
          return updated;
        } finally {
          if (runIdRef.current === currentRun) {
            setPreparingBackground(false);
          }
        }
      }

      return result;
    })().finally(() => {
      if (bgPreparePromiseRef.current === promise) {
        bgPreparePromiseRef.current = null;
      }
    });

    bgPreparePromiseRef.current = promise;
    return promise;
  }, [asset, result]);

  const handleSelectStem = useCallback(
    (stem: StemKind) => {
      if ((stem === 'voice' || stem === 'background') && !result) return;
      if (stem === 'background') {
        const needsPrepare =
          (result?.mode === 'compact' && !result.background) ||
          (result?.mode === 'streaming' && !result.backgroundWavUrl);
        if (needsPrepare) {
          void ensureBackgroundReady().then((ready) => {
            if (ready) {
              playerRef.current?.setStem('background');
            }
          });
          return;
        }
      }
      playerRef.current?.setStem(stem);
    },
    [result, ensureBackgroundReady],
  );

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (!asset || processing) return;

      if (e.code === 'Space') {
        e.preventDefault();
        void playerRef.current?.toggle();
      } else if (e.key === '1' || e.key.toLowerCase() === 'a') {
        e.preventDefault();
        handleSelectStem('original');
      } else if ((e.key === '2' || e.key.toLowerCase() === 'v') && result) {
        e.preventDefault();
        handleSelectStem('voice');
      } else if ((e.key === '3' || e.key.toLowerCase() === 'b') && result) {
        e.preventDefault();
        setShowBackground(true);
        void ensureBackgroundReady().then((ready) => {
          if (ready) {
            playerRef.current?.setStem('background');
          }
        });
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [asset, processing, result, handleSelectStem, ensureBackgroundReady]);

  const runIsolation = useCallback(
    async (decodedAsset: MediaAsset, targetQuality: QualityMode) => {
      const currentRun = ++runIdRef.current;
      fastClientRef.current?.cancel();
      studioClientRef.current?.cancel();
      playerRef.current?.pause();
      playerRef.current?.setStem('original');
      cleanupResultResources();

      setErrorMessage(null);
      setResult(null);
      setShowBackground(false);
      setPreparingBackground(false);
      setProcessProgress(null);

      const client =
        targetQuality === 'fast'
          ? fastClientRef.current
          : getOrCreateStudioClient();
      if (!client) return;

      setProcessing(true);

      try {
        if (client.getStatus().phase !== 'ready') {
          const status = await client.init();
          if (runIdRef.current !== currentRun) return;
          if (status.phase !== 'ready') {
            throw new Error(
              status.error ||
                (targetQuality === 'studio'
                  ? 'WebGPU unavailable'
                  : 'Voice cleaner failed to initialize'),
            );
          }
        }

        const onProgress = (progress: ProcessProgress) => {
          if (runIdRef.current === currentRun) {
            setProcessProgress(progress);
          }
        };

        const isolated =
          decodedAsset.mode === 'streaming'
            ? await client.isolateOpfs(
                decodedAsset.opfsSessionId!,
                decodedAsset.totalSamples,
                decodedAsset.sampleRate,
                onProgress,
              )
            : await client.isolate(
                decodedAsset.samples!,
                decodedAsset.mode,
                onProgress,
              );

        if (runIdRef.current !== currentRun) {
          if (isolated.voiceWavUrl) {
            URL.revokeObjectURL(isolated.voiceWavUrl);
          }
          return;
        }

        setResult(isolated);
        setProcessing(false);
        setProcessProgress(null);

        const player = playerRef.current;
        if (player) {
          if (isolated.mode === 'standard') {
            player.loadStems(
              {
                original: decodedAsset.samples!,
                voice: isolated.voice!,
                background: isolated.background!,
              },
              decodedAsset.sampleRate,
            );
          } else if (isolated.mode === 'compact') {
            player.loadStems(
              {
                original: decodedAsset.samples!,
                voice: isolated.voice!,
              },
              decodedAsset.sampleRate,
            );
          } else {
            if (isolated.voiceWavUrl) {
              voiceWavUrlRef.current = isolated.voiceWavUrl;
            }
            player.loadStreamingUrls(
              {
                original: decodedAsset.objectUrl,
                voice: isolated.voiceWavUrl,
              },
              decodedAsset.duration,
            );
          }
          player.setStem('voice');
        }
      } catch (err) {
        if (runIdRef.current !== currentRun) return;
        setProcessing(false);
        setProcessProgress(null);
        const message =
          err instanceof Error ? err.message : 'Failed to process media file';
        if (!/cancel|abort/i.test(message)) {
          setErrorMessage(message);
        }
      }
    },
    [cleanupResultResources, getOrCreateStudioClient],
  );

  const handleChangeQuality = useCallback(
    (nextQuality: QualityMode) => {
      if (nextQuality === qualityRef.current || processing || decoding) return;
      if (nextQuality === 'studio' && !studioSupported) return;

      qualityRef.current = nextQuality;
      setQuality(nextQuality);

      if (nextQuality === 'fast') {
        studioUnsubRef.current?.();
        studioUnsubRef.current = null;
        studioClientRef.current?.dispose();
        studioClientRef.current = null;
        if (fastClientRef.current) {
          setEngineStatus(fastClientRef.current.getStatus());
        }
      } else {
        const studioClient = getOrCreateStudioClient();
        setEngineStatus(studioClient.getStatus());
      }

      if (asset) {
        void runIsolation(asset, nextQuality);
      }
    },
    [
      asset,
      decoding,
      getOrCreateStudioClient,
      processing,
      runIsolation,
      studioSupported,
    ],
  );

  const handleToggleTheme = () => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  };

  const handleChangeMixStrength = useCallback(
    (next: number) => {
      const clamped = Math.max(0, Math.min(1, Number.isFinite(next) ? next : 1));
      setMixStrength(clamped);
      playerRef.current?.setMixStrength(clamped);
      if (activeStem !== 'voice' && result) {
        playerRef.current?.setStem('voice');
      }
    },
    [activeStem, result],
  );

  const handleReset = () => {
    runIdRef.current += 1;
    fastClientRef.current?.cancel();
    studioClientRef.current?.cancel();
    playerRef.current?.pause();
    playerRef.current?.attachVideo(null);
    playerRef.current?.setMixStrength(1);
    cleanupMediaResources();
    setAsset(null);
    setResult(null);
    setDecoding(false);
    setDecodeProgress(null);
    setProcessing(false);
    setProcessProgress(null);
    setShowBackground(false);
    setPreparingBackground(false);
    setErrorMessage(null);
    setCurrentTime(0);
    setDuration(0);
    setActiveStem('original');
    setMixStrength(1);
  };

  const handleCancel = () => {
    runIdRef.current += 1;
    fastClientRef.current?.cancel();
    studioClientRef.current?.cancel();
    setProcessing(false);
    setProcessProgress(null);
  };

  const handleFileSelected = async (file: File) => {
    const currentRun = ++runIdRef.current;
    fastClientRef.current?.cancel();
    studioClientRef.current?.cancel();
    playerRef.current?.pause();
    cleanupMediaResources();

    setErrorMessage(null);
    setDecoding(true);
    setDecodeProgress(null);
    setResult(null);
    setShowBackground(false);
    setPreparingBackground(false);
    setProcessProgress(null);
    setMixStrength(1);
    playerRef.current?.setMixStrength(1);

    try {
      const decoded = await decodeMediaFile(file, (p) => {
        if (runIdRef.current === currentRun) {
          setDecodeProgress(p);
        }
      });
      if (runIdRef.current !== currentRun) {
        URL.revokeObjectURL(decoded.objectUrl);
        if (decoded.opfsSessionId) {
          void deleteOpfsSession(decoded.opfsSessionId);
        }
        return;
      }

      assetUrlRef.current = decoded.objectUrl;
      opfsSessionIdRef.current = decoded.opfsSessionId ?? null;
      setAsset(decoded);
      setDecoding(false);
      setDecodeProgress(null);

      const player = playerRef.current;
      if (player) {
        if (decoded.mode === 'streaming') {
          player.loadStreamingUrls(
            { original: decoded.objectUrl },
            decoded.duration,
          );
        } else {
          player.loadStems(
            { original: decoded.samples! },
            decoded.sampleRate,
          );
        }
        player.setStem('original');
      }

      await runIsolation(decoded, qualityRef.current);
    } catch (err) {
      if (runIdRef.current !== currentRun) return;
      setDecoding(false);
      setDecodeProgress(null);
      setProcessing(false);
      setProcessProgress(null);
      const message =
        err instanceof Error ? err.message : 'Failed to process media file';
      if (!/cancel|abort/i.test(message)) {
        setErrorMessage(message);
      }
    }
  };

  return (
    <div className="app-shell">
      <Header
        status={engineStatus}
        theme={theme}
        quality={quality}
        studioSupported={studioSupported}
        disabledQualitySwitch={decoding || processing}
        onToggleTheme={handleToggleTheme}
        onChangeQuality={handleChangeQuality}
      />

      <main className="app-main">
        {engineStatus.phase === 'error' && (
          <div className="status-banner" role="alert">
            <div>
              <div className="status-banner-title">Browser not supported</div>
              <div className="status-banner-detail">
                {toFriendlyError(engineStatus.error ?? 'WebGPU unavailable')}
              </div>
            </div>
          </div>
        )}

        {errorMessage && (
          <div className="status-banner" role="alert">
            <div>
              <div className="status-banner-title">Couldn&apos;t process file</div>
              <div className="status-banner-detail">
                {toFriendlyError(errorMessage)}
              </div>
            </div>
            <button
              type="button"
              className="status-banner-dismiss"
              aria-label="Dismiss error"
              onClick={() => setErrorMessage(null)}
            >
              <X size={14} />
            </button>
          </div>
        )}

        {!asset ? (
          <>
            <div className="intro">
              <h1 className="intro-title">
                Remove background noise from any audio or video
              </h1>
              <p className="intro-subtitle">
                Private by design — your files never leave your device.
              </p>
            </div>
            <DropZone
              onFileSelected={handleFileSelected}
              onSampleError={(msg) => setErrorMessage(msg)}
              disabled={decoding}
              decodeProgress={decodeProgress}
            />
          </>
        ) : (
          <>
            <StudioStage
              asset={asset}
              result={result}
              engineStatus={engineStatus}
              processing={processing}
              processProgress={processProgress}
              activeStem={activeStem}
              showBackground={showBackground}
              playing={playing}
              currentTime={currentTime}
              duration={duration || asset.duration}
              quality={quality}
              studioSupported={studioSupported}
              videoRef={videoRef}
              onTogglePlay={() => void playerRef.current?.toggle()}
              onSeek={(sec) => playerRef.current?.seek(sec)}
              onSelectStem={handleSelectStem}
              onCancel={handleCancel}
              onReset={handleReset}
              onUpgradeToStudio={() => handleChangeQuality('studio')}
              mixStrength={mixStrength}
              onChangeMixStrength={handleChangeMixStrength}
            />

            {result && !processing && (
              <>
                <ExportBar asset={asset} result={result} mixStrength={mixStrength} />
                <BackgroundDrawer
                  asset={asset}
                  result={result}
                  expanded={showBackground}
                  onToggleExpand={() => {
                    setShowBackground((v) => {
                      const next = !v;
                      if (next) {
                        void ensureBackgroundReady();
                      }
                      return next;
                    });
                  }}
                  activeStem={activeStem}
                  onSelectStem={handleSelectStem}
                  currentTime={currentTime}
                  duration={duration || asset.duration}
                  onSeek={(sec) => playerRef.current?.seek(sec)}
                  preparingBackground={preparingBackground}
                  onEnsureBackground={ensureBackgroundReady}
                />
              </>
            )}
          </>
        )}
      </main>

      <footer className="app-footer">
        Your files never leave your device · Open-source voice cleaning
      </footer>
    </div>
  );
}

export default App;
