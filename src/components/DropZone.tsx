import { useRef, useState } from 'react';
import type { ChangeEvent, DragEvent, KeyboardEvent, MouseEvent } from 'react';
import { Upload } from 'lucide-react';
import type { DecodeProgress } from '../types';

const SAMPLE_URL =
  'https://huggingface.co/spaces/mrfakename/voice-isolator-webgpu/resolve/main/examples/sample_14.wav';

interface DropZoneProps {
  onFileSelected: (file: File) => void;
  onSampleError?: (message: string) => void;
  disabled?: boolean;
  decodeProgress?: DecodeProgress | null;
}

export function DropZone({
  onFileSelected,
  onSampleError,
  disabled = false,
  decodeProgress = null,
}: DropZoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [loadingSample, setLoadingSample] = useState(false);

  const openPicker = () => {
    if (disabled || loadingSample) return;
    inputRef.current?.click();
  };

  const handleInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onFileSelected(file);
    }
    e.target.value = '';
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (!disabled) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (e.currentTarget.contains(e.relatedTarget as Node | null)) return;
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled || loadingSample) return;
    const file = e.dataTransfer.files?.[0];
    if (file) {
      onFileSelected(file);
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      openPicker();
    }
  };

  const handleLoadSample = async (e: MouseEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    if (disabled || loadingSample) return;
    setLoadingSample(true);
    try {
      const response = await fetch(SAMPLE_URL);
      if (!response.ok) {
        throw new Error(`Sample request failed (${response.status})`);
      }
      const blob = await response.blob();
      const file = new File([blob], 'sample_14.wav', {
        type: blob.type || 'audio/wav',
      });
      onFileSelected(file);
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Failed to load sample audio';
      onSampleError?.(msg);
    } finally {
      setLoadingSample(false);
    }
  };

  return (
    <div
      role="button"
      tabIndex={disabled ? -1 : 0}
      aria-disabled={disabled || loadingSample}
      className={[
        'dropzone',
        isDragging ? 'dropzone--active' : '',
        disabled || loadingSample ? 'dropzone--busy' : '',
      ]
        .filter(Boolean)
        .join(' ')}
      onClick={openPicker}
      onKeyDown={handleKeyDown}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      <input
        ref={inputRef}
        type="file"
        accept="audio/*,video/*,.mkv"
        className="dropzone-input"
        onChange={handleInputChange}
      />

      <div className="dropzone-icon" aria-hidden="true">
        <Upload size={18} />
      </div>

      <div>
        <p className="dropzone-title">
          {disabled && decodeProgress
            ? 'Reading your file…'
            : 'Drop an audio or video file'}
        </p>
        <p className="dropzone-subtitle">
          {disabled && decodeProgress
            ? `${Math.round(decodeProgress.fraction * 100)}%`
            : 'Click to browse · works with MP3, WAV, MP4, MOV & more'}
        </p>
      </div>

      <button
        type="button"
        className="ghost-btn"
        onClick={handleLoadSample}
        disabled={disabled || loadingSample}
      >
        {loadingSample ? 'Loading example…' : 'Try an example'}
      </button>
    </div>
  );
}
