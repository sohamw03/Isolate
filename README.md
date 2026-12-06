# Isolate

Private, 100% client-side AI voice isolation for audio and video files — your media never leaves your device.

**Live:** https://isolate-voice.vercel.app

## Features

- **100% in-browser**: Supports `.mp3`, `.wav`, `.flac`, `.m4a`, `.mp4`, `.mov`, `.webm`, and `.mkv` with zero server uploads.
- **Standard mode**: [Ceva-IP DPDFNet-8](https://github.com/ceva-ip/DPDFNet) (`48 kHz`, ~14 MB, runs via ONNX Runtime Web WASM on any device).
- **Studio Quality mode**: [Inworld Voice Isolator](https://github.com/inworld/voice-isolator) (~130 MB, custom WebGPU compute shaders, mobile-safe).
- **Live mix & export**: Real-time **Noise reduction (`0%–100%`)** slider, isolated background stem preview, lossless video-passthrough export (`mediabunny`), and OPFS disk-streaming for long files (`> 30 min`).

## Development

```bash
bun install
bun run dev
bun run test
bun run build
```

## Credits & Licenses

See [NOTICE](./NOTICE) for third-party models, libraries, and licenses.
