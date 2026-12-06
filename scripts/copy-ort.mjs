import { copyFileSync, existsSync, mkdirSync, readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';

const rootDir = resolve(import.meta.dirname, '..');
const srcDir = join(rootDir, 'node_modules', 'onnxruntime-web', 'dist');
const destDir = join(rootDir, 'public', 'ort');

if (!existsSync(srcDir)) {
  console.warn(`[copy-ort] Source directory not found: ${srcDir}`);
  process.exit(0);
}

mkdirSync(destDir, { recursive: true });

const files = readdirSync(srcDir).filter(
  (name) =>
    name.startsWith('ort-wasm-simd-threaded') &&
    (name.endsWith('.wasm') || name.endsWith('.mjs'))
);

for (const file of files) {
  copyFileSync(join(srcDir, file), join(destDir, file));
}

console.log(`[copy-ort] Copied ${files.length} ORT runtime files to public/ort/`);
