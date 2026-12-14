// Copies the runtime and model files next to the site, so the app works without internet.
//   node scripts/copy-vendor.mjs [folder with the three MediaPipe .task files]
// Default folder: D:\datasets\mediapipe_models (made earlier by `python -m src.extract_landmarks --download-models`).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const modelsDir = process.argv[2] ?? "D:\\datasets\\mediapipe_models";
const out = path.join(root, "public", "vendor");
const TASKS = ["hand_landmarker.task", "pose_landmarker_lite.task", "face_landmarker.task"];
const ORT_FILES = ["ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"];

const must = (p, what) => {
  if (!fs.existsSync(p)) {
    console.error(`Missing ${what}: ${p}`);
    process.exit(1);
  }
  return p;
};
const copy = (from, to) => {
  fs.mkdirSync(path.dirname(to), { recursive: true });
  fs.copyFileSync(from, to);
};

const mpWasm = must(path.join(root, "node_modules", "@mediapipe", "tasks-vision", "wasm"), "MediaPipe runtime (run npm install)");
for (const f of fs.readdirSync(mpWasm)) copy(path.join(mpWasm, f), path.join(out, "mediapipe", "wasm", f));
for (const t of TASKS) copy(must(path.join(modelsDir, t), `model file ${t}`), path.join(out, "mediapipe", "models", t));
const ortDist = must(path.join(root, "node_modules", "onnxruntime-web", "dist"), "ONNX runtime (run npm install)");
for (const f of ORT_FILES) copy(must(path.join(ortDist, f), `ONNX runtime file ${f}`), path.join(out, "ort", f));

const manifest = {
  mediapipe: {
    wasm: "mediapipe/wasm",
    models: { hand: "mediapipe/models/hand_landmarker.task", pose: "mediapipe/models/pose_landmarker_lite.task", face: "mediapipe/models/face_landmarker.task" },
  },
  ort: "ort/",
  created: new Date().toISOString(),
};
fs.writeFileSync(path.join(out, "manifest.json"), JSON.stringify(manifest, null, 1));

let bytes = 0;
const walk = (d) => { for (const e of fs.readdirSync(d, { withFileTypes: true })) { const p = path.join(d, e.name); e.isDirectory() ? walk(p) : (bytes += fs.statSync(p).size); } };
walk(out);
console.log(`Copied everything to ${out} (${(bytes / 1e6).toFixed(0)} MB). The app now works without internet.`);
