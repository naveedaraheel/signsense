/**
 * Where the runtime and model files come from.
 *
 * If `vendor/manifest.json` exists next to the site (made by `node scripts/copy-vendor.mjs`), everything
 * is loaded from there and the app works WITHOUT internet (useful for a live demo). Otherwise the files
 * are fetched from public CDNs, as before. The same build works either way.
 */
/** Keep equal to the installed @mediapipe/tasks-vision version in package.json. */
export const MEDIAPIPE_VERSION = "1.3.0";
/** Keep equal to the installed onnxruntime-web version in package.json. */
export const ORT_VERSION = "1.31.1";

const MODEL_BASE = "https://storage.googleapis.com/mediapipe-models";

export interface Assets {
  mediapipeWasm: string;
  models: { hand: string; pose: string; face: string };
  ortWasmPaths: string;
  /** true when everything comes from files stored with the site */
  offline: boolean;
}

export const CDN_ASSETS: Assets = {
  mediapipeWasm: `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`,
  models: {
    hand: `${MODEL_BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
    pose: `${MODEL_BASE}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`,
    face: `${MODEL_BASE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
  },
  ortWasmPaths: `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`,
  offline: false,
};

interface Manifest {
  mediapipe: { wasm: string; models: { hand: string; pose: string; face: string } };
  ort: string;
}

function isManifest(x: unknown): x is Manifest {
  const m = x as Manifest | null;
  return !!m && typeof m.ort === "string" && !!m.mediapipe && typeof m.mediapipe.wasm === "string" &&
    ["hand", "pose", "face"].every((k) => typeof (m.mediapipe.models as Record<string, unknown> | undefined)?.[k] === "string");
}

/** Browser code needs absolute addresses for the runtime loaders; tests (no document) keep them as given. */
const absolute = (p: string) => (typeof document !== "undefined" ? new URL(p, document.baseURI).href : p);

export async function resolveAssets(base: string = import.meta.env.BASE_URL, fetchFn: typeof fetch = fetch): Promise<Assets> {
  try {
    const res = await fetchFn(`${base}vendor/manifest.json`);
    if (!res.ok) return CDN_ASSETS;
    const m: unknown = await res.json(); // a development server answers with a web page when the file is missing: that fails here
    if (!isManifest(m)) return CDN_ASSETS;
    const v = (p: string) => absolute(`${base}vendor/${p}`);
    return {
      mediapipeWasm: v(m.mediapipe.wasm),
      models: { hand: v(m.mediapipe.models.hand), pose: v(m.mediapipe.models.pose), face: v(m.mediapipe.models.face) },
      ortWasmPaths: v(m.ort),
      offline: true,
    };
  } catch {
    return CDN_ASSETS;
  }
}

let cached: Promise<Assets> | undefined;
/** Resolved once per page load. */
export function getAssets(): Promise<Assets> {
  cached ??= resolveAssets();
  return cached;
}
