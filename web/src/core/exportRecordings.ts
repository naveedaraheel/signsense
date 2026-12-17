/** Taught examples as a file for retraining (read by ml/src/user_clips.py). Numbers only, never video. */
import { N_FRAMES, N_SEQ_FEATURES } from "./features";
import type { Sample } from "./personal";

function base64(seq: Float32Array): string {
  const bytes = new Uint8Array(seq.length * 4);
  const view = new DataView(bytes.buffer);
  seq.forEach((x, i) => view.setFloat32(i * 4, x, true)); // little-endian, as Python expects
  let s = "";
  for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
  return btoa(s);
}

export function exportJson(samples: Sample[]): string {
  return JSON.stringify({
    app: "signsense", format: 1, n_frames: N_FRAMES, n_features: N_SEQ_FEATURES,
    samples: samples.map((s) => ({ gloss: s.gloss, seq: base64(s.seq) })),
  });
}

export function downloadRecordings(samples: Sample[]): void {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([exportJson(samples)], { type: "application/json" }));
  a.download = `signsense-recordings-${new Date().toISOString().slice(0, 19).replace(/:/g, "-")}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
