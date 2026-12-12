/**
 * Model input from landmarks. This is a line-by-line port of ml/src/features.py and
 * ml/src/extract_landmarks.py (pack_frame). It MUST give the same numbers as Python, or the
 * model sees different data than it was trained on. src/tests/features.test.ts checks this
 * against fixtures made by Python (ml/src/make_fixtures.py).
 */

export const N_FRAMES = 32;
export const N_SEQ_FEATURES = 224; // 126 hands + 21 body + 75 face + 2 hand-present flags

export const POSE_IDX = [0, 11, 12, 13, 14, 15, 16];
export const FACE_IDX = [
  70, 63, 105, 66, 107, 336, 296, 334, 293, 300, // brows
  33, 133, 159, 145, 362, 263, 386, 374, // eyes
  61, 291, 0, 17, 13, 14, // mouth
  1, // nose
];
/** MediaPipe assumes a mirrored image; ours is not, so "Left" is the signer's RIGHT hand (slot 0). */
export const HAND_SLOT: Record<string, 0 | 1> = { Left: 0, Right: 1 };

const L_SHOULDER = 1;
const R_SHOULDER = 2;
const HAND_LEN = 63; // 21 points x 3
const POSE_LEN = POSE_IDX.length * 3;
const FACE_LEN = FACE_IDX.length * 3;

/** What one video frame is reduced to. null = that part was not detected. */
export interface PackedFrame {
  hands: [Float32Array | null, Float32Array | null];
  pose: Float32Array | null;
  face: Float32Array | null;
}

interface Point { x: number; y: number; z: number }
/** Structurally matches MediaPipe's per-frame result (see core/landmarks.ts FrameLandmarks). */
export interface RawFrame {
  hands: Point[][];
  handedness: string[];
  pose: Point[] | null;
  face: Point[] | null;
}

function flatten(points: Point[], idx?: number[]): Float32Array {
  const sel = idx ? idx.map((i) => points[i]) : points;
  const out = new Float32Array(sel.length * 3);
  sel.forEach((p, i) => { out[i * 3] = p.x; out[i * 3 + 1] = p.y; out[i * 3 + 2] = p.z; });
  return out;
}

/** Python: pack_frame + assign_hands. Puts detected hands in the two fixed slots. */
export function packFrame(raw: RawFrame): PackedFrame {
  const hands: [Float32Array | null, Float32Array | null] = [null, null];
  const leftover: Float32Array[] = [];
  raw.hands.forEach((pts, i) => {
    const slot = HAND_SLOT[raw.handedness[i]];
    const flat = flatten(pts);
    if (slot !== undefined && hands[slot] === null) hands[slot] = flat;
    else leftover.push(flat);
  });
  for (const flat of leftover) { // the model gave one label twice: use the free slot
    if (hands[0] === null) hands[0] = flat;
    else if (hands[1] === null) hands[1] = flat;
  }
  return {
    hands,
    pose: raw.pose ? flatten(raw.pose, POSE_IDX) : null,
    face: raw.face ? flatten(raw.face, FACE_IDX) : null,
  };
}

/** Python: fill_short_gaps. Fills runs of missing frames (at most maxGap) that have a detection on both sides. */
export function fillShortGaps(arr: (Float32Array | null)[], maxGap = 5): (Float32Array | null)[] {
  const out = arr.slice();
  const n = arr.length;
  let t = 0;
  while (t < n) {
    if (arr[t] !== null) { t++; continue; }
    const start = t;
    while (t < n && arr[t] === null) t++;
    const left = start - 1;
    const right = t;
    if (left >= 0 && right < n && t - start <= maxGap) {
      const a0 = arr[left] as Float32Array;
      const a1 = arr[right] as Float32Array;
      for (let k = start; k < t; k++) {
        const a = (k - left) / (right - left);
        const f = new Float32Array(a0.length);
        for (let j = 0; j < f.length; j++) f[j] = (1 - a) * a0[j] + a * a1[j];
        out[k] = f;
      }
    }
  }
  return out;
}

function median(values: number[]): number {
  const s = values.slice().sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Python: active_span. First and last frame with a hand, widened by pad; everything if none. */
export function activeSpan(anyHand: boolean[], pad = 3): [number, number] {
  const first = anyHand.indexOf(true);
  if (first < 0) return [0, anyHand.length - 1];
  const last = anyHand.lastIndexOf(true);
  return [Math.max(0, first - pad), Math.min(anyHand.length - 1, last + pad)];
}

/** Python: resample. Linear resampling of t rows (each `width` long) to n rows. */
export function resampleRows(rows: Float64Array, t: number, width: number, n: number): Float64Array {
  const out = new Float64Array(n * width);
  for (let i = 0; i < n; i++) {
    const pos = t === 1 ? 0 : (i * (t - 1)) / (n - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, t - 1);
    const a = pos - lo;
    for (let j = 0; j < width; j++) out[i * width + j] = (1 - a) * rows[lo * width + j] + a * rows[hi * width + j];
  }
  return out;
}

/** Python: build_sequence. Returns N_FRAMES x N_SEQ_FEATURES (row-major) ready for the model. */
export function buildSequence(frames: PackedFrame[], nFrames = N_FRAMES): Float32Array {
  const t = frames.length;
  if (t === 0) throw new Error("buildSequence needs at least one frame");

  // 1. fill short gaps in each hand slot
  const slots = [0, 1].map((s) => fillShortGaps(frames.map((f) => f.hands[s])));
  const present = frames.map((_, i) => [slots[0][i] !== null, slots[1][i] !== null]);

  // 2. centre on the shoulders and scale by the video's median shoulder width
  const centres: number[][] = [];
  const widths: number[] = [];
  for (const f of frames) {
    if (f.pose) {
      const a = L_SHOULDER * 3;
      const b = R_SHOULDER * 3;
      centres.push([0, 1, 2].map((c) => (f.pose![a + c] + f.pose![b + c]) / 2));
      widths.push(Math.hypot(f.pose[a] - f.pose[b], f.pose[a + 1] - f.pose[b + 1], f.pose[a + 2] - f.pose[b + 2]));
    } else {
      centres.push([0.5, 0.5, 0.5]); // body missing: Python falls back to the middle of the frame
    }
  }
  let scale = widths.length ? median(widths) : NaN;
  if (!Number.isFinite(scale) || scale < 1e-6) scale = 0.25;

  // 3. active span, then rows [hand slot 0, hand slot 1, body, face] (absent = zeros)
  const [lo, hi] = activeSpan(present.map((p) => p[0] || p[1]));
  const kept = hi - lo + 1;
  const width = 2 * HAND_LEN + POSE_LEN + FACE_LEN;
  const rows = new Float64Array(kept * width);
  const flags = new Float64Array(kept * 2);
  const put = (src: Float32Array | null, row: number, offset: number, len: number, c: number[]) => {
    if (!src) return;
    for (let j = 0; j < len; j++) rows[row * width + offset + j] = (src[j] - c[j % 3]) / scale;
  };
  for (let r = 0; r < kept; r++) {
    const i = lo + r;
    const c = centres[i];
    put(slots[0][i], r, 0, HAND_LEN, c);
    put(slots[1][i], r, HAND_LEN, HAND_LEN, c);
    put(frames[i].pose, r, 2 * HAND_LEN, POSE_LEN, c);
    put(frames[i].face, r, 2 * HAND_LEN + POSE_LEN, FACE_LEN, c);
    flags[r * 2] = present[i][0] ? 1 : 0;
    flags[r * 2 + 1] = present[i][1] ? 1 : 0;
  }

  // 4. resample to the model's length and append the two flags
  const seq = resampleRows(rows, kept, width, nFrames);
  const fl = resampleRows(flags, kept, 2, nFrames);
  const out = new Float32Array(nFrames * N_SEQ_FEATURES);
  for (let i = 0; i < nFrames; i++) {
    out.set(seq.subarray(i * width, (i + 1) * width), i * N_SEQ_FEATURES);
    out[i * N_SEQ_FEATURES + width] = fl[i * 2];
    out[i * N_SEQ_FEATURES + width + 1] = fl[i * 2 + 1];
  }
  return out;
}
