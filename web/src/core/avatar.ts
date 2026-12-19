/** Avatar playback (FR-17, FR-18): plays the clip library as a skeleton figure. Pure logic, no drawing. */

export interface Clip { ms: number; hands: number[]; pose: number[]; present: number[]; src?: string }
export interface ClipLibrary { version: number; frames: number; scale: number; clips: Record<string, Clip> }
export interface Pose { pose: [number, number][]; hands: [number, number][][]; handOn: [boolean, boolean] }
export interface Segment { gloss: string; start: number; end: number; clip: Clip }
export interface Timeline { segments: Segment[]; total: number; skipped: string[] }

export const GAP_MS = 300; // a short rest between signs so they do not blur together
export const SPEEDS = [0.5, 0.75, 1] as const;
/** Standard 21-point hand skeleton. */
export const HAND_LINES: [number, number][] = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
/** Body lines between the 7 saved body points: nose 0, shoulders 1/2, elbows 3/4, wrists 5/6. */
export const BODY_LINES: [number, number][] = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6]];

export function buildTimeline(glosses: string[], lib: ClipLibrary): Timeline {
  const segments: Segment[] = [], skipped: string[] = [];
  let t = 0;
  for (const gloss of glosses) {
    const clip = lib.clips[gloss];
    if (!clip) { skipped.push(gloss); continue; }
    if (segments.length) t += GAP_MS;
    segments.push({ gloss, start: t, end: t + clip.ms, clip });
    t += clip.ms;
  }
  return { segments, total: t, skipped };
}

/** The sign being played at time t (ms), or the one just finished while resting between signs. */
export function locate(tl: Timeline, t: number): { index: number; local: number; resting: boolean } | null {
  if (!tl.segments.length) return null;
  const x = Math.min(Math.max(t, 0), tl.total);
  for (let i = 0; i < tl.segments.length; i++) {
    const s = tl.segments[i];
    if (x <= s.end) return x >= s.start ? { index: i, local: x - s.start, resting: false } : { index: i - 1, local: tl.segments[i - 1].clip.ms, resting: true };
  }
  const last = tl.segments.length - 1;
  return { index: last, local: tl.segments[last].clip.ms, resting: true };
}

/** The figure at `local` ms into a clip (frames are blended so slow motion stays smooth). */
export function poseAt(lib: ClipLibrary, clip: Clip, local: number, hideHands = false): Pose {
  const n = lib.frames, k = lib.scale;
  const f = Math.min(Math.max(local / clip.ms, 0), 1) * (n - 1);
  const a = Math.floor(f), b = Math.min(a + 1, n - 1), w = f - a;
  const pt = (arr: number[], per: number, frame: number, i: number): [number, number] => [arr[(frame * per + i) * 2] / k, arr[(frame * per + i) * 2 + 1] / k];
  const mix = (arr: number[], per: number, i: number): [number, number] => {
    const p = pt(arr, per, a, i), q = pt(arr, per, b, i);
    return [p[0] + (q[0] - p[0]) * w, p[1] + (q[1] - p[1]) * w];
  };
  const on = (s: 0 | 1) => !hideHands && clip.present[(w < 0.5 ? a : b) * 2 + s] === 1;
  const handOn: [boolean, boolean] = [on(0), on(1)];
  const hands = [0, 1].map((s) => Array.from({ length: 21 }, (_, i) => {
    // blend only when the hand is present in both frames, otherwise keep the nearer frame (no sliding in from zero)
    const both = clip.present[a * 2 + s] === 1 && clip.present[b * 2 + s] === 1;
    const p = pt(clip.hands, 42, w < 0.5 ? a : b, s * 21 + i);
    return both ? mix(clip.hands, 42, s * 21 + i) : p;
  }));
  return { pose: Array.from({ length: 7 }, (_, i) => mix(clip.pose, 7, i)), hands, handOn };
}

let cache: Promise<ClipLibrary | null> | null = null;
/** Downloads the clip library once. Resolves to null when this copy of the site has no clips. */
export function loadClips(base: string = import.meta.env.BASE_URL): Promise<ClipLibrary | null> {
  cache ??= fetch(`${base}clips/clips.json`)
    .then((r) => (r.ok ? (r.json() as Promise<ClipLibrary>) : null))
    .catch(() => null);
  return cache;
}
