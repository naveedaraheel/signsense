/**
 * In-browser accuracy test: plays test videos through the SAME pipeline as the live camera
 * (tracking models -> segmenter -> classifier) and compares the guesses with the known signs.
 * Video file names carry the answer: SIGN__videoid.mp4 (made by ml/src/make_browser_test_set.py).
 */
import type { SignCandidate } from "../types";
import type { SignClassifier } from "./classifier";
import { drawFrame } from "./draw";
import { packFrame, type PackedFrame } from "./features";
import type { LandmarkEngine } from "./landmarks";
import { Segmenter, type Segment } from "./segmenter";

export interface TestRecord {
  file: string;
  expected: string;
  predicted: string; // best guess, or a short note if nothing could be classified
  rank: number; // 1-5 = position of the right sign in the top five, 0 = not in the top five
  segments: number; // how many separate signs the segmenter found in the clip
  framesProcessed: number;
  seconds: number;
  handFrames: number; // frames with a hand detected
  activeFrames: number; // frames the segmenter counted as signing movement
  maxMotion: number; // fastest wrist speed, shoulder-widths per second (the page needs 0.35 or more)
  retried: boolean; // the tracker hit an error on this clip and was rebuilt (then the clip was tried again)
}

export interface TestSummary {
  n: number;
  top1: number; // fraction
  top5: number;
  noSign: number; // clips where no sign was found or the video would not play
  errors: number; // clips the tracker could not process even after being rebuilt
  ci1: number; // +/- half-width of an approximate 95% interval, as a fraction
  ci5: number;
}

/** "THANK_YOU__69502.mp4" -> "THANK_YOU" */
export function parseExpected(fileName: string): string | null {
  const m = /^(.+?)__/.exec(fileName);
  return m ? m[1].toUpperCase() : null;
}

export function rankOf(top: SignCandidate[], expected: string): number {
  const i = top.findIndex((c) => c.gloss === expected);
  return i < 0 ? 0 : i + 1;
}

const half = (p: number, n: number) => (n > 0 ? 1.96 * Math.sqrt((p * (1 - p)) / n) : 0);

export function summarise(records: TestRecord[]): TestSummary {
  const n = records.length;
  const top1 = n ? records.filter((r) => r.rank === 1).length / n : 0;
  const top5 = n ? records.filter((r) => r.rank >= 1).length / n : 0;
  return {
    n, top1, top5, noSign: records.filter((r) => r.segments === 0).length,
    errors: records.filter((r) => r.predicted.startsWith("(tracker error")).length,
    ci1: half(top1, n), ci5: half(top5, n),
  };
}

const csvCell = (v: string | number) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
export function toCsv(records: TestRecord[], model = ""): string {
  const head = ["file", "expected", "predicted", "rank", "segments", "frames_processed", "seconds", "hand_frames", "active_frames", "max_motion", "retried", "model"];
  const rows = records.map((r) => [r.file, r.expected, r.predicted, r.rank, r.segments, r.framesProcessed, r.seconds.toFixed(1), r.handFrames, r.activeFrames, r.maxMotion.toFixed(2), r.retried ? 1 : 0, model]);
  return [head, ...rows].map((row) => row.map(csvCell).join(",")).join("\n") + "\n";
}

/** Short, readable version of a tracker error (MediaPipe's own messages run to many lines). */
export function describeTrackerError(e: unknown): string {
  const msg = (e instanceof Error ? e.message : String(e)).replace(/\s+/g, " ").trim();
  return msg.length > 140 ? `${msg.slice(0, 140)}…` : msg;
}

const BLANK: PackedFrame = { hands: [null, null], pose: null, face: null };

/** Clips end right after the sign, so the hands never "rest". Feed empty frames until the sign is closed. */
export function flushSegment(segmenter: Segmenter, lastT: number, stepMs = 100, maxSteps = 15): Segment | null {
  for (let i = 1; i <= maxSteps; i++) {
    const seg = segmenter.push(BLANK, lastT + i * stepMs);
    if (seg) return seg;
  }
  return null;
}

/** If a clip contains several signs, judge the longest one. */
export async function classifyLongest(clf: SignClassifier, segments: Segment[]) {
  if (segments.length === 0) return { top: null as SignCandidate[] | null, chosen: null as Segment | null };
  const chosen = segments.reduce((a, b) => (b.endMs - b.startMs > a.endMs - a.startMs ? b : a));
  const r = await clf.classify(chosen, 5);
  return { top: r.topK, chosen };
}

export interface RunOptions {
  files: File[];
  video: HTMLVideoElement;
  canvas: HTMLCanvasElement;
  engine: LandmarkEngine;
  /** Closes the tracker and builds a fresh one (MediaPipe cannot recover from some internal errors). */
  renewEngine: () => Promise<LandmarkEngine>;
  classifier: SignClassifier;
  signal: AbortSignal;
  onRecord: (record: TestRecord, all: TestRecord[]) => void;
}

async function playAndCollect(o: RunOptions, engine: LandmarkEngine, file: File, blank: HTMLCanvasElement) {
  const { video, canvas } = o;
  const ctx = canvas.getContext("2d")!;
  const segmenter = new Segmenter();
  const segments: Segment[] = [];
  let frames = 0, lastT = 0, lastVideoTime = -1;

  const url = URL.createObjectURL(file);
  try {
    video.srcObject = null;
    video.src = url;
    video.muted = true;
    video.loop = false;
    await new Promise<void>((resolve, reject) => {
      video.addEventListener("loadedmetadata", () => resolve(), { once: true });
      video.addEventListener("error", () => reject(new Error("the video could not be opened")), { once: true });
    });
    // blank frames the same size as this clip, so the trackers forget the previous clip without a size jump
    blank.width = video.videoWidth || 64;
    blank.height = video.videoHeight || 48;
    blank.getContext("2d")!.fillRect(0, 0, blank.width, blank.height);
    engine.reset(blank);
    let done = false;
    video.addEventListener("ended", () => { done = true; }, { once: true });
    await video.play();
    await new Promise<void>((resolve, reject) => {
      const tick = () => {
        if (done || o.signal.aborted) { resolve(); return; }
        try {
          if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
            lastVideoTime = video.currentTime;
            if (canvas.width !== video.videoWidth) { canvas.width = video.videoWidth; canvas.height = video.videoHeight; }
            const t = performance.now();
            const result = engine.detect(video, true); // the model was trained with the face, so it stays on
            drawFrame(ctx, result);
            const seg = segmenter.push(packFrame(result), t);
            if (seg) segments.push(seg);
            frames++;
            lastT = t;
          }
        } catch (e) {
          reject(e);
          return;
        }
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });
    const stats = { ...segmenter.stats }; // read before the empty closing frames are added
    const tail = flushSegment(segmenter, lastT);
    if (tail) segments.push(tail);
    return { segments, frames, stats };
  } finally {
    video.pause();
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(url);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }
}

export async function runVideoTest(o: RunOptions): Promise<TestRecord[]> {
  const records: TestRecord[] = [];
  const blank = document.createElement("canvas");
  let engine = o.engine;
  for (const file of o.files) {
    if (o.signal.aborted) break;
    const expected = parseExpected(file.name) ?? "?";
    const started = performance.now();
    let rec: TestRecord;
    let retried = false;
    try {
      let played;
      try {
        played = await playAndCollect(o, engine, file, blank);
      } catch (first) {
        // a tracker error leaves MediaPipe unusable: build a new tracker and try this clip once more
        retried = true;
        engine = await o.renewEngine();
        try {
          played = await playAndCollect(o, engine, file, blank);
        } catch (second) {
          engine = await o.renewEngine().catch(() => engine);
          throw new Error(`tracker error: ${describeTrackerError(second ?? first)}`);
        }
      }
      const { segments, frames, stats } = played;
      const { top } = await classifyLongest(o.classifier, segments);
      rec = {
        file: file.name, expected, predicted: top ? top[0].gloss : "(no sign found)", rank: top ? rankOf(top, expected) : 0,
        segments: segments.length, framesProcessed: frames, seconds: (performance.now() - started) / 1000,
        handFrames: stats.handFrames, activeFrames: stats.activeFrames, maxMotion: stats.maxMotion, retried,
      };
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      rec = { file: file.name, expected, predicted: msg.startsWith("tracker error") ? `(${msg})` : `(error: ${describeTrackerError(e)})`, rank: 0,
        segments: 0, framesProcessed: 0, seconds: (performance.now() - started) / 1000, handFrames: 0, activeFrames: 0, maxMotion: 0, retried };
    }
    records.push(rec);
    o.onRecord(rec, records);
  }
  return records;
}
