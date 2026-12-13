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
}

export interface TestSummary {
  n: number;
  top1: number; // fraction
  top5: number;
  noSign: number; // clips where no sign was found or the video would not play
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
  return { n, top1, top5, noSign: records.filter((r) => r.segments === 0).length, ci1: half(top1, n), ci5: half(top5, n) };
}

const csvCell = (v: string | number) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
export function toCsv(records: TestRecord[]): string {
  const head = ["file", "expected", "predicted", "rank", "segments", "frames_processed", "seconds", "hand_frames", "active_frames", "max_motion"];
  const rows = records.map((r) => [r.file, r.expected, r.predicted, r.rank, r.segments, r.framesProcessed, r.seconds.toFixed(1), r.handFrames, r.activeFrames, r.maxMotion.toFixed(2)]);
  return [head, ...rows].map((row) => row.map(csvCell).join(",")).join("\n") + "\n";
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
  classifier: SignClassifier;
  signal: AbortSignal;
  onRecord: (record: TestRecord, all: TestRecord[]) => void;
}

async function playAndCollect(o: RunOptions, file: File, blank: HTMLCanvasElement) {
  const { video, canvas, engine } = o;
  const ctx = canvas.getContext("2d")!;
  const segmenter = new Segmenter();
  const segments: Segment[] = [];
  let frames = 0, lastT = 0, lastVideoTime = -1;

  engine.reset(blank);
  const url = URL.createObjectURL(file);
  try {
    video.srcObject = null;
    video.src = url;
    video.muted = true;
    video.loop = false;
    let done = false;
    video.addEventListener("ended", () => { done = true; }, { once: true });
    await video.play();
    await new Promise<void>((resolve) => {
      const tick = () => {
        if (done || o.signal.aborted) { resolve(); return; }
        requestAnimationFrame(tick);
        if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
        lastVideoTime = video.currentTime;
        if (canvas.width !== video.videoWidth) { canvas.width = video.videoWidth; canvas.height = video.videoHeight; }
        const t = performance.now();
        const result = engine.detect(video, true); // the model was trained with the face, so it stays on
        drawFrame(ctx, result);
        const seg = segmenter.push(packFrame(result), t);
        if (seg) segments.push(seg);
        frames++;
        lastT = t;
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
  blank.width = 64; blank.height = 48;
  blank.getContext("2d")!.fillRect(0, 0, 64, 48); // black picture
  for (const file of o.files) {
    if (o.signal.aborted) break;
    const expected = parseExpected(file.name) ?? "?";
    const started = performance.now();
    let rec: TestRecord;
    try {
      const { segments, frames, stats } = await playAndCollect(o, file, blank);
      const { top } = await classifyLongest(o.classifier, segments);
      rec = {
        file: file.name, expected, predicted: top ? top[0].gloss : "(no sign found)", rank: top ? rankOf(top, expected) : 0,
        segments: segments.length, framesProcessed: frames, seconds: (performance.now() - started) / 1000,
        handFrames: stats.handFrames, activeFrames: stats.activeFrames, maxMotion: stats.maxMotion,
      };
    } catch (e) {
      rec = { file: file.name, expected, predicted: `(error: ${e instanceof Error ? e.message : String(e)})`, rank: 0,
        segments: 0, framesProcessed: 0, seconds: (performance.now() - started) / 1000, handFrames: 0, activeFrames: 0, maxMotion: 0 };
    }
    records.push(rec);
    o.onRecord(rec, records);
  }
  return records;
}
