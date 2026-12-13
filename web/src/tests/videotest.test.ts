import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { SignClassifier, type ModelInfo } from "../core/classifier";
import type { PackedFrame } from "../core/features";
import { Segmenter, type Segment } from "../core/segmenter";
import { classifyLongest, describeTrackerError, flushSegment, parseExpected, rankOf, summarise, toCsv, type TestRecord } from "../core/videotest";
import expected from "./fixtures/tiny_expected.json";

const bytes = new Uint8Array(readFileSync(new URL("./fixtures/tiny_model.onnx", import.meta.url)));
const info: ModelInfo = { classes: expected.classes, n_frames: 32, n_features: 224, input: "landmarks", output: "logits" };

const rec = (o: Partial<TestRecord>): TestRecord => ({
  file: "A__1.mp4", expected: "A", predicted: "A", rank: 1, segments: 1, framesProcessed: 20, seconds: 4,
  handFrames: 18, activeFrames: 15, maxMotion: 2.5, retried: false, ...o,
});

describe("test bookkeeping", () => {
  it("reads the right answer from the file name", () => {
    expect(parseExpected("THANK_YOU__69502.mp4")).toBe("THANK_YOU");
    expect(parseExpected("hello__12.mp4")).toBe("HELLO");
    expect(parseExpected("clip.mp4")).toBeNull();
  });
  it("ranks the right sign inside the top five, or 0", () => {
    const top = ["x", "y", "z"].map((gloss, i) => ({ gloss, prob: 0.5 - i * 0.1 }));
    expect(rankOf(top, "x")).toBe(1);
    expect(rankOf(top, "z")).toBe(3);
    expect(rankOf(top, "q")).toBe(0);
  });
  it("summarises top-1, top-5, missed clips and an uncertainty margin", () => {
    const s = summarise([rec({ rank: 1 }), rec({ rank: 3 }), rec({ rank: 0 }), rec({ rank: 0, segments: 0 })]);
    expect(s.n).toBe(4);
    expect(s.top1).toBeCloseTo(0.25);
    expect(s.top5).toBeCloseTo(0.5);
    expect(s.noSign).toBe(1);
    expect(s.ci1).toBeCloseTo(1.96 * Math.sqrt((0.25 * 0.75) / 4), 6);
    expect(summarise([]).top1).toBe(0);
  });
  it("writes a CSV that survives commas and quotes", () => {
    const csv = toCsv([rec({ predicted: '(error: a, "b")' })], "cnn_live (exported 2026-12-13)");
    expect(csv.split("\n")[0]).toBe("file,expected,predicted,rank,segments,frames_processed,seconds,hand_frames,active_frames,max_motion,retried,model");
    expect(csv).toContain('"(error: a, ""b"")"');
  });
});

const move = (i: number): PackedFrame => {
  const h = new Float32Array(63);
  h[0] = 0.5 + (i % 2 ? 0.1 : 0); h[1] = 0.4;
  const pose = new Float32Array(21);
  pose[3] = 0.4; pose[4] = 0.5; pose[6] = 0.6; pose[7] = 0.5;
  return { hands: [h, null], pose, face: null };
};

describe("tracker errors", () => {
  it("shortens MediaPipe's long multi-line errors", () => {
    const long = new Error(`Encountered multiple errors: INTERNAL: Graph has errors:\nCalculator::Process() failed: RET_CHECK failure ${"x".repeat(400)}`);
    const s = describeTrackerError(long);
    expect(s.length).toBeLessThanOrEqual(141);
    expect(s).not.toContain("\n");
    expect(describeTrackerError("plain text")).toBe("plain text");
  });
  it("counts clips the tracker could not process", () => {
    const s = summarise([rec({}), rec({ predicted: "(tracker error: ROI width and height must be > 0)", rank: 0, segments: 0 })]);
    expect(s.errors).toBe(1);
    expect(s.noSign).toBe(1);
  });
});

describe("ending a clip", () => {
  it("closes a sign that runs right up to the last frame of the video", () => {
    const seg = new Segmenter();
    let t = 0;
    for (let i = 0; i < 14; i++) { t = i * 100; expect(seg.push(move(i), t)).toBeNull(); }
    const tail = flushSegment(seg, t);
    expect(tail).not.toBeNull();
    expect(tail!.frames.length).toBeGreaterThan(10);
  });
  it("returns nothing for a clip with no sign in it", () => {
    expect(flushSegment(new Segmenter(), 0)).toBeNull();
  });
});

describe("classifyLongest", () => {
  it("judges the longest segment when a clip holds several", async () => {
    const clf = await SignClassifier.load(bytes, info);
    const frames = Array.from({ length: 12 }, (_, i) => move(i));
    const short: Segment = { frames, startMs: 0, endMs: 500, reason: "rest" };
    const long: Segment = { frames, startMs: 2000, endMs: 3500, reason: "rest" };
    const r = await classifyLongest(clf, [short, long]);
    expect(r.chosen).toBe(long);
    expect(r.top).toHaveLength(5);
    expect(await classifyLongest(clf, [])).toEqual({ top: null, chosen: null });
  });
});
