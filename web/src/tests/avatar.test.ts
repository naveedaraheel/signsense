import { describe, expect, it } from "vitest";
import { GAP_MS, buildTimeline, locate, poseAt, type Clip, type ClipLibrary } from "../core/avatar";

const N = 4;
function clip(ms: number, x0: number, x1: number, handFrom = 0): Clip {
  const hands: number[] = [], pose: number[] = [], present: number[] = [];
  for (let f = 0; f < N; f++) {
    const x = Math.round(x0 + ((x1 - x0) * f) / (N - 1));
    for (let i = 0; i < 42; i++) hands.push(x, 50);
    for (let i = 0; i < 7; i++) pose.push(i * 10, 20);
    present.push(0, f >= handFrom ? 1 : 0);
  }
  return { ms, hands, pose, present };
}
const lib: ClipLibrary = { version: 1, frames: N, scale: 100, clips: { A: clip(1000, 0, 300), B: clip(500, 100, 100, 2) } };

describe("avatar", () => {
  it("lays signs one after another with a rest, and reports the ones without a clip", () => {
    const tl = buildTimeline(["A", "NOPE", "B"], lib);
    expect(tl.skipped).toEqual(["NOPE"]);
    expect(tl.segments.map((s) => [s.gloss, s.start, s.end])).toEqual([["A", 0, 1000], ["B", 1000 + GAP_MS, 1000 + GAP_MS + 500]]);
    expect(tl.total).toBe(1800);
  });
  it("finds the sign for a time, including the rest between signs and past the end", () => {
    const tl = buildTimeline(["A", "B"], lib);
    expect(locate(tl, 500)).toEqual({ index: 0, local: 500, resting: false });
    expect(locate(tl, 1100)?.resting).toBe(true);
    expect(locate(tl, 1100)?.index).toBe(0);
    expect(locate(tl, 1400)).toEqual({ index: 1, local: 100, resting: false });
    expect(locate(tl, 99999)?.index).toBe(1);
    expect(locate(buildTimeline([], lib), 0)).toBeNull();
  });
  it("blends frames in time and converts the stored whole numbers back to shoulder widths", () => {
    const start = poseAt(lib, lib.clips.A, 0);
    const mid = poseAt(lib, lib.clips.A, 500); // halfway: between frames 1 and 2 (x 100 and 200)
    expect(start.hands[1][0][0]).toBe(0);
    expect(mid.hands[1][0][0]).toBeCloseTo(1.5, 5);
    expect(mid.hands[1][0][1]).toBeCloseTo(0.5, 5);
    expect(start.pose[3]).toEqual([0.3, 0.2]);
  });
  it("shows only hands that are present, and none while resting", () => {
    expect(poseAt(lib, lib.clips.A, 100).handOn).toEqual([false, true]);
    expect(poseAt(lib, lib.clips.B, 0).handOn).toEqual([false, false]); // not tracked in the first frames
    expect(poseAt(lib, lib.clips.A, 100, true).handOn).toEqual([false, false]);
  });
});
