import { describe, expect, it } from "vitest";
import type { PackedFrame } from "../core/features";
import { DEFAULT_SEGMENTER, Segmenter, type Segment } from "../core/segmenter";

const MS = 100; // about the speed the live demo runs at (10 frames per second)

// a body with shoulders 0.2 apart, so wrist speed of 0.2 per second = 1 shoulder-width per second
function pose(): Float32Array {
  const p = new Float32Array(21);
  p[3] = 0.4; p[4] = 0.5; // left shoulder
  p[6] = 0.6; p[7] = 0.5; // right shoulder
  return p;
}
function hand(x: number, y: number): Float32Array {
  const h = new Float32Array(63);
  h[0] = x; h[1] = y;
  return h;
}
const frame = (h0: Float32Array | null, h1: Float32Array | null = null): PackedFrame =>
  ({ hands: [h0, h1], pose: pose(), face: null });

/** Runs a script of frames at 10 fps and returns every segment that came out, with the frame time. */
function run(frames: PackedFrame[], seg = new Segmenter()) {
  const out: { seg: Segment; at: number }[] = [];
  frames.forEach((f, i) => {
    const s = seg.push(f, i * MS);
    if (s) out.push({ seg: s, at: i * MS });
  });
  return out;
}
const waving = (n: number, speed = 0.1): PackedFrame[] =>
  Array.from({ length: n }, (_, i) => frame(hand(0.5 + (i % 2 ? speed : 0), 0.4))); // 0.1 per frame = 5 shoulder-widths/s
const empty = (n: number): PackedFrame[] => Array.from({ length: n }, () => frame(null));
const holding = (n: number): PackedFrame[] => Array.from({ length: n }, () => frame(hand(0.5, 0.4)));

describe("Segmenter", () => {
  it("finds one sign between two rests", () => {
    const got = run([...empty(10), ...waving(15), ...empty(15)]);
    expect(got).toHaveLength(1);
    const { seg, at } = got[0];
    expect(seg.reason).toBe("rest");
    expect(seg.startMs).toBe(1000);
    expect(seg.endMs).toBe(2400);
    // the result is ready restMs after the last movement: this is the delay the user feels
    expect(at - seg.endMs).toBeLessThanOrEqual(DEFAULT_SEGMENTER.restMs + MS);
    expect(seg.frames.length).toBeGreaterThanOrEqual(15);
    expect(seg.frames.length).toBeLessThan(25); // most of the resting tail is cut off
  });

  it("ignores a hand that only flicks through the picture", () => {
    expect(run([...empty(10), ...waving(2), ...empty(15)])).toHaveLength(0);
  });

  it("ignores a hand that is visible but still", () => {
    expect(run([...empty(5), ...holding(40)])).toHaveLength(0);
  });

  it("treats a hold at the end of a sign as the end", () => {
    const got = run([...empty(5), ...waving(12), ...holding(12)]);
    expect(got).toHaveLength(1);
    // the hand's move from its last waving position to the held position is itself motion (at 1700 ms)
    expect(got[0].seg.endMs).toBe(1700);
  });

  it("separates two signs with a pause between them", () => {
    const got = run([...empty(5), ...waving(12), ...empty(10), ...waving(12), ...empty(10)]);
    expect(got).toHaveLength(2);
    expect(got[1].seg.startMs).toBeGreaterThan(got[0].seg.endMs);
  });

  it("is not reset by a one-frame detection dropout inside a sign", () => {
    const sign = waving(15);
    sign[7] = frame(null);
    const got = run([...empty(5), ...sign, ...empty(12)]);
    expect(got).toHaveLength(1);
  });

  it("cuts a sign that never stops at the maximum length", () => {
    const got = run([...empty(3), ...waving(60)]);
    expect(got).toHaveLength(1);
    expect(got[0].seg.reason).toBe("max");
    expect(got[0].seg.endMs - got[0].seg.startMs).toBeGreaterThanOrEqual(3500);
  });

  it("does not depend on how far away the signer is (speed is in shoulder widths)", () => {
    const far = (n: number): PackedFrame[] => Array.from({ length: n }, (_, i) => {
      const p = new Float32Array(21);
      p[3] = 0.47; p[4] = 0.5; p[6] = 0.53; p[7] = 0.5; // shoulders only 0.06 apart
      return { hands: [hand(0.5 + (i % 2 ? 0.03 : 0), 0.4), null] as PackedFrame["hands"], pose: p, face: null };
    });
    const got = run([...empty(5), ...far(15), ...empty(12)]);
    expect(got).toHaveLength(1);
  });

  it("can be reset, and keeps its memory bounded while idle", () => {
    const seg = new Segmenter();
    run(empty(500), seg);
    expect(seg.state).toBe("idle");
    expect((seg as unknown as { items: unknown[] }).items.length).toBeLessThanOrEqual(DEFAULT_SEGMENTER.leadFrames + 1);
    seg.reset();
    expect(seg.state).toBe("idle");
  });
});

describe("Segmenter diagnostics", () => {
  it("counts hand frames, active frames and the fastest motion", () => {
    const seg = new Segmenter();
    run([...empty(4), ...waving(10), ...holding(6)], seg);
    expect(seg.stats.frames).toBe(20);
    expect(seg.stats.handFrames).toBe(16);
    expect(seg.stats.activeFrames).toBeGreaterThanOrEqual(10);
    expect(seg.stats.activeFrames).toBeLessThan(16); // the held frames are not active
    expect(seg.stats.maxMotion).toBeGreaterThan(DEFAULT_SEGMENTER.motionThreshold);
  });
});
