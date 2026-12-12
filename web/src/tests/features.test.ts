import { describe, expect, it } from "vitest";
import {
  FACE_IDX, N_FRAMES, N_SEQ_FEATURES, POSE_IDX, activeSpan, buildSequence, fillShortGaps, packFrame,
  resampleRows, type PackedFrame,
} from "../core/features";
import synthetic from "./fixtures/synthetic_parity.json";

interface SeqCase { name: string; frames: { hands: (number[] | null)[]; pose: number[] | null; face: number[] | null }[]; expected: number[][] }
interface PackCase {
  name: string; hands: { label: string; points: number[][] }[]; pose: number[][] | null; face: number[][] | null;
  expected: { hands: (number[] | null)[]; pose: number[] | null; face: number[] | null };
}
interface Fixture { pose_idx: number[]; face_idx: number[]; sequences: SeqCase[]; packs: PackCase[] }

const fixtures: Record<string, Fixture> = { synthetic: synthetic as unknown as Fixture };
// Real-data fixtures (made by `python -m src.make_fixtures --real 6`) are used when present.
for (const [path, mod] of Object.entries(import.meta.glob("./fixtures/real_*.json", { eager: true }))) {
  fixtures[path] = ((mod as { default?: unknown }).default ?? mod) as Fixture;
}

const f32 = (a: number[] | null) => (a ? Float32Array.from(a) : null);
const toPacked = (c: SeqCase): PackedFrame[] =>
  c.frames.map((f) => ({ hands: [f32(f.hands[0]), f32(f.hands[1])], pose: f32(f.pose), face: f32(f.face) }));
const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};

describe("feature parity with Python", () => {
  for (const [source, fx] of Object.entries(fixtures)) {
    it(`${source}: landmark index lists match Python`, () => {
      expect(POSE_IDX).toEqual(fx.pose_idx);
      expect(FACE_IDX).toEqual(fx.face_idx);
    });
    for (const c of fx.sequences) {
      it(`${source}: ${c.name} gives the same model input`, () => {
        const got = buildSequence(toPacked(c));
        const want = c.expected.flat();
        expect(got.length).toBe(N_FRAMES * N_SEQ_FEATURES);
        expect(want.length).toBe(got.length);
        expect(maxDiff(got, want)).toBeLessThan(1e-4);
      });
    }
    for (const p of fx.packs) {
      it(`${source}: packing a raw MediaPipe frame (${p.name})`, () => {
        const pts = (rows: number[][]) => rows.map(([x, y, z]) => ({ x, y, z }));
        const got = packFrame({
          hands: p.hands.map((h) => pts(h.points)), handedness: p.hands.map((h) => h.label),
          pose: p.pose ? pts(p.pose) : null, face: p.face ? pts(p.face) : null,
        });
        for (const s of [0, 1] as const) {
          const want = p.expected.hands[s];
          if (want === null) expect(got.hands[s]).toBeNull();
          else expect(maxDiff(got.hands[s]!, want)).toBeLessThan(1e-6);
        }
        if (p.expected.pose === null) expect(got.pose).toBeNull();
        else expect(maxDiff(got.pose!, p.expected.pose)).toBeLessThan(1e-6);
        if (p.expected.face === null) expect(got.face).toBeNull();
        else expect(maxDiff(got.face!, p.expected.face)).toBeLessThan(1e-6);
      });
    }
  }
});

describe("feature helpers", () => {
  it("fills only short gaps that have detections on both sides", () => {
    const v = (x: number) => Float32Array.of(x);
    const arr = [v(0), null, null, null, v(4), null, null, null, null, null, null, v(11), null];
    const out = fillShortGaps(arr, 5);
    expect(out[2]![0]).toBeCloseTo(2);
    expect(out[5]).toBeNull(); // a 6-frame gap is longer than the limit
    expect(out[12]).toBeNull(); // nothing on the right to interpolate towards
  });
  it("finds the signing span and resamples linearly", () => {
    expect(activeSpan([false, false, true, true, false, false, false, false], 1)).toEqual([1, 4]);
    expect(activeSpan([false, false, false])).toEqual([0, 2]);
    const r = resampleRows(Float64Array.from([0, 1, 2, 3, 4]), 5, 1, 9);
    expect(Array.from(r)).toEqual([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]);
    expect(Array.from(resampleRows(Float64Array.of(7), 1, 1, 3))).toEqual([7, 7, 7]);
  });
  it("refuses an empty video", () => {
    expect(() => buildSequence([])).toThrow();
  });
});
