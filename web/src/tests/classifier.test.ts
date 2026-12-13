import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { SignClassifier, softmax, topK, type ModelInfo } from "../core/classifier";
import type { PackedFrame } from "../core/features";
import type { Segment } from "../core/segmenter";
import expected from "./fixtures/tiny_expected.json";

const bytes = new Uint8Array(readFileSync(new URL("./fixtures/tiny_model.onnx", import.meta.url)));
const info: ModelInfo = { classes: expected.classes, n_frames: 32, n_features: 224, input: "landmarks", output: "logits" };
const input = () => Float32Array.from({ length: 32 * 224 }, (_, i) => Math.sin(i * 0.013));

describe("softmax and topK", () => {
  it("makes probabilities that sum to 1, even for huge scores", () => {
    const p = softmax([1000, 1001, 999]);
    expect(Array.from(p).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
    expect(p[1]).toBeGreaterThan(p[0]);
    expect(Number.isFinite(p[0])).toBe(true);
  });
  it("returns the best k in order, never more than exist", () => {
    const top = topK([0.1, 0.5, 0.2, 0.2], ["a", "b", "c", "d"], 2);
    expect(top.map((c) => c.gloss)).toEqual(["b", expect.stringMatching(/c|d/)]);
    expect(topK([0.3, 0.7], ["a", "b"], 5)).toHaveLength(2);
  });
});

describe("SignClassifier with the real ONNX runtime and a tiny known model", () => {
  it("gives the same scores as numpy computed independently", async () => {
    const clf = await SignClassifier.load(bytes, info);
    const got = await clf.logits(input());
    expect(got).toHaveLength(5);
    for (let i = 0; i < 5; i++) expect(got[i]).toBeCloseTo(expected.expected_logits[i], 3);
  });

  it("returns ranked candidates with probabilities for a segment", async () => {
    const clf = await SignClassifier.load(bytes, info);
    const hand = new Float32Array(63).fill(0.5);
    const frames: PackedFrame[] = Array.from({ length: 12 }, () => ({ hands: [hand, null], pose: new Float32Array(21).fill(0.5), face: null }));
    const seg: Segment = { frames, startMs: 1000, endMs: 2200, reason: "rest" };
    const r = await clf.classify(seg, 3);
    expect(r.start).toBe(1000);
    expect(r.end).toBe(2200);
    expect(r.topK).toHaveLength(3);
    expect(r.topK[0].prob).toBeGreaterThanOrEqual(r.topK[1].prob);
    expect(r.topK.reduce((s, c) => s + c.prob, 0)).toBeLessThanOrEqual(1.0001);
    expect(r.inferenceMs).toBeGreaterThanOrEqual(0);
  });

  it("says which model is loaded", async () => {
    expect((await SignClassifier.load(bytes, info)).label).toBe("unknown model (exported date unknown)");
    expect((await SignClassifier.load(bytes, { ...info, name: "cnn_live", exported: "2026-12-13" })).label)
      .toBe("cnn_live (exported 2026-12-13)");
  });

  it("ranks the largest score first", async () => {
    const clf = await SignClassifier.load(bytes, info);
    const r = await clf.classifySequence(input(), 5);
    expect(r.topK[0].gloss).toBe("D"); // logits 2.97, -1.95, 1.98, 3.88, -6.18
    expect(r.topK[4].gloss).toBe("E");
  });

  it("refuses a model with the wrong input size or a wrong class list", async () => {
    await expect(SignClassifier.load(bytes, { ...info, n_frames: 16 })).rejects.toThrow(/expects 16/);
    const clf = await SignClassifier.load(bytes, { ...info, classes: ["only", "two"] });
    await expect(clf.classifySequence(input())).rejects.toThrow(/classes.json/);
  });
});
