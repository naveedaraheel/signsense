import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { SignClassifier, type ModelInfo } from "../core/classifier";
import type { RawFrame } from "../core/features";
import { Recogniser, type ShownResult } from "../core/recogniser";
import expected from "./fixtures/tiny_expected.json";

const bytes = new Uint8Array(readFileSync(new URL("./fixtures/tiny_model.onnx", import.meta.url)));
const info: ModelInfo = { classes: expected.classes, n_frames: 32, n_features: 224, input: "landmarks", output: "logits" };

const pts = (x: number, y: number) => Array.from({ length: 21 }, () => ({ x, y, z: 0 }));
function body() {
  const p = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  p[11] = { x: 0.4, y: 0.5, z: 0 }; // shoulders, 0.2 apart
  p[12] = { x: 0.6, y: 0.5, z: 0 };
  return p;
}
const frame = (hand: [number, number] | null): RawFrame => ({
  hands: hand ? [pts(hand[0], hand[1])] : [], handedness: hand ? ["Left"] : [], pose: body(), face: null,
});

describe("Recogniser", () => {
  it("turns a signed movement into one ranked result, with its delay", async () => {
    const results: ShownResult[] = [];
    const errors: unknown[] = [];
    let clock = 0;
    const rec = new Recogniser((r) => results.push(r), (e) => errors.push(e), undefined, () => clock);
    rec.push(frame(null), 0); // ignored until a model is attached
    expect(rec.ready).toBe(false);
    rec.setClassifier(await SignClassifier.load(bytes, info));

    const script: (RawFrame)[] = [
      ...Array.from({ length: 5 }, () => frame(null)),
      ...Array.from({ length: 14 }, (_, i) => frame([0.5 + (i % 2 ? 0.1 : 0), 0.4])),
      ...Array.from({ length: 12 }, () => frame(null)),
    ];
    script.forEach((f, i) => { clock = i * 100; rec.push(f, i * 100); });
    expect(rec.state).toBe("idle");
    await new Promise((r) => setTimeout(r, 200)); // let the classifier finish

    expect(errors).toEqual([]);
    expect(results).toHaveLength(1);
    const r = results[0];
    expect(r.topK).toHaveLength(5);
    expect(r.topK[0].prob).toBeGreaterThanOrEqual(r.topK[4].prob);
    expect(r.frames).toBeGreaterThan(10);
    expect(r.latencyMs).toBeGreaterThanOrEqual(0);
    expect(r.featureMs).toBeGreaterThanOrEqual(0);
  });

  it("reports a classifier failure instead of crashing the stream", async () => {
    const errors: unknown[] = [];
    const rec = new Recogniser(() => {}, (e) => errors.push(e));
    const clf = await SignClassifier.load(bytes, { ...info, classes: ["only", "two"] }); // wrong class count
    rec.setClassifier(clf);
    const script = [...Array.from({ length: 5 }, () => frame(null)),
      ...Array.from({ length: 14 }, (_, i) => frame([0.5 + (i % 2 ? 0.1 : 0), 0.4])),
      ...Array.from({ length: 12 }, () => frame(null))];
    script.forEach((f, i) => rec.push(f, i * 100));
    await new Promise((r) => setTimeout(r, 200));
    expect(errors).toHaveLength(1);
  });
});
