import { describe, expect, it } from "vitest";
import {
  MemoryBackend, MIN_SAMPLES, PersonalModel, SEQ_LEN, adjustProbs, distanceMatrix, estimateTau, evaluatePersonal, rmsDistance,
  type Sample,
} from "../core/personal";

function rng(seed: number) { // small deterministic random numbers
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
/** A "sign": a fixed pattern per word, plus a little noise per repetition. */
function pattern(word: number): Float32Array {
  const r = rng(1000 + word), v = new Float32Array(SEQ_LEN);
  for (let i = 0; i < v.length; i++) v[i] = r() * 2 - 1;
  return v;
}
function repeat(word: number, rep: number, noise = 0.05): Float32Array {
  const base = pattern(word), r = rng(word * 100 + rep + 7), v = new Float32Array(SEQ_LEN);
  for (let i = 0; i < v.length; i++) v[i] = base[i] + (r() * 2 - 1) * noise;
  return v;
}
const classes = ["AA", "BB", "CC", "DD", "EE"];
const flat = () => new Array(classes.length).fill(1 / classes.length);

describe("distance and tau", () => {
  it("is zero for identical sequences and the RMS otherwise", () => {
    const a = new Float32Array(SEQ_LEN), b = new Float32Array(SEQ_LEN).fill(2);
    expect(rmsDistance(a, a)).toBe(0);
    expect(rmsDistance(a, b)).toBeCloseTo(2, 6);
  });
  it("tau is the typical distance between repetitions of the same word", () => {
    const samples: Sample[] = [0, 1].flatMap((w) => [0, 1, 2].map((rep) => ({ gloss: classes[w], seq: repeat(w, rep) })));
    const tau = estimateTau(distanceMatrix(samples), samples.map((s) => s.gloss));
    expect(tau).toBeGreaterThan(0.01);
    expect(tau).toBeLessThan(0.2); // repetitions are close; different words are about 0.8 apart
  });
  it("falls back to 1 when there is nothing to measure", () => {
    expect(estimateTau([], [])).toBe(1);
  });
});

describe("adjustProbs", () => {
  it("returns the model's probabilities when no word has been taught or gamma is 0", () => {
    const p = [0.1, 0.2, 0.3, 0.2, 0.2];
    expect(Array.from(adjustProbs(p, classes, new Map(), 1, 1))).toEqual(p.map((x) => Math.fround(x)));
    expect(Array.from(adjustProbs(p, classes, new Map([["AA", 0.1]]), 1, 0))).toEqual(p.map((x) => Math.fround(x)));
  });
  it("raises a close taught word, lowers a far one, and leaves a sum of 1", () => {
    const out = adjustProbs(flat(), classes, new Map([["AA", 0.1], ["BB", 2]]), 0.5, 1);
    expect(out[0]).toBeGreaterThan(out[2]);
    expect(out[1]).toBeLessThan(out[2]);
    expect(out.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 5);
  });
  it("does not change the order of words that were not taught", () => {
    const out = adjustProbs([0.1, 0.1, 0.4, 0.3, 0.1], classes, new Map([["AA", 0.1], ["BB", 2]]), 0.5, 2);
    expect(out[2]).toBeGreaterThan(out[3]);
    expect(out[3]).toBeGreaterThan(out[4]);
  });
  it("with a single taught word nothing moves (there is nothing to compare it with)", () => {
    const out = adjustProbs(flat(), classes, new Map([["AA", 0.1]]), 0.5, 2);
    out.forEach((x) => expect(x).toBeCloseTo(0.2, 6));
  });
});

describe("PersonalModel", () => {
  const taught = () => {
    const m = new PersonalModel();
    for (const w of [0, 1]) for (const rep of [0, 1, 2]) m.add(classes[w], repeat(w, rep));
    return m;
  };
  it("is inactive until two words have enough examples", () => {
    const m = new PersonalModel();
    expect(m.active).toBe(false);
    for (let i = 0; i < MIN_SAMPLES; i++) m.add("AA", repeat(0, i));
    expect(m.active).toBe(false);
    for (let i = 0; i < MIN_SAMPLES; i++) m.add("BB", repeat(1, i));
    expect(m.active).toBe(true);
    expect(m.counts()).toEqual({ AA: 2, BB: 2 });
  });
  it("rejects a sequence of the wrong size", () => {
    expect(() => new PersonalModel().add("AA", new Float32Array(10))).toThrow(/Expected/);
  });
  it("brings the right word to the top when the model hesitates, without changing its input", () => {
    const m = taught();
    const probs = [0.3, 0.4, 0.1, 0.1, 0.1]; // the model prefers BB, but the sign is AA
    const copy = [...probs];
    const out = m.adjust(probs, classes, repeat(0, 9));
    expect(classes[out.indexOf(Math.max(...out))]).toBe("AA");
    expect(probs).toEqual(copy);
    const out2 = m.adjust([0.4, 0.3, 0.1, 0.1, 0.1], classes, repeat(1, 9)); // now the sign is BB
    expect(classes[out2.indexOf(Math.max(...out2))]).toBe("BB");
  });
  it("leaves probabilities alone while inactive", () => {
    const m = new PersonalModel();
    m.add("AA", repeat(0, 0));
    expect(Array.from(m.adjust(flat(), classes, repeat(0, 1)))).toEqual(flat().map((x) => Math.fround(x)));
  });
  it("can remove one example, one word, or everything", () => {
    const m = taught();
    m.removeLast("AA"); expect(m.counts().AA).toBe(2);
    m.removeWord("AA"); expect(m.counts()).toEqual({ BB: 3 });
    m.clear(); expect(m.size).toBe(0);
  });
  it("round-trips through a storage backend", async () => {
    const m = taught(), store = new MemoryBackend();
    await store.save(m.all());
    const m2 = new PersonalModel();
    m2.replaceAll(await store.load());
    expect(m2.counts()).toEqual(m.counts());
    await store.clear();
    expect(await store.load()).toEqual([]);
  });
});

describe("evaluatePersonal (leave-one-out)", () => {
  const build = (n: number, reps = 3) => {
    const samples: Sample[] = [];
    for (let w = 0; w < n; w++) for (let rep = 0; rep < reps; rep++) samples.push({ gloss: classes[w], seq: repeat(w, rep) });
    return samples;
  };
  it("shows a gain when the model is often wrong but the user's signs are consistent", () => {
    const samples = build(4);
    const probs = samples.map((s) => { // the right word gets 0.25 and one wrong word gets 0.4
      const p = new Array(classes.length).fill(0.1); const right = classes.indexOf(s.gloss);
      p[right] = 0.25; p[(right + 1) % 4] = 0.4; return p;
    });
    const ev = evaluatePersonal(samples, probs, classes);
    expect(ev.rows[0].gamma).toBe(0);
    expect(ev.rows[0].top1).toBe(0);
    expect(Math.max(...ev.rows.map((r) => r.top1))).toBe(1);
    expect(ev.bestGamma).toBeGreaterThan(0);
  });
  it("does not claim a gain when the model is already right (ties go to no personalisation)", () => {
    const samples = build(3);
    const probs = samples.map((s) => { const p = new Array(classes.length).fill(0.05); p[classes.indexOf(s.gloss)] = 0.8; return p; });
    expect(evaluatePersonal(samples, probs, classes).bestGamma).toBe(0);
  });
  it("never matches an example with itself", () => {
    // one example per word: after leaving one out, only the OTHER word is left, so nothing can change
    const samples = build(2, 1);
    const probs = samples.map((s) => { const p = new Array(classes.length).fill(0.1); p[classes.indexOf(s.gloss)] = 0.2; p[classes.indexOf(s.gloss) === 0 ? 1 : 0] = 0.5; return p; });
    const ev = evaluatePersonal(samples, probs, classes);
    for (const r of ev.rows) { expect(r.top1).toBe(ev.rows[0].top1); expect(r.top1).toBe(0); }
  });
  it("reports the number of examples and words", () => {
    const ev = evaluatePersonal(build(3), build(3).map(() => flat()), classes);
    expect(ev.n).toBe(9);
    expect(ev.words).toBe(3);
  });
});
