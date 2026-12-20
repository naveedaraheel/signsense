import { DEFAULT_PREFS } from "../core/prefs";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import RecognitionPanel from "../components/RecognitionPanel";
import TeachPanel from "../components/TeachPanel";
import { PersonalModel, SEQ_LEN, type EvalResult } from "../core/personal";
import type { ShownResult } from "../core/recogniser";

const classes = ["ME", "NEED", "DOCTOR", "HELP", "BANK"];

function seqFor(word: number, rep: number): Float32Array { // a repeatable pattern per word, plus a little noise
  const v = new Float32Array(SEQ_LEN);
  let a = (word + 1) * 7919, b = rep * 104729 + 13;
  const rnd = (s: number) => { s = (s * 1664525 + 1013904223) >>> 0; return s; };
  for (let i = 0; i < SEQ_LEN; i++) {
    a = rnd(a); b = rnd(b);
    v[i] = (a / 4294967296) * 2 - 1 + ((b / 4294967296) * 2 - 1) * 0.05;
  }
  return v;
}

const teachProps = {
  classes, suggested: ["ME", "NEED"], counts: { ME: 3, NEED: 1 }, ready: true, teachWord: null, onTeach: () => {}, note: null,
  usePersonal: true, onUsePersonal: () => {}, keep: false, onKeep: () => {}, keepError: null, active: false,
  onRemoveLast: () => {}, onRemoveWord: () => {}, onClearAll: () => {}, onCheck: () => {}, checking: false, evaluation: null, gamma: 1,
};

describe("TeachPanel", () => {
  it("lists taught words, says what is missing, and explains that nothing is saved by default", () => {
    const html = renderToStaticMarkup(createElement(TeachPanel, teachProps));
    expect(html).toContain("Teach it my signs");
    expect(html).toContain("3 examples");
    expect(html).toContain("1 example (needs 2)");
    expect(html).toContain("Not saved");
    expect(html).toContain("not video");
  });
  it("cannot record before the camera and model are ready", () => {
    const html = renderToStaticMarkup(createElement(TeachPanel, { ...teachProps, ready: false }));
    expect(html).toMatch(/<button[^>]*disabled[^>]*>Record/);
    expect(html).toContain("Start the camera and wait for the sign model first.");
  });
  it("shows the recording state with the count", () => {
    const html = renderToStaticMarkup(createElement(TeachPanel, { ...teachProps, teachWord: "ME" }));
    expect(html).toContain("Stop recording");
    expect(html).toContain("3 recorded. That is enough");
  });
  it("shows the leave-one-out table and marks the setting in use; says when it did not help", () => {
    const evaluation: EvalResult = { n: 9, words: 3, bestGamma: 2, rows: [
      { gamma: 0, top1: 0.33, top5: 0.67 }, { gamma: 1, top1: 0.56, top5: 0.78 }, { gamma: 2, top1: 0.78, top5: 1 },
    ] };
    const html = renderToStaticMarkup(createElement(TeachPanel, { ...teachProps, active: true, evaluation, gamma: 2 }));
    expect(html).toContain("Model alone");
    expect(html).toContain("strength 2");
    expect(html).toContain("(in use)");
    expect(html).toContain("78%");
    expect(html).toContain("upper estimate");
    const off = renderToStaticMarkup(createElement(TeachPanel, { ...teachProps, active: true, evaluation: { ...evaluation, bestGamma: 0 }, gamma: 0 }));
    expect(off).toContain("did not help");
  });
});

describe("RecognitionPanel with taught signs", () => {
  const personal = new PersonalModel();
  for (const w of [0, 1]) for (const rep of [0, 1, 2]) personal.add(classes[w], seqFor(w, rep));
  // the model hesitates and puts NEED first, but the sign is ME
  const probs = new Float32Array([0.3, 0.4, 0.1, 0.1, 0.1]);
  const result = { start: 0, end: 1000, topK: [{ gloss: "NEED", prob: 0.4 }, { gloss: "ME", prob: 0.3 }], featureMs: 1, inferenceMs: 1,
    probs, classes, seq: seqFor(0, 9), latencyMs: 120, frames: 20 } as unknown as ShownResult;
  const base = {
    model: { kind: "ready" as const }, running: true, signing: false, faceOn: true, results: [result], context: null,
    scenario: "general" as const, onScenario: () => {}, useContext: true, onUseContext: () => {}, sentence: [], handledEnd: null,
    onConfirm: () => {}, onSkip: () => {}, onUndo: () => {}, onClear: () => {},
    words: [], prefs: DEFAULT_PREFS, history: [], onEditWord: () => {}, onFinish: () => {}, onClearHistory: () => {}, taughtVersion: 1, focus: false, onFocus: () => {},
  };
  it("puts the taught word first and tells the user why", () => {
    const html = renderToStaticMarkup(createElement(RecognitionPanel, { ...base, personal, usePersonal: true }));
    expect(html.indexOf("Confirm me,")).toBeGreaterThan(-1);
    expect(html.indexOf("Confirm me,")).toBeLessThan(html.indexOf("Confirm need,"));
    expect(html).toContain("Your taught signs changed the first guess from “need” to “me”");
  });
  it("keeps the model's order when the user switches their signs off", () => {
    const html = renderToStaticMarkup(createElement(RecognitionPanel, { ...base, personal, usePersonal: false }));
    expect(html.indexOf("Confirm need,")).toBeLessThan(html.indexOf("Confirm me,"));
    expect(html).not.toContain("Your taught signs changed");
  });
});
