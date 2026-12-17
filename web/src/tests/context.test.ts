import { describe, expect, it } from "vitest";
import { ContextModel, type ContextData } from "../core/context";
import { glossesToEnglish } from "../core/translate";
import fixture from "./fixtures/context_parity.json";
import shipped from "../../public/models/context.json"; // the file the page really loads
import type { Scenario } from "../types";

interface Case { scenario: Scenario; prev: string | null; w: number; penalty: number; probs: number[]; top: [string, number][] }
const fx = fixture as unknown as { context: ContextData; classes: string[]; cases: Case[] };
const model = new ContextModel(fx.context);

describe("context model parity with Python", () => {
  it("has the same strengths Python exported", () => {
    expect(model.defaults).toEqual({ w: fx.context.w, penalty: fx.context.penalty });
  });
  for (const [i, c] of fx.cases.entries()) {
    it(`case ${i}: ${c.scenario}, after ${c.prev ?? "nothing"}, w=${c.w} penalty=${c.penalty}`, () => {
      const got = model.top(c.scenario, c.probs, fx.classes, c.prev, 5, c.w, c.penalty);
      expect(got.map((x) => x.gloss)).toEqual(c.top.map((t) => t[0]));
      got.forEach((x, j) => expect(Math.abs(x.prob - c.top[j][1])).toBeLessThan(1e-5));
    });
  }
});

describe("context model behaviour", () => {
  it("is a probability distribution over the next word, among the setting's own words", () => {
    for (const sc of ["general", "clinic", "bank"] as Scenario[]) {
      for (const prev of [null, "ME", "NOT_A_WORD"]) {
        const sum = fx.context.scenarios[sc].vocab.reduce((s, g) => s + model.prob(sc, g, prev), 0);
        expect(Math.abs(sum - 1)).toBeLessThan(0.02);
      }
    }
  });
  it("moves a word that follows the previous word upwards", () => {
    const flat = new Array(fx.classes.length).fill(1 / fx.classes.length);
    const after = model.top("clinic", flat, fx.classes, "ME", 5, 1, 0).map((c) => c.gloss);
    const plain = model.top("clinic", flat, fx.classes, "ME", 5, 0, 0).map((c) => c.gloss);
    expect(after).toContain("NEED");
    expect(plain).not.toEqual(after);
  });
  it("demotes signs outside the chosen setting", () => {
    const flat = new Array(fx.classes.length).fill(1 / fx.classes.length);
    const clinicOnly = fx.context.scenarios.clinic.vocab.filter((g) => !fx.context.scenarios.bank.vocab.includes(g))[0];
    const bankOnly = fx.context.scenarios.bank.vocab.filter((g) => !fx.context.scenarios.clinic.vocab.includes(g))[0];
    const probs = flat.map((_, i) => (fx.classes[i] === bankOnly ? 0.02 : fx.classes[i] === clinicOnly ? 0.019 : 0.0005));
    const inBank = model.top("bank", probs, fx.classes, null, 1, 0, 3)[0].gloss;
    const inClinic = model.top("clinic", probs, fx.classes, null, 1, 0, 3)[0].gloss;
    expect(inBank).toBe(bankOnly);
    expect(inClinic).toBe(clinicOnly);
  });
});

describe("glossesToEnglish", () => {
  const phrases = model.allPhrases();
  it("uses the phrase library for a known sentence", () => {
    expect(glossesToEnglish(["ME", "NEED", "DOCTOR"], phrases)).toEqual({ text: "I need a doctor.", exact: true, source: "library" });
    expect(glossesToEnglish(["YOU", "NAME", "WHAT"], phrases).text).toBe("What is your name?");
  });
  it("falls back to the words themselves and says so", () => {
    expect(glossesToEnglish(["ME", "WANT", "THANK_YOU"], phrases)).toEqual({ text: "Me want thank you.", exact: false, source: "words" });
    expect(glossesToEnglish([], phrases).text).toBe("");
  });
});

describe("gloss to English for phrases that are not in the library", () => {
  const phrases = new ContextModel(shipped as unknown as ContextData).allPhrases();
  const say = (g: string) => glossesToEnglish(g.split(" "), phrases);
  it("every library phrase translates to its own English", () => {
    for (const p of phrases) expect(glossesToEnglish(p.gloss, phrases)).toEqual({ text: p.english, exact: true, source: "library" });
  });
  it("knows the new library phrases", () => {
    expect(say("ME EYE PAIN").text).toBe("My eye hurts.");
    expect(say("ME NEED NURSE").text).toBe("I need a nurse.");
    expect(say("BANK OPEN WHEN")).toEqual({ text: "When does the bank open?", exact: true, source: "library" });
  });
  it("builds safe sentences from rules", () => {
    expect(say("ME KNEE PAIN")).toEqual({ text: "My knee hurts.", exact: false, source: "rules" });
    expect(say("ME TIRED").text).toBe("I am tired.");
    expect(say("ME WANT SLEEP").text).toBe("I want to sleep.");
    expect(say("ME NEED PHONE").text).toBe("I need a phone.");
    expect(say("ME WANT COFFEE").text).toBe("I want coffee.");
    expect(say("RESTROOM WHERE").text).toBe("Where is the restroom?");
  });
  it("does not guess when a pattern does not clearly apply", () => {
    for (const g of ["ME WANT THANK_YOU", "ME NEED WHERE", "ME NEED YOU", "ME EYE", "YOU TIRED", "ME COLD"]) {
      expect(say(g).source).not.toBe("rules");
    }
    expect(say("ME WANT THANK_YOU")).toEqual({ text: "Me want thank you.", exact: false, source: "words" });
  });
});

describe("focus on phrase words", () => {
  const live = new ContextModel(shipped as unknown as ContextData);
  const classes = fx.classes;
  /** probabilities with a chosen word first, a chosen word second, and a little on everything else */
  const probsWith = (first: string, second: string) => {
    const p = classes.map(() => 0.001);
    p[classes.indexOf(first)] = 0.5; p[classes.indexOf(second)] = 0.4;
    return p;
  };
  const generalWords = new Set(live.focusWords("general"));
  const outside = classes.find((g) => !generalWords.has(g) && g !== "BANK")!;
  const inside = [...generalWords].find((g) => classes.includes(g) && g !== "ME")!;

  it("uses only words that appear in that setting's phrases", () => {
    const all = new Set(live.allPhrases().flatMap((p) => p.gloss));
    for (const g of live.focusWords("clinic")) expect(all.has(g)).toBe(true);
    expect(live.focusWords("general").length).toBeLessThan(classes.length / 4);
  });
  it("changes nothing when focus is off, so the Python parity is untouched", () => {
    const base = live.top("general", probsWith(outside, inside), classes, null, 5, 0, 0); // w 0, penalty 0: the model's own order
    expect(base[0].gloss).toBe(outside);
  });
  it("puts a phrase word ahead of a close outside word", () => {
    const top = live.top("general", probsWith(outside, inside), classes, null, 5, 0, 0, {});
    expect(top[0].gloss).toBe(inside);
  });
  it("still lets a very confident outside word win", () => {
    const p = classes.map(() => 0.0001);
    p[classes.indexOf(outside)] = 0.99; p[classes.indexOf(inside)] = 0.0005;
    expect(live.top("general", p, classes, null, 5, 0, 0, {})[0].gloss).toBe(outside);
  });
  it("always allows extra words such as taught ones", () => {
    const top = live.top("general", probsWith(outside, inside), classes, null, 5, 0, 0, { extra: [outside] });
    expect(top[0].gloss).toBe(outside);
  });
  it("keeps the probabilities summing to one", () => {
    const top = live.top("general", probsWith(outside, inside), classes, null, classes.length, 0, 0, {});
    expect(top.reduce((s, c) => s + c.prob, 0)).toBeCloseTo(1, 6);
  });
});

