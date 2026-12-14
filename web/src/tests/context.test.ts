import { describe, expect, it } from "vitest";
import { ContextModel, type ContextData } from "../core/context";
import { glossesToEnglish } from "../core/translate";
import fixture from "./fixtures/context_parity.json";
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
    expect(glossesToEnglish(["ME", "NEED", "DOCTOR"], phrases)).toEqual({ text: "I need a doctor.", exact: true });
    expect(glossesToEnglish(["YOU", "NAME", "WHAT"], phrases).text).toBe("What is your name?");
  });
  it("falls back to the words themselves and says so", () => {
    expect(glossesToEnglish(["ME", "WANT", "THANK_YOU"], phrases)).toEqual({ text: "Me want thank you.", exact: false });
    expect(glossesToEnglish([], phrases).text).toBe("");
  });
});
