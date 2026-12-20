import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it } from "vitest";
import PrivacyNotice from "../components/PrivacyNotice";
import { DEFAULT_PREFS, loadPrefs, loadRemember, savePrefs, setRemember } from "../core/prefs";
import { MAX_TURNS, addWord, finishTurn, isUnsure, removeAt, replaceAt, type Word } from "../core/sentence";

const w = (gloss: string, prob: number, alts: [string, number][] = []): Word => ({ gloss, prob, alts: [{ gloss, prob }, ...alts.map(([g, p]) => ({ gloss: g, prob: p }))] });

describe("sentence words", () => {
  it("marks words below the chosen confidence as unsure", () => {
    expect(isUnsure(w("ME", 0.25), 0.3)).toBe(true);
    expect(isUnsure(w("ME", 0.3), 0.3)).toBe(false);
  });
  it("adds, removes and swaps words without changing the others", () => {
    let ws = addWord(addWord([], w("ME", 0.8)), w("KNEE", 0.2, [["KNIFE", 0.15], ["PAIN", 0.1]]));
    ws = replaceAt(ws, 1, "PAIN");
    expect(ws.map((x) => [x.gloss, x.prob])).toEqual([["ME", 0.8], ["PAIN", 0.1]]);
    expect(replaceAt(ws, 1, "NOT_AN_ALTERNATIVE")).toBe(ws);
    expect(removeAt(ws, 0).map((x) => x.gloss)).toEqual(["PAIN"]);
  });
});

describe("conversation history", () => {
  it("keeps only the last turns, newest last, and ignores empty sentences", () => {
    let h = finishTurn([], [], "", 0);
    expect(h).toEqual([]);
    for (let i = 0; i < MAX_TURNS + 3; i++) h = finishTurn(h, [w("ME", 1)], `turn ${i}`, i);
    expect(h).toHaveLength(MAX_TURNS);
    expect(h[0].english).toBe("turn 3");
    expect(h[h.length - 1].english).toBe(`turn ${MAX_TURNS + 2}`);
  });
});

describe("consent and saving (FR-22)", () => {
  const store: Record<string, string> = {};
  const fake = { getItem: (k: string) => store[k] ?? null, setItem: (k: string, v: string) => { store[k] = v; }, removeItem: (k: string) => { delete store[k]; } };
  const g = globalThis as unknown as { localStorage?: typeof fake };
  afterEach(() => { for (const k of Object.keys(store)) delete store[k]; delete g.localStorage; });

  it("stores nothing until the person agrees", () => {
    g.localStorage = fake;
    savePrefs({ ...DEFAULT_PREFS, scale: 1.5 });
    expect(store).toEqual({});
    expect(loadPrefs()).toEqual(DEFAULT_PREFS);
  });
  it("saves settings after agreeing, and deletes everything when the choice is withdrawn", () => {
    g.localStorage = fake;
    setRemember(true, { ...DEFAULT_PREFS, scale: 1.5 });
    expect(loadRemember()).toBe(true);
    expect(loadPrefs().scale).toBe(1.5);
    setRemember(false, DEFAULT_PREFS);
    expect(store).toEqual({});
  });
  it("does not break when storage is blocked", () => {
    expect(loadRemember()).toBe(false);
    expect(() => setRemember(true, DEFAULT_PREFS)).not.toThrow();
  });
  it("the notice says what is and is not stored, and the limits of the tool", () => {
    const html = renderToStaticMarkup(createElement(PrivacyNotice, { open: true, remember: false, onDone: () => {} }));
    for (const t of ["stays on this device", "No account, no analytics", "Nothing is saved unless you choose", "not a replacement for a human interpreter", "I understand, continue"]) expect(html).toContain(t);
    expect(html).not.toMatch(/<input[^>]*checked/);
  });
});
