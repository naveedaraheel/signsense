import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import SettingsBar from "../components/SettingsBar";
import { DEFAULT_PREFS, SCALES, normalise, stepScale } from "../core/prefs";

describe("display settings", () => {
  it("falls back to defaults for anything unexpected", () => {
    expect(normalise(null)).toEqual(DEFAULT_PREFS);
    expect(normalise({ theme: "neon", scale: 9 })).toEqual(DEFAULT_PREFS);
    expect(normalise({ theme: "contrast", scale: 1.5, confidence: 0.4, speechRate: 0.75, history: false }))
      .toEqual({ theme: "contrast", scale: 1.5, confidence: 0.4, speechRate: 0.75, history: false });
    expect(normalise({ confidence: 0.99, speechRate: "fast", history: "yes" })).toEqual(DEFAULT_PREFS);
  });
  it("steps through the sizes and stops at both ends", () => {
    expect(stepScale(1, 1)).toBe(1.125);
    expect(stepScale(1, -1)).toBe(1);
    expect(stepScale(SCALES[SCALES.length - 1], 1)).toBe(SCALES[SCALES.length - 1]);
  });
  it("offers every colour option with a label and shows the current size", () => {
    const html = renderToStaticMarkup(createElement(SettingsBar, { prefs: { ...DEFAULT_PREFS, theme: "dark", scale: 1.25 }, onChange: () => {} }));
    for (const t of ["Same as my device", "Light", "Dark", "High contrast"]) expect(html).toContain(t);
    const checked = html.match(/<input[^>]*type="radio"[^>]*checked[^>]*>/g) ?? [];
    expect(checked).toHaveLength(1);
    expect(checked[0]).toContain('value="dark"');
    expect(html).toContain("125%");
    for (const t of ["Mark a word", "Speech speed", "Keep a list of finished sentences"]) expect(html).toContain(t);
    expect(html).toContain('aria-label="Make text larger"');
  });
});
