import { describe, expect, it } from "vitest";
import type { Scenario, UserSettings } from "../types";

describe("types", () => {
  it("accepts the documented scenarios and default settings", () => {
    const scenarios: Scenario[] = ["general", "clinic", "bank"];
    const s: UserSettings = {
      textScale: 1, theme: "light", dominantHand: "right",
      confidenceThreshold: 0.6, saveHistory: false, speechRate: 1,
    };
    expect(scenarios).toHaveLength(3);
    expect(s.saveHistory).toBe(false); // nothing stored unless user opts in (FR-22)
  });
});
