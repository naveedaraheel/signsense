import { describe, expect, it } from "vitest";
import { CADENCE, isDue } from "../core/schedule";

describe("isDue", () => {
  it("runs every frame when every is 1 (or invalid)", () => {
    for (let f = 0; f < 5; f++) expect(isDue(f, 1)).toBe(true);
    expect(isDue(3, 0)).toBe(true);
  });
  it("runs every Nth frame", () => {
    const due = (n: number) => [...Array(12).keys()].filter((f) => isDue(f, n));
    expect(due(2)).toEqual([0, 2, 4, 6, 8, 10]);
    expect(due(6)).toEqual([0, 6]);
  });
  it("keeps hands on every frame", () => {
    expect(CADENCE.hands).toBe(1);
  });
});
