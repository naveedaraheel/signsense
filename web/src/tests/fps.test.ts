import { describe, expect, it } from "vitest";
import { Ema, FpsMeter } from "../core/fps";

describe("FpsMeter", () => {
  it("returns 0 before two frames", () => {
    const m = new FpsMeter();
    expect(m.fps).toBe(0);
    m.tick(0);
    expect(m.fps).toBe(0);
  });

  it("measures 20 FPS for frames 50 ms apart", () => {
    const m = new FpsMeter();
    for (let i = 0; i < 40; i++) m.tick(i * 50);
    expect(m.fps).toBeCloseTo(20, 5);
  });

  it("only uses the recent window and can reset", () => {
    const m = new FpsMeter(10);
    for (let i = 0; i < 10; i++) m.tick(i * 1000); // slow: 1 FPS
    for (let i = 0; i < 10; i++) m.tick(10_000 + i * 100); // fast: 10 FPS
    expect(m.fps).toBeCloseTo(10, 5);
    m.reset();
    expect(m.fps).toBe(0);
  });
});

describe("Ema", () => {
  it("starts at the first value and then moves smoothly toward new ones", () => {
    const e = new Ema(0.5);
    expect(e.update(10)).toBe(10);
    expect(e.update(20)).toBe(15);
    expect(e.update(15)).toBe(15);
  });
});
