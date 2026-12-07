import { describe, expect, it } from "vitest";
import { describeCameraError, isCameraSupported } from "../core/camera";
import {
  describeHands, lightingLabel, lightingStatus, meanLuminance, trackingAdvice,
} from "../core/tracking";

function solid(r: number, g: number, b: number, pixels = 4): Uint8ClampedArray {
  const d = new Uint8ClampedArray(pixels * 4);
  for (let i = 0; i < pixels; i++) d.set([r, g, b, 255], i * 4);
  return d;
}

describe("lighting", () => {
  it("computes mean luminance", () => {
    expect(meanLuminance(solid(0, 0, 0))).toBe(0);
    expect(meanLuminance(solid(255, 255, 255))).toBeCloseTo(255, 3);
    expect(meanLuminance(new Uint8ClampedArray(0))).toBe(0);
  });
  it("classifies dark, ok and bright", () => {
    expect(lightingStatus(20)).toBe("dark");
    expect(lightingStatus(128)).toBe("ok");
    expect(lightingStatus(240)).toBe("bright");
    expect(lightingLabel("dark")).toBe("Too dark");
  });
});

describe("trackingAdvice", () => {
  it("reports lighting problems first", () => {
    expect(trackingAdvice({ hands: 2, pose: true, lighting: "dark" })).toMatch(/dark/i);
    expect(trackingAdvice({ hands: 2, pose: true, lighting: "bright" })).toMatch(/bright/i);
  });
  it("then body, then hands, then OK", () => {
    expect(trackingAdvice({ hands: 0, pose: false, lighting: "ok" })).toMatch(/step back/i);
    expect(trackingAdvice({ hands: 0, pose: true, lighting: "ok" })).toMatch(/raise your hands/i);
    expect(trackingAdvice({ hands: 1, pose: true, lighting: "ok" })).toMatch(/working/i);
  });
  it("describes hand counts in words", () => {
    expect(describeHands(0)).toBe("No hands detected");
    expect(describeHands(1)).toBe("1 hand detected");
    expect(describeHands(2)).toBe("2 hands detected");
  });
});

describe("camera errors", () => {
  it("gives a specific message per error type", () => {
    expect(describeCameraError({ name: "NotAllowedError" })).toMatch(/blocked/i);
    expect(describeCameraError({ name: "NotFoundError" })).toMatch(/no camera/i);
    expect(describeCameraError({ name: "NotReadableError" })).toMatch(/in use/i);
    expect(describeCameraError(new Error("x"))).toMatch(/could not be started/i);
    expect(describeCameraError(null)).toMatch(/could not be started/i);
  });
  it("reports unsupported when there is no navigator (node)", () => {
    expect(isCameraSupported()).toBe(false);
  });
});
