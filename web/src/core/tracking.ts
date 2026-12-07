/** Tracking status logic for FR-3 (hands detected or not, lighting warning). Pure functions. */

export type Lighting = "ok" | "dark" | "bright";

// First-guess thresholds on 0-255 brightness. TUNE these with real webcams (M1a test notes).
export const DARK_BELOW = 60;
export const BRIGHT_ABOVE = 210;

/** Mean brightness (0-255) of RGBA pixel data, using the standard luma weights. */
export function meanLuminance(rgba: Uint8ClampedArray): number {
  const pixels = Math.floor(rgba.length / 4);
  if (pixels === 0) return 0;
  let sum = 0;
  for (let i = 0; i < pixels * 4; i += 4) {
    sum += 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2];
  }
  return sum / pixels;
}

export function lightingStatus(luminance: number): Lighting {
  if (luminance < DARK_BELOW) return "dark";
  if (luminance > BRIGHT_ABOVE) return "bright";
  return "ok";
}

export interface TrackingInput {
  hands: number; // 0, 1 or 2
  pose: boolean;
  lighting: Lighting;
}

export function describeHands(count: number): string {
  if (count <= 0) return "No hands detected";
  return count === 1 ? "1 hand detected" : "2 hands detected";
}

export function lightingLabel(l: Lighting): string {
  return l === "ok" ? "Lighting is good" : l === "dark" ? "Too dark" : "Too bright";
}

/** One actionable sentence telling the person what to fix first. */
export function trackingAdvice(t: TrackingInput): string {
  if (t.lighting === "dark") return "Too dark. Face a light source or turn on a lamp.";
  if (t.lighting === "bright") return "Too bright. Avoid a bright window or light behind you.";
  if (!t.pose) return "Step back so your head and shoulders are visible.";
  if (t.hands === 0) return "Raise your hands into view.";
  return "Tracking is working.";
}
