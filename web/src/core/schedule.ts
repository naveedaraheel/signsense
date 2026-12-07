/**
 * Frame scheduling: the hand model runs every frame (it matters most for signs and moves fastest),
 * the body model less often, the face model least often. Skipped models reuse their last result.
 * Chosen from measurements on an HP EliteBook 840 G6 (hands 85 ms, body 40 ms, face 46 ms per frame).
 */
export interface Cadence { hands: number; pose: number; face: number }

export const CADENCE: Cadence = { hands: 1, pose: 2, face: 6 };

/** True when a model that runs every `every` frames is due on frame number `frame`. */
export function isDue(frame: number, every: number): boolean {
  return every <= 1 || frame % every === 0;
}
