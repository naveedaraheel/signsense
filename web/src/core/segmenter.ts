/**
 * Sign segmenter (FR-4): cuts the live landmark stream into one segment per sign.
 *
 * A sign starts when a hand is visible AND moving; it ends after the hands have been absent or
 * still for `restMs`. Motion is measured as wrist speed in shoulder-widths per second, so it does
 * not depend on how far the signer is from the camera or on the frame rate.
 *
 * Works for signing one word at a time with a short pause between words (the PRD's design).
 * The thresholds are first guesses: TUNE them by watching real signing (see docs/m3_test_notes.md).
 */
import type { PackedFrame } from "./features";

export interface SegmenterConfig {
  /** Hands must be active this long before a sign is considered started. */
  startMs: number;
  /** Hands absent or still for this long ends the sign. Adds directly to the delay before the result. */
  restMs: number;
  /** Segments whose active part is shorter than this are ignored (a hand passing through). */
  minMs: number;
  /** A sign never lasts longer than this; it is cut and classified. */
  maxMs: number;
  /** Wrist speed (shoulder-widths per second) above which a hand counts as moving. */
  motionThreshold: number;
  /** Short flicker of inactivity shorter than this does not reset a pending start. */
  gapMs: number;
  /** Frames kept from before the start, so the beginning of the sign is not cut off. */
  leadFrames: number;
}

export const DEFAULT_SEGMENTER: SegmenterConfig = {
  startMs: 150,
  restMs: 450,
  minMs: 300,
  maxMs: 4000,
  motionThreshold: 0.35,
  gapMs: 250,
  leadFrames: 3,
};

export interface Segment {
  frames: PackedFrame[];
  startMs: number;
  endMs: number;
  reason: "rest" | "max";
}

export type SegmenterState = "idle" | "signing";

/** Counters for diagnosing why a sign was or was not found. */
export interface SegmenterStats {
  frames: number; // frames received
  handFrames: number; // frames with at least one hand detected
  activeFrames: number; // frames where a hand was visible AND moving (or had just appeared)
  maxMotion: number; // fastest wrist speed seen, in shoulder-widths per second
}

interface Item { frame: PackedFrame; t: number; active: boolean }

const FALLBACK_SHOULDER_WIDTH = 0.25;

function wrist(frame: PackedFrame, slot: 0 | 1): [number, number] | null {
  const h = frame.hands[slot];
  return h ? [h[0], h[1]] : null;
}

function shoulderWidth(frame: PackedFrame): number | null {
  const p = frame.pose; // 7 points x 3; shoulders are points 1 and 2
  if (!p) return null;
  const w = Math.hypot(p[3] - p[6], p[4] - p[7]);
  return w > 1e-6 ? w : null;
}

export class Segmenter {
  private items: Item[] = [];
  private prev: { frame: PackedFrame; t: number } | null = null;
  private width = FALLBACK_SHOULDER_WIDTH;
  private runStart: number | null = null; // index in `items` where the current active run began
  private lastActive: number | null = null; // time of the latest active frame
  private _state: SegmenterState = "idle";
  readonly stats: SegmenterStats = { frames: 0, handFrames: 0, activeFrames: 0, maxMotion: 0 };

  constructor(private readonly cfg: SegmenterConfig = DEFAULT_SEGMENTER) {}

  get state(): SegmenterState {
    return this._state;
  }

  reset(): void {
    this.items = [];
    this.prev = null;
    this.runStart = null;
    this.lastActive = null;
    this._state = "idle";
  }

  /** Wrist speed in shoulder-widths per second, or null if no hand can be compared with the last frame. */
  private motion(frame: PackedFrame, t: number): number | null {
    if (!this.prev) return null;
    const dt = (t - this.prev.t) / 1000;
    if (dt <= 0) return null;
    let best: number | null = null;
    for (const s of [0, 1] as const) {
      const a = wrist(this.prev.frame, s);
      const b = wrist(frame, s);
      if (a && b) {
        const v = Math.hypot(a[0] - b[0], a[1] - b[1]) / this.width / dt;
        best = best === null ? v : Math.max(best, v);
      }
    }
    return best;
  }

  /** Feed one frame. Returns a finished segment when a sign has just ended, otherwise null. */
  push(frame: PackedFrame, tMs: number): Segment | null {
    const w = shoulderWidth(frame);
    if (w !== null) this.width = w;
    const anyHand = frame.hands[0] !== null || frame.hands[1] !== null;
    const m = this.motion(frame, tMs);
    // a hand that just appeared (nothing to compare with) counts as movement
    const active = anyHand && (m === null || m >= this.cfg.motionThreshold);
    this.stats.frames++;
    if (anyHand) this.stats.handFrames++;
    if (active) this.stats.activeFrames++;
    if (m !== null && m > this.stats.maxMotion) this.stats.maxMotion = m;
    this.prev = { frame, t: tMs };
    this.items.push({ frame, t: tMs, active });
    if (active) this.lastActive = tMs;

    if (this._state === "idle") return this.pushIdle(tMs, active);
    return this.pushSigning(tMs);
  }

  private pushIdle(tMs: number, active: boolean): Segment | null {
    if (active && this.runStart === null) this.runStart = this.items.length - 1;
    if (this.runStart !== null) {
      const run = this.items[this.runStart];
      if (this.lastActive !== null && tMs - this.lastActive > this.cfg.gapMs) {
        this.runStart = null; // it was a brief flicker, not a sign
      } else if (active && tMs - run.t >= this.cfg.startMs) {
        this._state = "signing";
      }
    }
    // when idle, keep only what could be the lead-in of a sign
    if (this._state === "idle" && this.runStart === null) {
      const keep = this.cfg.leadFrames + 1;
      if (this.items.length > keep) this.items.splice(0, this.items.length - keep);
    }
    return null;
  }

  private pushSigning(tMs: number): Segment | null {
    const startIdx = this.runStart as number;
    const startT = this.items[startIdx].t;
    const resting = this.lastActive !== null && tMs - this.lastActive >= this.cfg.restMs;
    const tooLong = tMs - startT >= this.cfg.maxMs;
    if (!resting && !tooLong) return null;

    const lastActiveT = this.lastActive ?? tMs;
    const from = Math.max(0, startIdx - this.cfg.leadFrames);
    let to = this.items.length;
    if (resting) { // drop most of the resting tail, keep two frames after the last movement
      let lastIdx = this.items.length - 1;
      while (lastIdx > 0 && this.items[lastIdx].t > lastActiveT) lastIdx--;
      to = Math.min(this.items.length, lastIdx + 3);
    }
    const frames = this.items.slice(from, to).map((i) => i.frame);
    const seg: Segment = { frames, startMs: startT, endMs: lastActiveT, reason: resting ? "rest" : "max" };
    const long = lastActiveT - startT >= this.cfg.minMs;

    this.items = [];
    this.runStart = null;
    this.lastActive = null;
    this._state = "idle";
    this.prev = null;
    return long ? seg : null;
  }
}
