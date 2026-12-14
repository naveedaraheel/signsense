/**
 * Glue between the live landmark stream and the sign classifier:
 * frames in -> segmenter -> classifier -> a result per sign (FR-4, FR-5).
 */
import { getAssets } from "./assets";
import { SignClassifier, type ModelInfo, type TimedResult } from "./classifier";
import { ContextModel, type ContextData } from "./context";
import { packFrame, type RawFrame } from "./features";
import { Segmenter, type Segment, type SegmenterConfig, type SegmenterState } from "./segmenter";

export interface ShownResult extends TimedResult {
  /** Milliseconds from the last movement of the sign to this result being ready (NFR-1: under 1000). */
  latencyMs: number;
  /** Number of video frames the sign was made of. */
  frames: number;
}

export class Recogniser {
  private readonly segmenter: Segmenter;
  private classifier: SignClassifier | null = null;
  private queue: Promise<void> = Promise.resolve();

  constructor(
    private readonly onResult: (r: ShownResult) => void,
    private readonly onError: (e: unknown) => void,
    cfg?: SegmenterConfig,
    private readonly now: () => number = () => performance.now(),
  ) {
    this.segmenter = new Segmenter(cfg);
  }

  setClassifier(c: SignClassifier): void { this.classifier = c; }
  get ready(): boolean { return this.classifier !== null; }
  get state(): SegmenterState { return this.segmenter.state; }
  reset(): void { this.segmenter.reset(); }

  /** Call once per processed camera frame. tMs must be on the same clock as `now` (performance.now()). */
  push(raw: RawFrame, tMs: number): void {
    if (!this.classifier) return; // nothing to classify with yet
    const seg = this.segmenter.push(packFrame(raw), tMs);
    if (seg) this.enqueue(seg);
  }

  private enqueue(seg: Segment): void {
    // one sign at a time, in the order they were signed
    this.queue = this.queue.then(async () => {
      try {
        const r = await (this.classifier as SignClassifier).classify(seg);
        this.onResult({ ...r, latencyMs: this.now() - seg.endMs, frames: seg.frames.length });
      } catch (e) {
        this.onError(e);
      }
    });
  }
}

/** Downloads the context data (setting words, sentence statistics, phrase library). Browser only. */
export async function loadContext(base: string = import.meta.env.BASE_URL): Promise<ContextModel> {
  const res = await fetch(`${base}models/context.json`);
  if (!res.ok) throw new Error(`context.json was not found (HTTP ${res.status})`);
  return new ContextModel((await res.json()) as ContextData);
}

/** Downloads the model and its class list from the site's own /models folder (browser only). */
export async function loadClassifier(base: string = import.meta.env.BASE_URL): Promise<SignClassifier> {
  const res = await fetch(`${base}models/classes.json`);
  if (!res.ok) throw new Error(`classes.json was not found (HTTP ${res.status})`);
  const info = (await res.json()) as ModelInfo;
  return SignClassifier.load(`${base}models/sign_model.onnx`, info, (await getAssets()).ortWasmPaths);
}
