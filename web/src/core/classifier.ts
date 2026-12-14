/**
 * Sign classifier (FR-5): runs the exported ONNX model in the browser and returns the top-k signs
 * with probabilities. Nothing leaves the device; only the model file is downloaded.
 */
import * as ort from "onnxruntime-web/wasm";
import type { SegmentResult, SignCandidate } from "../types";
import { N_FRAMES, N_SEQ_FEATURES, buildSequence } from "./features";
import type { Segment } from "./segmenter";

/** Keep equal to the installed onnxruntime-web version in package.json. */
export const ORT_VERSION = "1.31.1";
export const ORT_WASM_PATHS = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

/** What ml/src/export_onnx.py writes to classes.json. */
export interface ModelInfo {
  /** Which trained model this is (written by ml/src/export_onnx.py). */
  name?: string;
  exported?: string;
  classes: string[];
  n_frames: number;
  n_features: number;
  input: string;
  output: string;
}

export interface TimedResult extends SegmentResult {
  featureMs: number;
  inferenceMs: number;
  /** The model's probability for every sign (same order as `classes`), for context re-ranking. */
  probs: Float32Array;
  classes: string[];
}

export function softmax(logits: ArrayLike<number>): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i]);
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) { out[i] = Math.exp(logits[i] - max); sum += out[i]; }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

export function topK(probs: ArrayLike<number>, classes: string[], k = 5): SignCandidate[] {
  return Array.from({ length: probs.length }, (_, i) => i)
    .sort((a, b) => probs[b] - probs[a])
    .slice(0, Math.min(k, probs.length))
    .map((i) => ({ gloss: classes[i], prob: probs[i] }));
}

export class SignClassifier {
  private constructor(private readonly session: ort.InferenceSession, private readonly info: ModelInfo) {}

  /** Which model is loaded, for labelling test results. */
  get label(): string {
    return `${this.info.name ?? "unknown model"} (exported ${this.info.exported ?? "date unknown"})`;
  }

  /** `model` is a URL or the file's bytes. `wasmPaths` tells the runtime where its .wasm files are. */
  static async load(model: string | Uint8Array, info: ModelInfo, wasmPaths?: string): Promise<SignClassifier> {
    if (info.n_frames !== N_FRAMES || info.n_features !== N_SEQ_FEATURES) {
      throw new Error(
        `The model expects ${info.n_frames} x ${info.n_features} input but this app builds ${N_FRAMES} x ${N_SEQ_FEATURES}. ` +
        "Re-export the model with the matching code.");
    }
    if (wasmPaths) ort.env.wasm.wasmPaths = wasmPaths;
    ort.env.wasm.numThreads = 1; // multi-threading needs special page headers that GitHub Pages cannot set
    const session = await ort.InferenceSession.create(model as string, { executionProviders: ["wasm"] });
    return new SignClassifier(session, info);
  }

  /** Classify an already-built (N_FRAMES x N_SEQ_FEATURES) sequence. Returns top-k and the run time. */
  get classes(): string[] {
    return this.info.classes;
  }

  async classifySequence(seq: Float32Array, k = 5): Promise<{ topK: SignCandidate[]; inferenceMs: number; probs: Float32Array }> {
    if (seq.length !== N_FRAMES * N_SEQ_FEATURES) throw new Error(`Expected ${N_FRAMES * N_SEQ_FEATURES} numbers, got ${seq.length}`);
    const t0 = performance.now();
    const input = new ort.Tensor("float32", seq, [1, N_FRAMES, N_SEQ_FEATURES]);
    const out = await this.session.run({ [this.info.input]: input });
    const logits = out[this.info.output].data as Float32Array;
    if (logits.length !== this.info.classes.length) {
      throw new Error(`The model returned ${logits.length} scores but classes.json lists ${this.info.classes.length} signs.`);
    }
    const probs = softmax(logits);
    return { topK: topK(probs, this.info.classes, k), inferenceMs: performance.now() - t0, probs };
  }

  async classify(segment: Segment, k = 5): Promise<TimedResult> {
    const t0 = performance.now();
    const seq = buildSequence(segment.frames);
    const featureMs = performance.now() - t0;
    const { topK: top, inferenceMs, probs } = await this.classifySequence(seq, k);
    return { start: segment.startMs, end: segment.endMs, topK: top, featureMs, inferenceMs, probs, classes: this.info.classes };
  }

  /** Raw scores, for tests. */
  async logits(seq: Float32Array): Promise<Float32Array> {
    const out = await this.session.run({ [this.info.input]: new ort.Tensor("float32", seq, [1, N_FRAMES, N_SEQ_FEATURES]) });
    return out[this.info.output].data as Float32Array;
  }
}
