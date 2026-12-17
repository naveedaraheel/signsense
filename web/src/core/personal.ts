/**
 * Personalisation (FR-19): "teach it my signs".
 *
 * The user records a few examples of a word. Each example is the same 32 x 224 feature sequence the
 * model sees (hand, body and face numbers; never video). When a new sign arrives, its distance to the
 * stored examples of each taught word nudges that word's probability up or down:
 *
 *   log p'(g) = log p_model(g) + gamma * ( -d_g / tau  -  mean over taught words of ( -d / tau ) )
 *
 * d_g is the RMS distance to the nearest stored example of g. tau is the typical distance between two
 * examples of the SAME word (measured on the user's own recordings), so the score does not depend on
 * the units of the features. Words that were not taught are not changed.
 *
 * Nothing here is trained: the model file stays as it is. The strength gamma is chosen by the
 * leave-one-out check below, on the user's own recordings (see evaluatePersonal).
 */
import { N_FRAMES, N_SEQ_FEATURES } from "./features";

export const SEQ_LEN = N_FRAMES * N_SEQ_FEATURES;
/** A taught word needs at least this many examples before it is used (so tau can be measured). */
export const MIN_SAMPLES = 2;
export const RECOMMENDED_SAMPLES = 3;
export const GAMMAS = [0, 1, 2, 4] as const;
export const DEFAULT_GAMMA = 1;

export interface Sample { gloss: string; seq: Float32Array }

/** Where examples are kept. The page uses IndexedDB (only if the user opts in); tests use memory. */
export interface PersonalBackend {
  load(): Promise<Sample[]>;
  save(samples: Sample[]): Promise<void>;
  clear(): Promise<void>;
}

export class MemoryBackend implements PersonalBackend {
  private data: Sample[] = [];
  async load(): Promise<Sample[]> { return this.data.map((s) => ({ gloss: s.gloss, seq: s.seq.slice() })); }
  async save(samples: Sample[]): Promise<void> { this.data = samples.map((s) => ({ gloss: s.gloss, seq: s.seq.slice() })); }
  async clear(): Promise<void> { this.data = []; }
}

/** Root-mean-square difference between two sequences. */
export function rmsDistance(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; sum += d * d; }
  return Math.sqrt(sum / a.length);
}

function median(xs: number[]): number {
  if (!xs.length) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** All pairwise distances. n is small (tens), so n^2 * 7168 is fine. */
export function distanceMatrix(samples: Sample[]): number[][] {
  const n = samples.length;
  const D = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) D[i][j] = D[j][i] = rmsDistance(samples[i].seq, samples[j].seq);
  return D;
}

/**
 * tau: the median, over examples, of the distance to the nearest OTHER example of the same word.
 * `skip` leaves one example out entirely (for the leave-one-out check). Falls back to the median of
 * all distances when no word has two usable examples, and to 1 if there is nothing at all.
 */
export function estimateTau(D: number[][], glosses: string[], skip = -1): number {
  const nearest: number[] = [];
  const all: number[] = [];
  for (let k = 0; k < glosses.length; k++) {
    if (k === skip) continue;
    let best = Infinity;
    for (let m = 0; m < glosses.length; m++) {
      if (m === k || m === skip) continue;
      all.push(D[k][m]);
      if (glosses[m] === glosses[k] && D[k][m] < best) best = D[k][m];
    }
    if (best < Infinity) nearest.push(best);
  }
  const t = nearest.length ? median(nearest) : median(all);
  return Number.isFinite(t) && t > 0 ? t : 1;
}

/** Apply the formula above. `nearest` maps each taught word to its distance d_g. */
export function adjustProbs(
  probs: ArrayLike<number>, classes: string[], nearest: Map<string, number>, tau: number, gamma: number,
): Float32Array {
  const out = new Float32Array(classes.length);
  if (gamma === 0 || nearest.size === 0 || !(tau > 0)) { for (let i = 0; i < out.length; i++) out[i] = probs[i]; return out; }
  let mean = 0;
  for (const d of nearest.values()) mean += -d / tau;
  mean /= nearest.size;
  const logs = new Float64Array(classes.length);
  let max = -Infinity;
  for (let i = 0; i < classes.length; i++) {
    const d = nearest.get(classes[i]);
    logs[i] = Math.log(Math.max(probs[i], 1e-9)) + (d === undefined ? 0 : gamma * (-d / tau - mean));
    if (logs[i] > max) max = logs[i];
  }
  let sum = 0;
  for (let i = 0; i < logs.length; i++) sum += Math.exp(logs[i] - max);
  for (let i = 0; i < logs.length; i++) out[i] = Math.exp(logs[i] - max) / sum;
  return out;
}

export interface EvalRow { gamma: number; top1: number; top5: number }
export interface EvalResult { n: number; words: number; rows: EvalRow[]; bestGamma: number }

function rankOf(p: ArrayLike<number>, classes: string[], gloss: string): number {
  const idx = classes.indexOf(gloss);
  if (idx < 0) return Infinity;
  let better = 0;
  for (let i = 0; i < p.length; i++) if (p[i] > p[idx]) better++;
  return better + 1;
}

/**
 * Leave-one-out check on the user's own examples: each example in turn is treated as a new sign, scored
 * with the others, and compared with the model alone (gamma 0). `probsOf[i]` is the model's output for
 * example i. This is optimistic (same session, light and clothes), and gamma is picked on the same
 * examples, so it shows whether personalisation can help, not how much it will help later.
 */
export function evaluatePersonal(samples: Sample[], probsOf: ArrayLike<number>[], classes: string[], gammas: readonly number[] = GAMMAS): EvalResult {
  const glosses = samples.map((s) => s.gloss);
  const D = distanceMatrix(samples);
  const rows = gammas.map((gamma) => {
    let t1 = 0, t5 = 0, n = 0;
    for (let i = 0; i < samples.length; i++) {
      if (!classes.includes(glosses[i])) continue;
      const tau = estimateTau(D, glosses, i);
      const nearest = new Map<string, number>();
      for (let j = 0; j < samples.length; j++) {
        if (j === i) continue;
        const cur = nearest.get(glosses[j]);
        if (cur === undefined || D[i][j] < cur) nearest.set(glosses[j], D[i][j]);
      }
      const r = rankOf(adjustProbs(probsOf[i], classes, nearest, tau, gamma), classes, glosses[i]);
      n++; if (r === 1) t1++; if (r <= 5) t5++;
    }
    return { gamma, top1: n ? t1 / n : 0, top5: n ? t5 / n : 0 };
  });
  // the smallest gamma with the best top-1 (ties: best top-5), so "no personalisation" wins a tie
  let best = rows[0];
  for (const r of rows) if (r.top1 > best.top1 + 1e-9 || (Math.abs(r.top1 - best.top1) < 1e-9 && r.top5 > best.top5 + 1e-9)) best = r;
  return { n: samples.length, words: new Set(glosses).size, rows, bestGamma: best.gamma };
}

export class PersonalModel {
  private samples: Sample[] = [];
  private D: number[][] | null = null;
  gamma = DEFAULT_GAMMA;

  add(gloss: string, seq: Float32Array): void {
    if (seq.length !== SEQ_LEN) throw new Error(`Expected ${SEQ_LEN} numbers, got ${seq.length}`);
    this.samples.push({ gloss, seq: seq.slice() });
    this.D = null;
  }
  removeLast(gloss: string): void {
    for (let i = this.samples.length - 1; i >= 0; i--) if (this.samples[i].gloss === gloss) { this.samples.splice(i, 1); break; }
    this.D = null;
  }
  removeWord(gloss: string): void { this.samples = this.samples.filter((s) => s.gloss !== gloss); this.D = null; }
  clear(): void { this.samples = []; this.D = null; }
  replaceAll(samples: Sample[]): void { this.samples = samples.filter((s) => s.seq.length === SEQ_LEN); this.D = null; }
  all(): Sample[] { return this.samples; }
  get size(): number { return this.samples.length; }

  counts(): Record<string, number> {
    const c: Record<string, number> = {};
    for (const s of this.samples) c[s.gloss] = (c[s.gloss] ?? 0) + 1;
    return c;
  }
  /** Words with enough examples to be used. Two such words are needed before anything changes. */
  usable(): string[] { return Object.entries(this.counts()).filter(([, n]) => n >= MIN_SAMPLES).map(([g]) => g).sort(); }
  get active(): boolean { return this.usable().length >= 2; }

  private tau(): number {
    this.D ??= distanceMatrix(this.samples);
    return estimateTau(this.D, this.samples.map((s) => s.gloss));
  }

  /** Re-weight the model's probabilities for one sign. Returns a copy; the input is not changed. */
  adjust(probs: ArrayLike<number>, classes: string[], seq: Float32Array, gamma = this.gamma): Float32Array {
    const use = new Set(this.usable());
    if (use.size < 2 || seq.length !== SEQ_LEN) return Float32Array.from(probs as ArrayLike<number> as number[]);
    const nearest = new Map<string, number>();
    for (const s of this.samples) {
      if (!use.has(s.gloss)) continue;
      const d = rmsDistance(seq, s.seq);
      const cur = nearest.get(s.gloss);
      if (cur === undefined || d < cur) nearest.set(s.gloss, d);
    }
    return adjustProbs(probs, classes, nearest, this.tau(), gamma);
  }
}
