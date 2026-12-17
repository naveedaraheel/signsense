/**
 * Context awareness (FR-9, FR-10): re-ranks the classifier's guesses using the chosen setting and the
 * previous confirmed word. Port of ml/src/context.py; src/tests/context.test.ts checks it against
 * Python's own output (fixtures/context_parity.json).
 *
 *   score(sign) = log p_model(sign) + w * log P(sign | previous word) - penalty * [sign not in the setting]
 */
import type { Scenario, SignCandidate } from "../types";

const START = "<s>";

export interface PhraseEntry { gloss: string[]; english: string; question: boolean }
export interface ScenarioData {
  vocab: string[];
  alpha: number;
  lam: number;
  size: number;
  uni: Record<string, number>;
  bi: Record<string, Record<string, number>>;
  phrases: PhraseEntry[];
}
/** What ml/src/export_context.py writes to models/context.json. */
export interface ContextData { w: number; penalty: number; /** strength of the focus filter (optional; default below) */ focusPenalty?: number; scenarios: Record<Scenario, ScenarioData> }

/** Default strength of the focus filter: outside words lose about 4 in log score (their probability is cut about 55 times). */
export const DEFAULT_FOCUS_PENALTY = 4;

export interface FocusOptions {
  /** Words that are always allowed, for example the words the user taught. */
  extra?: Iterable<string>;
  penalty?: number;
}

interface Prepared { data: ScenarioData; vocab: Set<string>; focus: Set<string>; total: number; ctxTotal: Record<string, number> }

export class ContextModel {
  private readonly prepared: Record<string, Prepared> = {};
  private maskCache = new Map<string, { classes: string[]; mask: boolean[] }>();

  constructor(readonly data: ContextData) {
    for (const [name, sc] of Object.entries(data.scenarios)) {
      const total = Object.values(sc.uni).reduce((a, b) => a + b, 0);
      const ctxTotal: Record<string, number> = {};
      for (const [prev, row] of Object.entries(sc.bi)) ctxTotal[prev] = Object.values(row).reduce((a, b) => a + b, 0);
      this.prepared[name] = { data: sc, vocab: new Set(sc.vocab), focus: new Set(sc.phrases.flatMap((p) => p.gloss)), total, ctxTotal };
    }
  }

  get defaults(): { w: number; penalty: number } { return { w: this.data.w, penalty: this.data.penalty }; }

  /** The words used in this setting's example phrases: what "focus" restricts the guesses to. */
  focusWords(scenario: Scenario): string[] { return [...this.prepared[scenario].focus].sort(); }
  get focusPenalty(): number { return this.data.focusPenalty ?? DEFAULT_FOCUS_PENALTY; }

  /** All phrases of every setting, for turning a finished sentence into English. */
  allPhrases(): PhraseEntry[] {
    return Object.values(this.data.scenarios).flatMap((s) => s.phrases);
  }

  /** P(gloss | previous word), as in BigramLM.prob in Python. */
  prob(scenario: Scenario, gloss: string, prev: string | null): number {
    const p = this.prepared[scenario];
    const { alpha: a, lam, size: v } = p.data;
    const pUni = ((p.data.uni[gloss] ?? 0) + a) / (p.total + a * v);
    const ctx = prev ?? START;
    const row = p.data.bi[ctx];
    const pBi = row ? ((row[gloss] ?? 0) + a) / (p.ctxTotal[ctx] + a * v) : pUni;
    return lam * pBi + (1 - lam) * pUni;
  }

  private inScenario(scenario: Scenario, classes: string[]): boolean[] {
    const hit = this.maskCache.get(scenario);
    if (hit && hit.classes === classes) return hit.mask;
    const vocab = this.prepared[scenario].vocab;
    const mask = classes.map((g) => vocab.has(g));
    this.maskCache.set(scenario, { classes, mask });
    return mask;
  }

  /** The top-k signs after context, with probabilities that sum to 1 over all signs. */
  top(
    scenario: Scenario, probs: ArrayLike<number>, classes: string[], prev: string | null, k = 5,
    w = this.data.w, penalty = this.data.penalty, focus?: FocusOptions,
  ): SignCandidate[] {
    // With focus on, only the words of this setting's phrases (and the extra words) are "in"; the rest pay the focus penalty.
    let mask = this.inScenario(scenario, classes);
    if (focus) {
      const allowed = new Set([...this.prepared[scenario].focus, ...(focus.extra ?? [])]);
      mask = classes.map((g) => allowed.has(g));
      penalty = focus.penalty ?? this.focusPenalty;
    }
    const scores = new Float64Array(classes.length);
    let max = -Infinity;
    for (let i = 0; i < classes.length; i++) {
      scores[i] = Math.log(Math.max(probs[i], 1e-9)) + w * Math.log(this.prob(scenario, classes[i], prev)) - (mask[i] ? 0 : penalty);
      if (scores[i] > max) max = scores[i];
    }
    let sum = 0;
    for (let i = 0; i < scores.length; i++) sum += Math.exp(scores[i] - max);
    return Array.from(scores.keys())
      .sort((a, b) => scores[b] - scores[a])
      .slice(0, Math.min(k, classes.length))
      .map((i) => ({ gloss: classes[i], prob: Math.exp(scores[i] - max) / sum }));
  }
}
