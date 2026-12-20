/** The sentence being built and the conversation so far (FR-10, FR-11, FR-12). Pure functions, no screen code. */
import type { SignCandidate } from "../types";

/** A confirmed word with how sure the model was and the other guesses, so the user can change it later. */
export interface Word { gloss: string; prob: number; alts: SignCandidate[] }
/** A finished sentence. Kept in memory only, for this visit. */
export interface Turn { glosses: string[]; english: string; at: number }
export const MAX_TURNS = 10;

export const addWord = (words: Word[], w: Word): Word[] => [...words, w];
export const removeAt = (words: Word[], i: number): Word[] => words.filter((_, k) => k !== i);
export const isUnsure = (w: Word, threshold: number): boolean => w.prob < threshold;

/** Swap a word for one of its own alternatives; the confidence becomes that alternative's. */
export function replaceAt(words: Word[], i: number, gloss: string): Word[] {
  const alt = words[i]?.alts.find((a) => a.gloss === gloss);
  if (!alt) return words;
  return words.map((w, k) => (k === i ? { ...w, gloss: alt.gloss, prob: alt.prob } : w));
}

/** Add a finished sentence, newest last, keeping only the last `max` turns. Empty sentences are ignored. */
export function finishTurn(history: Turn[], words: Word[], english: string, at: number, max = MAX_TURNS): Turn[] {
  if (!words.length) return history;
  return [...history, { glosses: words.map((w) => w.gloss), english, at }].slice(-max);
}
