/** English text to ASL sign words (FR-14, FR-16). Rule-based and honest about what it cannot do. */
import type { PhraseEntry } from "./context";

export interface SignBook { dropped: string[]; map: Record<string, string[]>; glosses: string[]; has_clip: string[] }
export interface SignItem { gloss: string; hasClip: boolean }
export interface ToSigns {
  signs: SignItem[];
  /** English words we have no sign for (the page shows them as text) */
  missing: string[];
  /** English words ASL leaves out (is, the, a, ...) */
  dropped: string[];
  source: "library" | "words" | "none";
  isQuestion: boolean;
}

const WH = new Set(["WHO", "WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHICH"]);
const CONTRACTIONS: Record<string, string> = { "don't": "do not", "can't": "can not", "won't": "will not", "i'm": "i am", "i'd": "i would", "i've": "i have", "it's": "it is", "what's": "what is", "where's": "where is", "how's": "how is", "that's": "that is", "isn't": "is not", "aren't": "are not", "doesn't": "does not", "didn't": "did not", "you're": "you are", "we're": "we are", "they're": "they are" };

export const normaliseText = (t: string) =>
  t.toLowerCase().replace(/[\u2019\u2018]/g, "'").replace(/[^a-z0-9'\s?]/g, " ").replace(/\s+/g, " ").trim();

function words(text: string): string[] {
  const out: string[] = [];
  for (const w of normaliseText(text).replace(/\?/g, " ").split(" ")) {
    if (!w) continue;
    const expanded = CONTRACTIONS[w];
    if (expanded) out.push(...expanded.split(" ")); else out.push(w.replace(/'s$/, ""));
  }
  return out;
}

function lookup(book: SignBook, w: string): string[] | null {
  for (const k of [w, w.endsWith("ies") ? w.slice(0, -3) + "y" : "", w.endsWith("es") ? w.slice(0, -2) : "", w.endsWith("s") ? w.slice(0, -1) : "", w.endsWith("ing") ? w.slice(0, -3) : "", w.endsWith("ed") ? w.slice(0, -2) : ""]) {
    if (k && book.map[k]) return book.map[k];
  }
  return null;
}

/** phrases: the library of people-written phrases; an exact match wins over word-by-word. */
export function englishToSigns(text: string, book: SignBook, phrases: PhraseEntry[] = []): ToSigns {
  const clip = new Set(book.has_clip);
  const item = (gloss: string): SignItem => ({ gloss, hasClip: clip.has(gloss) });
  const isQuestion = text.includes("?");
  const norm = normaliseText(text).replace(/\?/g, "").trim();
  if (!norm) return { signs: [], missing: [], dropped: [], source: "none", isQuestion };

  const exact = phrases.find((p) => normaliseText(p.english).replace(/\?/g, "").trim() === norm);
  if (exact) return { signs: exact.gloss.map(item), missing: [], dropped: [], source: "library", isQuestion: exact.question };

  const dropped = new Set(book.dropped), ws = words(text);
  const signs: SignItem[] = [], missing: string[] = [], skipped: string[] = [];
  for (let i = 0; i < ws.length; i++) {
    const two = i + 1 < ws.length ? `${ws[i]} ${ws[i + 1]}` : "";
    const pair = two ? book.map[two] : undefined;
    if (pair) { signs.push(...pair.map(item)); i++; continue; }
    const g = lookup(book, ws[i]);
    if (g) signs.push(...g.map(item));
    else if (dropped.has(ws[i])) skipped.push(ws[i]);
    else missing.push(ws[i]);
  }
  // ASL puts a single question word at the end ("where restroom" is signed RESTROOM WHERE).
  const wh = signs.filter((s) => WH.has(s.gloss));
  if (isQuestion && wh.length === 1 && signs.length > 1) {
    signs.splice(signs.indexOf(wh[0]), 1);
    signs.push(wh[0]);
  }
  return { signs, missing, dropped: skipped, source: signs.length ? "words" : "none", isQuestion };
}
