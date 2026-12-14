/** Turns confirmed signs (gloss words) into an English sentence (FR-13, version 1: phrase library). */
import type { PhraseEntry } from "./context";

export interface English { text: string; /** true when the whole sentence matched a phrase in the library */ exact: boolean }

const prettyWord = (g: string) => g.toLowerCase().replace(/_/g, " ");

export function glossesToEnglish(glosses: string[], phrases: PhraseEntry[]): English {
  if (glosses.length === 0) return { text: "", exact: false };
  const key = glosses.join(" ");
  const hit = phrases.find((p) => p.gloss.join(" ") === key);
  if (hit) return { text: hit.english, exact: true };
  const words = glosses.map(prettyWord).join(" ");
  return { text: words.charAt(0).toUpperCase() + words.slice(1) + ".", exact: false };
}
