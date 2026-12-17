/**
 * Turns confirmed signs (gloss words) into an English sentence (FR-13).
 *   1. library: the exact phrase is in data/phrases (best: written and checked by people)
 *   2. rules:   a few safe grammar patterns for phrases that are not in the library
 *   3. words:   the words themselves, in order
 * The page tells the user which one they got, so a rule-built sentence is checked before it is spoken.
 */
import type { PhraseEntry } from "./context";

export interface English {
  text: string;
  /** true when the whole sentence matched a phrase in the library */
  exact: boolean;
  source: "library" | "rules" | "words" | "none";
}

const prettyWord = (g: string) => g.toLowerCase().replace(/_/g, " ");
const lower = (g: string) => prettyWord(g);
const sentence = (s: string) => s.charAt(0).toUpperCase() + s.slice(1) + ".";

// Only words where the rule is right every time are listed. Anything else falls through to "words".
const BODY = new Set(["HEAD", "STOMACH", "BACK", "EYE", "EAR", "TOOTH", "THROAT", "ARM", "LEG", "NECK", "HAND", "FOOT", "KNEE", "SHOULDER", "CHEST", "FACE", "FINGER", "HIP", "ANKLE", "WRIST"]);
const STATE = new Set(["SICK", "TIRED", "HUNGRY", "THIRSTY", "HAPPY", "SAD", "WORRIED", "ANGRY", "SORRY", "BUSY", "LATE", "DIZZY", "SCARED", "EXCITED", "LOST", "SURPRISED", "NERVOUS", "LONELY", "SLEEPY", "PREGNANT", "ALLERGIC", "READY", "SURE"]);
const A_NOUN = new Set(["DOCTOR", "NURSE", "PHONE", "FORM", "LOAN", "APPOINTMENT", "INTERPRETER", "JOB", "TAXI", "COMPUTER", "PEN", "DOLLAR_BILL", "BED", "CHAIR", "CAR", "BOOK", "MAP", "RIDE", "TEST", "BREAK", "PLAN", "LAWYER", "TEACHER", "FRIEND"]);
const MASS_NOUN = new Set(["MONEY", "HELP", "MEDICINE", "INSURANCE", "WATER", "FOOD", "TIME", "CASH", "PAPER", "INFORMATION", "CHANGE", "ADVICE", "SPACE", "SLEEP", "COFFEE", "TEA", "MILK", "BREAD", "SURGERY", "TREATMENT"]);
const VERB = new Set(["REST", "SLEEP", "EAT", "DRINK", "GO", "PAY", "SIT", "WAIT", "TALK", "LEARN", "WORK", "STUDY", "TRY", "LEAVE", "STOP", "ASK", "BUY", "SAVE", "SIGN", "SEE", "THINK", "SPEAK", "WALK", "FIND", "CALL", "COME", "STAY", "START", "FINISH", "OPEN", "CLOSE"]);
const PLACE = new Set(["BANK", "HOSPITAL", "RESTROOM", "SCHOOL", "STORE", "CHURCH", "OFFICE", "DOCTOR", "NURSE", "MANAGER", "PHONE", "PHARMACY", "HOME", "CLINIC", "EXIT", "ELEVATOR"]);

/** A few grammar patterns that are always safe. Returns null when none applies. */
export function ruleEnglish(g: string[]): string | null {
  const n = g.length;
  // ME <body part> PAIN -> My arm hurts.
  if (n === 3 && g[0] === "ME" && BODY.has(g[1]) && g[2] === "PAIN") return `My ${lower(g[1])} hurts.`;
  // ME <state> -> I am tired.
  if (n === 2 && g[0] === "ME" && STATE.has(g[1])) return `I am ${lower(g[1])}.`;
  // ME NEED|WANT <verb> -> I need to rest.
  if (n === 3 && g[0] === "ME" && (g[1] === "NEED" || g[1] === "WANT") && VERB.has(g[2])) return `I ${lower(g[1])} to ${lower(g[2])}.`;
  // ME NEED|WANT <known noun> -> I need a doctor. / I need money.   (unknown words are not guessed)
  if (n === 3 && g[0] === "ME" && (g[1] === "NEED" || g[1] === "WANT") && (A_NOUN.has(g[2]) || MASS_NOUN.has(g[2]))) {
    return `I ${lower(g[1])} ${A_NOUN.has(g[2]) ? "a " : ""}${lower(g[2])}.`;
  }
  // <place or person> WHERE -> Where is the restroom?
  if (n === 2 && g[1] === "WHERE" && PLACE.has(g[0])) return `Where is the ${lower(g[0])}?`;
  return null;
}

export function glossesToEnglish(glosses: string[], phrases: PhraseEntry[]): English {
  if (glosses.length === 0) return { text: "", exact: false, source: "none" };
  const key = glosses.join(" ");
  const hit = phrases.find((p) => p.gloss.join(" ") === key);
  if (hit) return { text: hit.english, exact: true, source: "library" };
  const rule = ruleEnglish(glosses);
  if (rule) return { text: rule, exact: false, source: "rules" };
  return { text: sentence(glosses.map(prettyWord).join(" ")), exact: false, source: "words" };
}
