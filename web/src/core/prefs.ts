/** Settings (FR-21, PRD section 15). Saved on this device only if the person agreed on the privacy notice (FR-22). */
export type Theme = "system" | "light" | "dark" | "contrast";
export interface Prefs { theme: Theme; scale: number; confidence: number; speechRate: number; history: boolean }

export const THEMES: { value: Theme; label: string }[] = [
  { value: "system", label: "Same as my device" },
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
  { value: "contrast", label: "High contrast" },
];
export const SCALES = [1, 1.125, 1.25, 1.5, 1.75] as const;
/** Words the model was less sure of than this are marked "unsure" (the model's first guess is right about 4 times in 10). */
export const CONFIDENCES = [0.2, 0.3, 0.4, 0.5] as const;
export const SPEECH_RATES = [0.75, 1, 1.25] as const;
export const DEFAULT_PREFS: Prefs = { theme: "system", scale: 1, confidence: 0.3, speechRate: 1, history: true };
const KEY = "signsense.prefs";
const CONSENT_KEY = "signsense.remember";

export function normalise(x: unknown): Prefs {
  const o = (x && typeof x === "object" ? x : {}) as Record<string, unknown>;
  const pick = <T extends number>(list: readonly T[], v: unknown, d: T): T => list.find((s) => s === v) ?? d;
  return {
    theme: THEMES.some((t) => t.value === o.theme) ? (o.theme as Theme) : DEFAULT_PREFS.theme,
    scale: pick(SCALES, o.scale, DEFAULT_PREFS.scale as (typeof SCALES)[number]),
    confidence: pick(CONFIDENCES, o.confidence, DEFAULT_PREFS.confidence as (typeof CONFIDENCES)[number]),
    speechRate: pick(SPEECH_RATES, o.speechRate, DEFAULT_PREFS.speechRate as (typeof SPEECH_RATES)[number]),
    history: typeof o.history === "boolean" ? o.history : DEFAULT_PREFS.history,
  };
}

/** One step larger or smaller, never outside the list. */
export function stepScale(scale: number, dir: 1 | -1): number {
  const i = Math.max(0, SCALES.findIndex((s) => s === scale));
  return SCALES[Math.min(SCALES.length - 1, Math.max(0, i + dir))];
}

// Storage is touched only after the person ticked "Remember" on the privacy notice. Everything is guarded:
// private browsing or blocked storage must never break the page.
export function loadRemember(): boolean {
  try { return localStorage.getItem(CONSENT_KEY) === "yes"; } catch { return false; }
}
/** Turning it on saves the settings; turning it off deletes everything this site stored here. */
export function setRemember(on: boolean, prefs: Prefs): void {
  try {
    if (on) { localStorage.setItem(CONSENT_KEY, "yes"); localStorage.setItem(KEY, JSON.stringify(prefs)); }
    else { localStorage.removeItem(CONSENT_KEY); localStorage.removeItem(KEY); }
  } catch { /* the settings then last for this visit only */ }
}
export function loadPrefs(): Prefs {
  if (!loadRemember()) return DEFAULT_PREFS;
  try { return normalise(JSON.parse(localStorage.getItem(KEY) ?? "null")); } catch { return DEFAULT_PREFS; }
}
export function savePrefs(p: Prefs): void {
  if (!loadRemember()) return;
  try { localStorage.setItem(KEY, JSON.stringify(p)); } catch { /* ignore */ }
}
export function applyPrefs(root: HTMLElement, p: Prefs): void {
  if (p.theme === "system") root.removeAttribute("data-theme"); else root.setAttribute("data-theme", p.theme);
  root.style.fontSize = `${p.scale * 100}%`;
}
