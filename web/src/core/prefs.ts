/** Display settings (FR-21): colour theme and text size. Stored only as two small values on this device. */
export type Theme = "system" | "light" | "dark" | "contrast";
export interface Prefs { theme: Theme; scale: number }

export const THEMES: { value: Theme; label: string }[] = [
  { value: "system", label: "Same as my device" },
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
  { value: "contrast", label: "High contrast" },
];
export const SCALES = [1, 1.125, 1.25, 1.5, 1.75] as const;
export const DEFAULT_PREFS: Prefs = { theme: "system", scale: 1 };
const KEY = "signsense.prefs";

export function normalise(x: unknown): Prefs {
  const o = (x && typeof x === "object" ? x : {}) as Record<string, unknown>;
  const theme = THEMES.some((t) => t.value === o.theme) ? (o.theme as Theme) : DEFAULT_PREFS.theme;
  const scale = SCALES.find((s) => s === o.scale) ?? DEFAULT_PREFS.scale;
  return { theme, scale };
}

/** One step larger or smaller, never outside the list. */
export function stepScale(scale: number, dir: 1 | -1): number {
  const i = Math.max(0, SCALES.findIndex((s) => s === scale));
  return SCALES[Math.min(SCALES.length - 1, Math.max(0, i + dir))];
}

export function loadPrefs(): Prefs {
  try { return normalise(JSON.parse(localStorage.getItem(KEY) ?? "null")); } catch { return DEFAULT_PREFS; }
}
export function savePrefs(p: Prefs): void {
  try { localStorage.setItem(KEY, JSON.stringify(p)); } catch { /* private mode: the setting just lasts for this visit */ }
}
export function applyPrefs(root: HTMLElement, p: Prefs): void {
  if (p.theme === "system") root.removeAttribute("data-theme"); else root.setAttribute("data-theme", p.theme);
  root.style.fontSize = `${p.scale * 100}%`;
}
