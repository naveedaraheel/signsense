import { useMemo, useState } from "react";
import { topK } from "../core/classifier";
import type { ContextModel } from "../core/context";
import type { PersonalModel } from "../core/personal";
import type { ShownResult } from "../core/recogniser";
import type { Prefs } from "../core/prefs";
import { isUnsure, type Turn, type Word } from "../core/sentence";
import { glossesToEnglish } from "../core/translate";
import type { Scenario, SignCandidate } from "../types";

export type ModelStatus = { kind: "idle" } | { kind: "loading" } | { kind: "ready" } | { kind: "error"; message: string };

/** Measured on the test split (docs/evaluation.md). Update when the model is retrained. */
export const MODEL_ACCURACY = { top1: 0.371, top5: 0.656 };
const LATENCY_TARGET_MS = 1000; // NFR-1

export const SCENARIO_LABELS: Record<Scenario, string> = { general: "General", clinic: "Clinic or hospital", bank: "Bank" };

const pretty = (gloss: string) => gloss.toLowerCase().replace(/_/g, " ");
const pct = (p: number) => `${Math.round(p * 100)}%`;

interface Props {
  model: ModelStatus;
  running: boolean;
  signing: boolean;
  faceOn: boolean;
  results: ShownResult[];
  context: ContextModel | null;
  scenario: Scenario;
  onScenario: (s: Scenario) => void;
  useContext: boolean;
  onUseContext: (on: boolean) => void;
  sentence: string[];
  /** `end` time of the result the user has already dealt with (confirmed or skipped). */
  handledEnd: number | null;
  onConfirm: (gloss: string, prob: number, alts: SignCandidate[]) => void;
  words: Word[];
  prefs: Prefs;
  history: Turn[];
  /** change a word to one of its alternatives, or (null) remove it */
  onEditWord: (index: number, gloss: string | null) => void;
  onFinish: (english: string) => void;
  onClearHistory: () => void;
  onSkip: () => void;
  onUndo: () => void;
  onClear: () => void;
  /** Taught signs (FR-19). `taughtVersion` changes whenever they do, so the guesses are re-ordered. */
  personal: PersonalModel;
  usePersonal: boolean;
  taughtVersion: number;
  /** Restrict guesses to the words of this setting's phrases (plus taught words). */
  focus: boolean;
  onFocus: (on: boolean) => void;
}

function speak(text: string, rate: number) {
  if (!text || typeof window === "undefined" || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "en-US";
  u.rate = rate;
  window.speechSynthesis.speak(u);
}

export default function RecognitionPanel(p: Props) {
  const [editing, setEditing] = useState<number | null>(null);
  const latest = p.results[0];
  const pending = latest && latest.end !== p.handledEnd ? latest : null;
  const prev = p.sentence.length ? p.sentence[p.sentence.length - 1] : null;
  const contextOn = p.useContext && p.context !== null;

  const shown = useMemo<{ top: SignCandidate[]; reordered: boolean; before: string; personalFrom: string | null } | null>(() => {
    if (!pending) return null;
    const personalOn = p.usePersonal && p.personal.active;
    const base = personalOn ? p.personal.adjust(pending.probs, pending.classes, pending.seq) : pending.probs;
    const afterPersonal = topK(base, pending.classes, 5);
    const personalFrom = personalOn && afterPersonal[0].gloss !== pending.topK[0].gloss ? pending.topK[0].gloss : null;
    if (!contextOn) return { top: afterPersonal, reordered: false, before: afterPersonal[0].gloss, personalFrom };
    const focusOpts = p.focus ? { extra: p.personal.all().map((s) => s.gloss) } : undefined;
    const top = p.context!.top(p.scenario, base, pending.classes, prev, 5, undefined, undefined, focusOpts);
    return { top, reordered: top[0].gloss !== afterPersonal[0].gloss, before: afterPersonal[0].gloss, personalFrom };
    // taughtVersion: the taught signs are mutated in place, so it stands in for them
  }, [pending, contextOn, p.context, p.scenario, prev, p.usePersonal, p.personal, p.taughtVersion, p.focus]);

  const english = useMemo(
    () => glossesToEnglish(p.sentence, p.context ? p.context.allPhrases() : []),
    [p.sentence, p.context],
  );
  const canSpeak = typeof window !== "undefined" && "speechSynthesis" in window;

  let status: string;
  if (p.model.kind === "error") status = p.model.message;
  else if (p.model.kind === "loading") status = "Loading the sign model (about 3 MB)…";
  else if (!p.running) status = p.model.kind === "ready" ? "Ready. Press Start camera." : "Start the camera to begin.";
  else if (p.model.kind !== "ready") status = "Waiting for the sign model…";
  else if (p.signing) status = "Signing detected…";
  else if (pending) status = "Tap the word you signed, or choose “None of these”.";
  else status = p.sentence.length ? "Sign the next word, then pause with your hands down." : "Sign one word, then pause with your hands down.";

  return (
    <div className="panel recog" aria-labelledby="recog-heading">
      <h3 id="recog-heading">Recognised sign</h3>

      <fieldset className="setting">
        <legend>Setting</legend>
        {(Object.keys(SCENARIO_LABELS) as Scenario[]).map((s) => (
          <label key={s} className="radio">
            <input type="radio" name="scenario" value={s} checked={p.scenario === s} onChange={() => p.onScenario(s)} />
            {SCENARIO_LABELS[s]}
          </label>
        ))}
      </fieldset>
      <label className="check check--small">
        <input type="checkbox" checked={p.useContext} onChange={(e) => p.onUseContext(e.target.checked)} disabled={p.context === null} />
        Use the setting and the previous word to re-order guesses
      </label>
      <label className="check check--small">
        <input type="checkbox" checked={p.focus} onChange={(e) => p.onFocus(e.target.checked)} disabled={p.context === null || !p.useContext} />
        Focus on the words of these phrases (experimental){p.context ? ` (${p.context.focusWords(p.scenario).length} signs instead of ${pending ? pending.classes.length : 262})` : ""}
      </label>
      {p.focus && p.useContext && <p className="fine">Words outside the phrases are pushed down but can still win if the model is very sure. Turn this off to recognise any sign.</p>}
      {p.context === null && <p className="fine">Context data is not available, so guesses show the model’s own order.</p>}

      <p className={`advice ${p.model.kind === "error" ? "advice--warn" : ""}`} role="status" aria-live="polite">{status}</p>
      {p.running && !p.faceOn && <p className="advice advice--warn">Face tracking is off. The model was trained with it, so results will be less accurate.</p>}

      {pending && shown && (
        <>
          <ol className="cands" aria-label="Guesses, best first">
            {shown.top.map((c, i) => (
              <li key={c.gloss}>
                <button type="button" className={`cand ${i === 0 ? "cand--best" : ""}`} onClick={() => p.onConfirm(c.gloss, c.prob, shown.top)}
                  aria-label={`Confirm ${pretty(c.gloss)}, ${pct(c.prob)}`}>
                  <span className="cand-name">{pretty(c.gloss)}</span>
                  <span className="bar" aria-hidden="true"><span style={{ width: pct(c.prob) }} /></span>
                  <span className="cand-pct">{pct(c.prob)}</span>
                </button>
              </li>
            ))}
          </ol>
          <button type="button" className="btn btn--small" onClick={p.onSkip}>None of these</button>
          {contextOn && (
            <p className="fine">
              Ordered using the {SCENARIO_LABELS[p.scenario].toLowerCase()} setting{prev ? ` and the previous word “${pretty(prev)}”` : ""}.
              {shown.reordered && ` Without context the first guess would have been “${pretty(shown.before)}”.`}
            </p>
          )}
          {shown.personalFrom && (
            <p className="fine">Your taught signs changed the first guess from “{pretty(shown.personalFrom)}” to “{pretty(shown.before)}”.</p>
          )}
          <p className={`fine ${pending.latencyMs > LATENCY_TARGET_MS ? "fine--warn" : ""}`}>
            Ready {Math.round(pending.latencyMs)} ms after the sign ended (target: under {LATENCY_TARGET_MS} ms).
          </p>
        </>
      )}

      <div className="sentence">
        <h4>Sentence</h4>
        {p.words.length === 0 ? <p className="sentence-words">Confirm words to build a sentence.</p> : (
          <>
            <ul className="words" aria-label="Words so far. Tap a word to change or remove it." aria-live="polite">
              {p.words.map((w, i) => {
                const unsure = isUnsure(w, p.prefs.confidence), open = editing === i;
                return (
                  <li key={`${w.gloss}-${i}`}>
                    <button type="button" className={`word ${unsure ? "word--unsure" : ""}`} aria-expanded={open} onClick={() => setEditing(open ? null : i)}>
                      {pretty(w.gloss)} <span className="word-pct">{pct(w.prob)}{unsure ? ", unsure" : ""}</span>
                    </button>
                    {open && (
                      <div className="word-edit" role="group" aria-label={`Change ${pretty(w.gloss)}`}>
                        {w.alts.filter((a) => a.gloss !== w.gloss).map((a) => (
                          <button key={a.gloss} type="button" className="btn btn--small" onClick={() => { p.onEditWord(i, a.gloss); setEditing(null); }}>{pretty(a.gloss)} {pct(a.prob)}</button>
                        ))}
                        <button type="button" className="btn btn--small" onClick={() => { p.onEditWord(i, null); setEditing(null); }}>Remove this word</button>
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
            <p className="fine">“Unsure” means the model was under {Math.round(p.prefs.confidence * 100)}% sure of that word. Tap a word to change it to another guess, or remove it and sign it again.</p>
          </>
        )}
        {english.text && (
          <p className="sentence-en" aria-live="polite">
            {english.text}
            {english.source === "rules" && <span className="fine"> (built from grammar rules, not a known phrase: check it before speaking)</span>}
            {english.source === "words" && <span className="fine"> (word by word, not a known phrase)</span>}
          </p>
        )}
        <div className="controls">
          <button type="button" className="btn btn--small" onClick={() => speak(english.text, p.prefs.speechRate)} disabled={!canSpeak || !english.text}>Speak</button>
          <button type="button" className="btn btn--small" onClick={p.onUndo} disabled={p.sentence.length === 0}>Undo last word</button>
          <button type="button" className="btn btn--small" onClick={p.onClear} disabled={p.sentence.length === 0 && !pending}>Clear</button>
          <button type="button" className="btn btn--small" onClick={() => { p.onFinish(english.text); setEditing(null); }} disabled={p.sentence.length === 0}>
            {p.prefs.history ? "Finish sentence" : "Start a new sentence"}
          </button>
        </div>
      </div>

      {p.prefs.history && p.history.length > 0 && (
        <div className="history">
          <h4>Conversation so far</h4>
          <ol aria-label="Finished sentences, oldest first">
            {p.history.map((t) => <li key={t.at}>{t.english || t.glosses.map(pretty).join(" ")}</li>)}
          </ol>
          <button type="button" className="btn btn--small" onClick={p.onClearHistory}>Clear conversation</button>
        </div>
      )}

      <p className="fine">
        In testing, the top guess was right about {Math.round(MODEL_ACCURACY.top1 * 10)} times in 10, and the right sign was
        among the top five about {Math.round(MODEL_ACCURACY.top5 * 10)} times in 10. Check the options before confirming.
      </p>
    </div>
  );
}
