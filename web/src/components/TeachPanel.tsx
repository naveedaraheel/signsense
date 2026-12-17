import { useState } from "react";
import { MIN_SAMPLES, RECOMMENDED_SAMPLES, type EvalResult } from "../core/personal";

const pretty = (gloss: string) => gloss.toLowerCase().replace(/_/g, " ");
const pct = (x: number) => `${Math.round(x * 100)}%`;

interface Props {
  classes: string[];
  /** Words used most in the example phrases: the ones worth teaching first. */
  suggested: string[];
  counts: Record<string, number>;
  /** Camera running and sign model loaded. */
  ready: boolean;
  teachWord: string | null;
  onTeach: (word: string | null) => void;
  note: string | null;
  usePersonal: boolean;
  onUsePersonal: (on: boolean) => void;
  keep: boolean;
  onKeep: (on: boolean) => void;
  keepError: string | null;
  /** Two words with enough examples each: personalisation can change guesses. */
  active: boolean;
  onRemoveLast: (gloss: string) => void;
  onRemoveWord: (gloss: string) => void;
  onClearAll: () => void;
  onCheck: () => void;
  checking: boolean;
  evaluation: EvalResult | null;
  gamma: number;
  onExport?: () => void;
}

export default function TeachPanel(p: Props) {
  const [pick, setPick] = useState<string>("");
  const word = pick || p.suggested[0] || p.classes[0] || "";
  const taught = Object.entries(p.counts).sort(([a], [b]) => a.localeCompare(b));
  const recording = p.teachWord !== null;
  const n = p.teachWord ? p.counts[p.teachWord] ?? 0 : 0;

  return (
    <div className="panel teach" aria-labelledby="teach-heading">
      <h3 id="teach-heading">Teach it my signs</h3>
      <p className="fine">
        Record each word {RECOMMENDED_SAMPLES} times in your own way. The page then trusts your version of that sign more.
        It stores hand, body and face numbers, not video, and nothing leaves this device.
      </p>

      <div className="teach-row">
        <label className="field">
          <span>Word to teach</span>
          <select value={word} onChange={(e) => setPick(e.target.value)} disabled={recording}>
            {p.suggested.length > 0 && (
              <optgroup label="Suggested (used most in the phrases)">
                {p.suggested.map((g) => <option key={`s-${g}`} value={g}>{pretty(g)}</option>)}
              </optgroup>
            )}
            <optgroup label="All words">
              {p.classes.map((g) => <option key={g} value={g}>{pretty(g)}</option>)}
            </optgroup>
          </select>
        </label>
        {recording ? (
          <button type="button" className="btn btn--small btn--primary" onClick={() => p.onTeach(null)}>Stop recording</button>
        ) : (
          <button type="button" className="btn btn--small btn--primary" onClick={() => p.onTeach(word)} disabled={!p.ready || !word}>
            Record “{pretty(word)}”
          </button>
        )}
      </div>
      {!p.ready && <p className="fine">Start the camera and wait for the sign model first.</p>}
      <p className="advice" role="status" aria-live="polite">
        {recording
          ? `Recording “${pretty(p.teachWord!)}”: sign it, then pause with your hands down. ${n} recorded${n >= RECOMMENDED_SAMPLES ? ". That is enough; you can stop." : "."}`
          : p.note ?? "Pick a word, press Record, then sign it."}
      </p>

      {taught.length > 0 && (
        <ul className="taught" aria-label="Words you have taught">
          {taught.map(([g, c]) => (
            <li key={g}>
              <span className="taught-name">{pretty(g)}</span>
              <span className={c >= MIN_SAMPLES ? "taught-n" : "taught-n taught-n--low"}>
                {c} {c === 1 ? "example" : "examples"}{c < MIN_SAMPLES ? ` (needs ${MIN_SAMPLES})` : ""}
              </span>
              <button type="button" className="btn btn--small" onClick={() => p.onRemoveLast(g)} aria-label={`Remove the last example of ${pretty(g)}`}>Remove last</button>
              <button type="button" className="btn btn--small" onClick={() => p.onRemoveWord(g)} aria-label={`Remove all examples of ${pretty(g)}`}>Remove word</button>
            </li>
          ))}
        </ul>
      )}

      <label className="check check--small">
        <input type="checkbox" checked={p.usePersonal} onChange={(e) => p.onUsePersonal(e.target.checked)} />
        Use my taught signs to re-order guesses
      </label>
      {!p.active && taught.length > 0 && (
        <p className="fine">Teach at least two different words, with {MIN_SAMPLES} or more examples each, before this has any effect.</p>
      )}

      <div className="controls">
        <button type="button" className="btn btn--small" onClick={p.onCheck} disabled={!p.active || p.checking || !p.ready || recording}>
          {p.checking ? "Checking…" : "Check how much it helps"}
        </button>
        <button type="button" className="btn btn--small" onClick={p.onClearAll} disabled={taught.length === 0}>Delete all my signs</button>
        <button type="button" className="btn btn--small" onClick={p.onExport} disabled={taught.length === 0 || recording}>Download my recordings</button>
      </div>

      {p.evaluation && (
        <div className="evalbox" role="status" aria-live="polite">
          <table>
            <caption>
              Test on your own {p.evaluation.n} examples of {p.evaluation.words} words: each example was treated as new and
              matched against the others.
            </caption>
            <thead><tr><th scope="col">Setting</th><th scope="col">First guess right</th><th scope="col">In top five</th></tr></thead>
            <tbody>
              {p.evaluation.rows.map((r) => (
                <tr key={r.gamma} className={r.gamma === p.gamma ? "evalbox-best" : ""}>
                  <th scope="row">{r.gamma === 0 ? "Model alone" : `With my signs, strength ${r.gamma}`}{r.gamma === p.gamma ? " (in use)" : ""}</th>
                  <td>{pct(r.top1)}</td><td>{pct(r.top5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="fine">
            {p.gamma === 0
              ? "On your examples it did not help, so it is switched off. Record more examples or more words and check again."
              : `The best setting (${p.gamma}) is now in use.`}{" "}
            Treat this as an upper estimate: the examples were recorded in one sitting and the setting was chosen on the same examples.
          </p>
        </div>
      )}

      <div className="keep">
        <label className="check check--small">
          <input type="checkbox" checked={p.keep} onChange={(e) => p.onKeep(e.target.checked)} />
          Remember my signs on this device (saved in this browser only)
        </label>
        {p.keepError && <p className="alert" role="alert">{p.keepError}</p>}
        <p className="fine">
          {p.keep ? "They stay after you close the page. “Delete all my signs” removes them." : "Not saved: they disappear when you close or reload the page."}
        </p>
      </div>
    </div>
  );
}
