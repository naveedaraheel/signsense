import { useEffect, useId, useState } from "react";
import type { PhraseEntry } from "../core/context";
import AvatarPlayer from "./AvatarPlayer";
import { loadClips, type ClipLibrary } from "../core/avatar";
import { englishToSigns, type SignBook, type ToSigns } from "../core/toSigns";

const label = (g: string) => g.toLowerCase().replace(/_/g, " ");

export default function TextToSignPanel() {
  const id = useId();
  const [book, setBook] = useState<SignBook | null>(null);
  const [phrases, setPhrases] = useState<PhraseEntry[]>([]);
  const [text, setText] = useState("");
  const [result, setResult] = useState<ToSigns | null>(null);
  const [lib, setLib] = useState<ClipLibrary | null | undefined>(undefined);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const base = import.meta.env.BASE_URL;
    Promise.all([fetch(`${base}models/to_signs.json`), fetch(`${base}models/context.json`)])
      .then(async ([a, b]) => {
        if (!a.ok) throw new Error("The sign dictionary was not found.");
        setBook((await a.json()) as SignBook);
        if (b.ok) {
          const ctx = (await b.json()) as { scenarios: Record<string, { phrases: PhraseEntry[] }> };
          setPhrases(Object.values(ctx.scenarios).flatMap((s) => s.phrases));
        }
      })
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)));
  }, []);

  useEffect(() => { void loadClips().then(setLib); }, []);

  // once the clip library has loaded it is the truth about which signs can be played
  const has = (s: { gloss: string; hasClip: boolean }) => (lib ? s.gloss in lib.clips : s.hasClip);
  const run = () => book && setResult(englishToSigns(text, book, phrases));

  return (
    <section className="panel text2sign" aria-labelledby={`${id}-h`}>
      <h2 id={`${id}-h`}>English to sign</h2>
      <p className="muted">Type what you want to say. You get the sign words in ASL order. Check them with a fluent signer before relying on them.</p>
      <label htmlFor={`${id}-t`}>What do you want to say?</label>
      <textarea id={`${id}-t`} rows={2} value={text} onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); run(); } }} />
      <button type="button" className="btn btn--primary" onClick={run} disabled={!book || !text.trim()}>Show sign words</button>
      {error && <p className="alert" role="alert">{error}</p>}
      <div role="status" aria-live="polite">
        {result && result.signs.length === 0 && <p>No sign words found for that text. Try simpler words.</p>}
        {result && result.signs.length > 0 && (
          <>
            <ol className="chips" aria-label="Sign words in order">
              {result.signs.map((s, i) => (
                <li key={`${s.gloss}-${i}`} className={`chip ${has(s) ? "" : "chip--noclip"}`}>
                  {label(s.gloss)}{!has(s) && <span className="muted"> (no clip)</span>}
                </li>
              ))}
            </ol>
            <p className="muted">{result.source === "library" ? "Matched a checked phrase." : "Built word by word, so check the order."}
              {result.dropped.length > 0 && ` Left out because ASL does not sign them: ${result.dropped.join(", ")}.`}</p>
            {lib === null && <p className="muted">The avatar clips are not installed on this copy of the site, so only the sign words are shown.</p>}
            {lib && <AvatarPlayer glosses={result.signs.map((x) => x.gloss)} lib={lib} />}
            {result.missing.length > 0 && <p className="warn">No sign in our vocabulary for: {result.missing.join(", ")}.</p>}
          </>
        )}
      </div>
    </section>
  );
}
