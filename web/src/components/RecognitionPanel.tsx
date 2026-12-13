import type { ShownResult } from "../core/recogniser";

export type ModelStatus = { kind: "idle" } | { kind: "loading" } | { kind: "ready" } | { kind: "error"; message: string };

/** Measured on the test split (docs/evaluation.md, 12 Dec 2026). Update when the model is retrained. */
export const MODEL_ACCURACY = { top1: 0.371, top5: 0.656 };
const LATENCY_TARGET_MS = 1000; // NFR-1

const pretty = (gloss: string) => gloss.toLowerCase().replace(/_/g, " ");
const pct = (p: number) => `${Math.round(p * 100)}%`;

interface Props {
  model: ModelStatus;
  running: boolean;
  signing: boolean;
  faceOn: boolean;
  results: ShownResult[];
}

export default function RecognitionPanel({ model, running, signing, faceOn, results }: Props) {
  const latest = results[0];
  let status: string;
  if (model.kind === "error") status = model.message;
  else if (model.kind === "loading") status = "Loading the sign model (about 3 MB)…";
  else if (!running) status = model.kind === "ready" ? "Ready. Press Start camera." : "Start the camera to begin.";
  else if (model.kind !== "ready") status = "Waiting for the sign model…";
  else if (signing) status = "Signing detected…";
  else status = results.length ? "Waiting for the next sign. Pause with your hands down after each word." : "Sign one word, then pause with your hands down.";

  return (
    <div className="panel recog" aria-labelledby="recog-heading">
      <h3 id="recog-heading">Recognised sign</h3>
      <p className={`advice ${model.kind === "error" ? "advice--warn" : ""}`} role="status" aria-live="polite">{status}</p>
      {running && !faceOn && <p className="advice advice--warn">Face tracking is off. The model was trained with it, so results will be less accurate.</p>}

      {latest && (
        <>
          <p className="best" aria-live="polite">
            <span className="best-word">{pretty(latest.topK[0].gloss)}</span>
            <span className="best-pct">{pct(latest.topK[0].prob)}</span>
          </p>
          <ol className="cands" aria-label="Top five guesses">
            {latest.topK.map((c) => (
              <li key={c.gloss}>
                <span className="cand-name">{pretty(c.gloss)}</span>
                <span className="bar" aria-hidden="true"><span style={{ width: pct(c.prob) }} /></span>
                <span className="cand-pct">{pct(c.prob)}</span>
              </li>
            ))}
          </ol>
          <p className={`fine ${latest.latencyMs > LATENCY_TARGET_MS ? "fine--warn" : ""}`}>
            Ready {Math.round(latest.latencyMs)} ms after the sign ended (target: under {LATENCY_TARGET_MS} ms).
            Sign length: {latest.frames} frames.
          </p>
          {results.length > 1 && (
            <p className="fine">Earlier: {results.slice(1, 6).map((r) => pretty(r.topK[0].gloss)).join(", ")}</p>
          )}
        </>
      )}
      <p className="fine">
        In testing, the top guess was right about {Math.round(MODEL_ACCURACY.top1 * 10)} times in 10, and the right sign was
        among the top five about {Math.round(MODEL_ACCURACY.top5 * 10)} times in 10. Check the other options before relying on a result.
      </p>
    </div>
  );
}
