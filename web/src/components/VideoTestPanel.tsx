import { useRef, useState, type RefObject } from "react";
import type { SignClassifier } from "../core/classifier";
import type { LandmarkEngine } from "../core/landmarks";
import { runVideoTest, summarise, toCsv, type TestRecord } from "../core/videotest";

/** Python result on the full test split (docs/evaluation.md), for comparison. */
const PYTHON_RESULT = { top1: 37.1, top5: 65.6, videos: 302 };

interface Props {
  videoRef: RefObject<HTMLVideoElement>;
  canvasRef: RefObject<HTMLCanvasElement>;
  getEngine: () => Promise<LandmarkEngine>;
  renewEngine: () => Promise<LandmarkEngine>;
  getClassifier: () => Promise<SignClassifier>;
  /** True while the live camera is on (the test needs the video area for itself). */
  disabled: boolean;
  onBusy: (busy: boolean) => void;
}

const pretty = (g: string) => g.toLowerCase().replace(/_/g, " ");
const pct = (x: number) => `${(x * 100).toFixed(0)}%`;

export default function VideoTestPanel({ videoRef, canvasRef, getEngine, renewEngine, getClassifier, disabled, onBusy }: Props) {
  const [files, setFiles] = useState<File[]>([]);
  const [records, setRecords] = useState<TestRecord[]>([]);
  const [running, setRunning] = useState(false);
  const [message, setMessage] = useState("");
  const [modelLabel, setModelLabel] = useState("");
  const abort = useRef<AbortController | null>(null);

  const summary = summarise(records);

  async function run() {
    if (!files.length || !videoRef.current || !canvasRef.current) return;
    abort.current = new AbortController();
    setRecords([]);
    setRunning(true);
    onBusy(true);
    try {
      setMessage("Loading the tracking and sign models…");
      const [engine, classifier] = await Promise.all([getEngine(), getClassifier()]);
      setModelLabel(classifier.label);
      setMessage("");
      await runVideoTest({
        files, video: videoRef.current, canvas: canvasRef.current, engine, renewEngine, classifier, signal: abort.current.signal,
        onRecord: (_r, all) => { setRecords([...all]); setMessage(`Tested ${all.length} of ${files.length}…`); },
      });
      setMessage(abort.current.signal.aborted ? "Stopped." : "Finished.");
    } catch (e) {
      setMessage(`The test could not run: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setRunning(false);
      onBusy(false);
    }
  }

  function download() {
    const url = URL.createObjectURL(new Blob([toCsv(records, modelLabel)], { type: "text/csv" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "browser_test_results.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="panel vtest" aria-labelledby="vtest-heading">
      <h3 id="vtest-heading">Test with video files</h3>
      <p className="fine">
        Plays each clip once, at normal speed, through the same tracking, sign detection and model as the live camera,
        and checks the guess against the answer in the file name (<code>SIGN__id.mp4</code>). Turn the camera off first.
      </p>
      <div className="controls">
        <label className="btn btn--file">
          Choose video files
          <input type="file" accept="video/*" multiple disabled={disabled || running} className="sr-only"
            onChange={(e) => { setFiles(Array.from(e.target.files ?? []).sort((a, b) => a.name.localeCompare(b.name))); setRecords([]); setMessage(""); }} />
        </label>
        <button type="button" className="btn btn--primary" onClick={run} disabled={disabled || running || files.length === 0}>
          Run test{files.length ? ` (${files.length} clips)` : ""}
        </button>
        {running && <button type="button" className="btn" onClick={() => abort.current?.abort()}>Stop</button>}
        {records.length > 0 && !running && <button type="button" className="btn" onClick={download}>Download results (CSV)</button>}
      </div>
      {disabled && <p className="advice advice--warn">Stop the camera to run a video test.</p>}
      <p className="advice" role="status" aria-live="polite">{message}</p>

      {records.length > 0 && (
        <>
          <p className="best-line" aria-live="polite">
            <strong>{summary.n}</strong> clips: first guess right <strong>{pct(summary.top1)}</strong> (±{(summary.ci1 * 100).toFixed(0)}),
            right sign in the top five <strong>{pct(summary.top5)}</strong> (±{(summary.ci5 * 100).toFixed(0)}).
            {summary.noSign > 0 && ` No sign was found in ${summary.noSign}.`}
            {summary.errors > 0 && ` The tracker could not process ${summary.errors} (see the table).`}
          </p>
          <p className="fine">Model tested: {modelLabel}.</p>
          <p className="fine">
            For comparison, Python scored {PYTHON_RESULT.top1}% and {PYTHON_RESULT.top5}% on all {PYTHON_RESULT.videos} test videos.
            With few clips the margin (±, about 95% sure) is wide: do not read small differences as real.
          </p>
          <div className="table-wrap">
            <table>
              <caption className="sr-only">Results for each clip</caption>
              <thead><tr><th scope="col">Answer</th><th scope="col">First guess</th><th scope="col">Rank of answer</th><th scope="col">Result</th></tr></thead>
              <tbody>
                {records.map((r) => (
                  <tr key={r.file} className={r.rank === 1 ? "ok" : r.rank > 1 ? "near" : "miss"}>
                    <td>{pretty(r.expected)}</td>
                    <td>{pretty(r.predicted)}</td>
                    <td>{r.rank ? r.rank : "not in top 5"}</td>
                    <td>{r.rank === 1 ? "✓ right" : r.rank > 1 ? "~ in top 5" : "✗ missed"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
