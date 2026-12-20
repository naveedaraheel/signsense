import { downloadRecordings } from "../core/exportRecordings";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { describeCameraError, isCameraSupported } from "../core/camera";
import { drawFrame } from "../core/draw";
import { Ema, FpsMeter } from "../core/fps";
import { LandmarkEngine, type FrameLandmarks } from "../core/landmarks";
import { getAssets } from "../core/assets";
import type { ContextModel } from "../core/context";
import { Recogniser, loadClassifier, loadContext, type ShownResult } from "../core/recogniser";
import { MIN_SAMPLES, PersonalModel, evaluatePersonal, type EvalResult } from "../core/personal";
import { KEEP_FLAG, idbBackend } from "../core/personalStore";
import { DEFAULT_PREFS, type Prefs } from "../core/prefs";
import { addWord, finishTurn, removeAt, replaceAt, type Turn, type Word } from "../core/sentence";
import type { Scenario, SignCandidate } from "../types";
import RecognitionPanel, { type ModelStatus } from "./RecognitionPanel";
import TeachPanel from "./TeachPanel";
import VideoTestPanel from "./VideoTestPanel";
import type { SignClassifier } from "../core/classifier";
import {
  describeHands, lightingLabel, lightingStatus, meanLuminance, trackingAdvice,
  type Lighting,
} from "../core/tracking";

type Phase = "idle" | "starting" | "loading" | "running" | "error";
const TARGET_FPS = 15; // NFR-2

interface Timing { hands: number; pose: number; face: number; frame: number }
interface Readout { hands: number; pose: boolean; face: boolean; fps: number; lighting: Lighting; ms: Timing }
const NO_MS: Timing = { hands: 0, pose: 0, face: 0, frame: 0 };
const EMPTY: Readout = { hands: 0, pose: false, face: false, fps: 0, lighting: "ok", ms: NO_MS };

export default function CameraView({ prefs = DEFAULT_PREFS }: { prefs?: Prefs }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const engineRef = useRef<Promise<LandmarkEngine> | null>(null); // one shared load
  const rafRef = useRef(0);
  const runId = useRef(0); // lets a loop know it has been cancelled
  const faceOnRef = useRef(true);
  const recRef = useRef<Recogniser | null>(null);
  const clfRef = useRef<SignClassifier | null>(null);

  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState<string | null>(null);
  const [faceOn, setFaceOn] = useState(true);
  const [readout, setReadout] = useState<Readout>(EMPTY);
  const [delegate, setDelegate] = useState<string>("");
  const [model, setModel] = useState<ModelStatus>({ kind: "idle" });
  const [signing, setSigning] = useState(false);
  const [results, setResults] = useState<ShownResult[]>([]);
  const [testing, setTesting] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [offline, setOffline] = useState<boolean | null>(null);
  const [context, setContext] = useState<ContextModel | null>(null);
  const [scenario, setScenario] = useState<Scenario>("general");
  const [useContext, setUseContext] = useState(true);
  const [focus, setFocus] = useState(false); // off until `python -m src.focus_eval` shows a gain on real clips
  const [words, setWords] = useState<Word[]>([]);
  const [history, setHistory] = useState<Turn[]>([]);
  const sentence = useMemo(() => words.map((w) => w.gloss), [words]);
  useEffect(() => { if (!prefs.history) setHistory([]); }, [prefs.history]);
  const [handledEnd, setHandledEnd] = useState<number | null>(null);
  const latestEnd = results[0]?.end ?? null;

  // taught signs (FR-19)
  const personalRef = useRef(new PersonalModel());
  const teachRef = useRef<string | null>(null);
  const keepRef = useRef(false);
  const [teachWord, setTeachWord] = useState<string | null>(null);
  const [taughtVersion, setTaughtVersion] = useState(0);
  const [usePersonal, setUsePersonal] = useState(true);
  const [keep, setKeep] = useState(false);
  const [keepError, setKeepError] = useState<string | null>(null);
  const [classes, setClasses] = useState<string[]>([]);
  const [teachNote, setTeachNote] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const [evaluation, setEvaluation] = useState<EvalResult | null>(null);
  const [gamma, setGamma] = useState(personalRef.current.gamma);
  teachRef.current = teachWord;
  keepRef.current = keep;

  const getEngine = useCallback(() => {
    if (!engineRef.current) {
      const p = LandmarkEngine.create();
      engineRef.current = p;
      p.catch(() => { if (engineRef.current === p) engineRef.current = null; });
    }
    return engineRef.current;
  }, []);
  /** Closes the tracker and builds a fresh one. MediaPipe cannot recover from some internal errors. */
  const renewEngine = useCallback(async () => {
    const old = engineRef.current;
    engineRef.current = null;
    try { (await old)?.close(); } catch { /* it was already broken */ }
    return getEngine();
  }, [getEngine]);
  const getClassifier = useCallback(async () => {
    if (!clfRef.current) clfRef.current = await loadClassifier();
    return clfRef.current;
  }, []);

  faceOnRef.current = faceOn;

  /** Call after the taught signs changed: re-orders the guesses, and saves if the user opted in. */
  const taughtChanged = useCallback(() => {
    setTaughtVersion((v) => v + 1);
    setEvaluation(null); // the old check no longer describes these examples
    if (keepRef.current) idbBackend.save(personalRef.current.all()).catch(() => setKeepError("Your signs could not be saved in this browser."));
  }, []);

  // load signs the user chose to keep earlier (the flag exists only if they opted in)
  useEffect(() => {
    let flag = false;
    try { flag = localStorage.getItem(KEEP_FLAG) === "1"; } catch { /* storage blocked: nothing was kept */ }
    if (!flag) return;
    setKeep(true);
    idbBackend.load()
      .then((s) => { personalRef.current.replaceAll(s); setTaughtVersion((v) => v + 1); })
      .catch(() => setKeepError("Your saved signs could not be read from this browser."));
  }, []);

  const changeKeep = useCallback((on: boolean) => {
    setKeepError(null);
    try {
      if (on) {
        localStorage.setItem(KEEP_FLAG, "1");
        idbBackend.save(personalRef.current.all()).catch(() => setKeepError("Your signs could not be saved in this browser."));
      } else {
        localStorage.removeItem(KEEP_FLAG);
        idbBackend.clear().catch(() => { /* nothing was stored */ });
      }
      setKeep(on);
    } catch {
      setKeepError("This browser does not allow saving here, so your signs stay in memory only.");
    }
  }, []);

  const suggested = useMemo(() => {
    if (!context || classes.length === 0) return [];
    const known = new Set(classes), count = new Map<string, number>();
    for (const ph of context.allPhrases()) for (const g of ph.gloss) if (known.has(g)) count.set(g, (count.get(g) ?? 0) + 1);
    return [...count.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, 10).map(([g]) => g);
  }, [context, classes]);

  const startTeach = useCallback((w: string | null) => {
    setTeachWord(w);
    setTeachNote(null);
  }, []);

  const runCheck = useCallback(async () => {
    const clf = clfRef.current;
    if (!clf) return;
    setChecking(true);
    try {
      const samples = personalRef.current.all().filter((s) => (personalRef.current.counts()[s.gloss] ?? 0) >= MIN_SAMPLES);
      const probs: Float32Array[] = [];
      for (const s of samples) probs.push((await clf.classifySequence(s.seq)).probs);
      const ev = evaluatePersonal(samples, probs, clf.classes);
      personalRef.current.gamma = ev.bestGamma;
      setGamma(ev.bestGamma);
      setEvaluation(ev);
      setTaughtVersion((v) => v + 1);
    } catch (e) {
      setTeachNote(`The check failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setChecking(false);
    }
  }, []);

  const stop = useCallback(() => {
    runId.current++;
    cancelAnimationFrame(rafRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    const c = canvasRef.current;
    c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
    recRef.current?.reset();
    setSigning(false);
    setNotice(null);
    setReadout(EMPTY);
    setPhase("idle");
  }, []);

  const runLoop = useCallback((first: LandmarkEngine) => {
    let engine = first;
    let recovering = false;
    const id = ++runId.current;
    const video = videoRef.current!;
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const probe = document.createElement("canvas");
    probe.width = 32; probe.height = 24;
    const probeCtx = probe.getContext("2d", { willReadFrequently: true })!;
    const rec = recRef.current;
    const meter = new FpsMeter(30);
    const eh = new Ema(), ep = new Ema(), ef = new Ema(), ea = new Ema();
    let lastVideoTime = -1, lastUi = 0, lastLight = 0, lighting: Lighting = "ok";

    const frame = () => {
      if (id !== runId.current) return;
      rafRef.current = requestAnimationFrame(frame);
      if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
      lastVideoTime = video.currentTime;
      if (canvas.width !== video.videoWidth) { canvas.width = video.videoWidth; canvas.height = video.videoHeight; }

      const now = performance.now();
      const faceWanted = faceOnRef.current;
      if (recovering) return;
      let result: FrameLandmarks;
      try {
        result = engine.detect(video, faceWanted);
      } catch {
        // an internal tracker error: build a new tracker instead of leaving recognition dead
        recovering = true;
        rec?.reset();
        setNotice("The tracker hit an error and is restarting. Keep going in a moment.");
        renewEngine()
          .then((fresh) => { engine = fresh; recovering = false; setNotice(null); })
          .catch(() => setError("The tracker stopped and could not restart. Reload the page."));
        return;
      }
      drawFrame(ctx, result);
      rec?.push(result, now);
      meter.tick(now);
      const t = result.timings; // null = model skipped this frame, so do not average it in
      if (t.hands !== null) eh.update(t.hands);
      if (t.pose !== null) ep.update(t.pose);
      if (faceWanted && t.face !== null) ef.update(t.face);
      ea.update(performance.now() - now); // whole frame: models + drawing

      if (now - lastLight > 500) {
        probeCtx.drawImage(video, 0, 0, 32, 24);
        lighting = lightingStatus(meanLuminance(probeCtx.getImageData(0, 0, 32, 24).data));
        lastLight = now;
      }
      if (now - lastUi > 250) { // update the page 4 times a second, not every frame
        setReadout({
          hands: result.hands.length, pose: !!result.pose, face: !!result.face, fps: meter.fps, lighting,
          ms: { hands: eh.value, pose: ep.value, face: faceWanted ? ef.value : 0, frame: ea.value },
        });
        setSigning(rec?.state === "signing");
        lastUi = now;
      }
    };
    rafRef.current = requestAnimationFrame(frame);
  }, [renewEngine]);

  const start = useCallback(async () => {
    setError(null);
    if (!isCameraSupported()) {
      setError("This browser cannot use the camera. Try a recent Chrome, Edge, Firefox or Safari.");
      setPhase("error");
      return;
    }
    try {
      setPhase("starting");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current!;
      video.srcObject = stream;
      await video.play();
    } catch (e) {
      stop();
      setError(describeCameraError(e));
      setPhase("error");
      return;
    }

    if (!recRef.current) {
      recRef.current = new Recogniser(
        (r) => {
          const word = teachRef.current;
          if (word) { // teaching: store this sign as an example of the chosen word instead of showing guesses
            personalRef.current.add(word, r.seq);
            setTeachNote(`Saved example ${personalRef.current.counts()[word]} of “${word.toLowerCase().replace(/_/g, " ")}”.`);
            taughtChanged();
          } else {
            setResults((prev) => [r, ...prev].slice(0, 6));
          }
        },
        (e) => setModel({ kind: "error", message: `Recognition failed: ${e instanceof Error ? e.message : String(e)}` }),
      );
    }
    getAssets().then((a) => setOffline(a.offline)).catch(() => setOffline(false));
    if (!context) loadContext().then(setContext).catch(() => setContext(null)); // optional: guesses still work without it
    if (!recRef.current.ready) { // load the sign model alongside the tracking models
      setModel({ kind: "loading" });
      getClassifier()
        .then((c) => { recRef.current?.setClassifier(c); setClasses(c.classes); setModel({ kind: "ready" }); })
        .catch((e: unknown) => {
          const msg = e instanceof Error ? e.message : String(e);
          setModel({ kind: "error", message: msg.includes("classes.json")
            ? "The sign model file is missing from this site, so signs cannot be recognised yet."
            : `The sign model could not be loaded: ${msg}` });
        });
    } else {
      setModel({ kind: "ready" });
    }

    setPhase("loading"); // the preview is already visible while the models download
    let engine: LandmarkEngine;
    try {
      if (!engineRef.current) engineRef.current = LandmarkEngine.create();
      engine = await engineRef.current;
    } catch {
      engineRef.current = null;
      stop();
      setError("The tracking models could not be loaded. Check your internet connection and try again.");
      setPhase("error");
      return;
    }
    if (!streamRef.current) return; // the user pressed Stop while models were loading
    setDelegate(engine.delegate);
    setPhase("running");
    runLoop(engine);
  }, [runLoop, stop, getClassifier, context, taughtChanged]);

  useEffect(() => () => {
    stop();
    engineRef.current?.then((e) => e.close()).catch(() => {});
    engineRef.current = null;
  }, [stop]);

  const active = phase === "starting" || phase === "loading" || phase === "running";
  const running = phase === "running";
  const advice = running
    ? trackingAdvice({ hands: readout.hands, pose: readout.pose, lighting: readout.lighting })
    : "";
  const fpsOk = readout.fps >= TARGET_FPS;

  return (
    <section className="camera" aria-labelledby="camera-heading">
      <h2 id="camera-heading" className="sr-only">Camera and tracking</h2>

      <div className="stage">
        <div className="mirror">
          <video ref={videoRef} playsInline muted aria-label="Live camera preview" />
          <canvas ref={canvasRef} aria-hidden="true" />
        </div>
        {!active && (
          <p className="stage-note">
            {phase === "error" ? "The camera is off." : "The camera is off. Press Start camera to begin."}
          </p>
        )}
        {phase === "loading" && (
          <p className="stage-note stage-note--over" role="status">
            Loading tracking models (about 15 MB, first time only)…
          </p>
        )}
      </div>

      <div className="controls">
        <button type="button" className="btn btn--primary" onClick={active ? stop : start} disabled={testing}>
          {active ? "Stop camera" : "Start camera"}
        </button>
        <label className="check">
          <input type="checkbox" checked={faceOn} onChange={(e) => setFaceOn(e.target.checked)} />
          Track face
        </label>
      </div>

      {running && <p className={`advice ${advice !== "Tracking is working." ? "advice--warn" : ""}`} role="status">{advice}</p>}
      {error && <p className="alert" role="alert">{error}</p>}
      {notice && <p className="advice advice--warn" role="status">{notice}</p>}

      <RecognitionPanel model={model} running={running} signing={signing} faceOn={faceOn} results={results}
        context={context} scenario={scenario} onScenario={setScenario} useContext={useContext} onUseContext={setUseContext}
        sentence={sentence} handledEnd={handledEnd}
        words={words} prefs={prefs} history={history}
        onConfirm={(gloss: string, prob: number, alts: SignCandidate[]) => { setWords((w) => addWord(w, { gloss, prob, alts })); setHandledEnd(latestEnd); }}
        onSkip={() => setHandledEnd(latestEnd)}
        onUndo={() => setWords((w) => w.slice(0, -1))}
        onClear={() => { setWords([]); setHandledEnd(latestEnd); }}
        onEditWord={(i: number, gloss: string | null) => setWords((w) => (gloss === null ? removeAt(w, i) : replaceAt(w, i, gloss)))}
        onFinish={(english: string) => { if (prefs.history) setHistory((h) => finishTurn(h, words, english, Date.now())); setWords([]); setHandledEnd(latestEnd); }}
        onClearHistory={() => setHistory([])}
        personal={personalRef.current} usePersonal={usePersonal} taughtVersion={taughtVersion} focus={focus} onFocus={setFocus} />

      <details className="more">
        <summary className="btn btn--small">More tools: teach my signs, tracking details, accuracy test</summary>
      <TeachPanel onExport={() => downloadRecordings(personalRef.current.all())} classes={classes} suggested={suggested} counts={personalRef.current.counts()} ready={running && model.kind === "ready"}
        teachWord={teachWord} onTeach={startTeach} note={teachNote}
        usePersonal={usePersonal} onUsePersonal={setUsePersonal} keep={keep} onKeep={changeKeep} keepError={keepError}
        active={personalRef.current.active} gamma={gamma}
        onRemoveLast={(g) => { personalRef.current.removeLast(g); taughtChanged(); }}
        onRemoveWord={(g) => { personalRef.current.removeWord(g); taughtChanged(); }}
        onClearAll={() => { personalRef.current.clear(); setTeachWord(null); taughtChanged(); if (keepRef.current) idbBackend.clear().catch(() => {}); }}
        onCheck={runCheck} checking={checking} evaluation={evaluation} />

      <div className="panel track" aria-labelledby="tracking-heading">
        <h3 id="tracking-heading">Tracking</h3>
        <p className="advice">{running ? advice : "Start the camera to see tracking status."}</p>
        <dl className="rows">
          <Row label="Hands" ok={readout.hands > 0} text={running ? describeHands(readout.hands) : "–"} off={!running} />
          <Row label="Body" ok={readout.pose} text={running ? (readout.pose ? "Detected" : "Not detected") : "–"} off={!running} />
          <Row label="Face" ok={readout.face} text={running ? (faceOn ? (readout.face ? "Detected" : "Not detected") : "Turned off") : "–"} off={!running || !faceOn} />
          <Row label="Lighting" ok={readout.lighting === "ok"} text={running ? lightingLabel(readout.lighting) : "–"} off={!running} />
          <Row label="Speed" ok={fpsOk} text={running ? `${readout.fps.toFixed(0)} frames/s (${fpsOk ? "fast enough" : `below ${TARGET_FPS}`})` : "–"} off={!running} />
          <Row label="Model time" ok text={running ? `hands ${readout.ms.hands.toFixed(0)} ms, body ${readout.ms.pose.toFixed(0)} ms, face ${faceOn ? readout.ms.face.toFixed(0) : "off"} ms, whole frame ${readout.ms.frame.toFixed(0)} ms` : "–"} off={!running} />
        </dl>
        {offline !== null && <p className="fine">{offline ? "Using files stored on this computer: no internet needed." : "Helper files are loaded from the internet."}</p>}
        {running && <p className="fine">Processing on your {delegate === "GPU" ? "graphics chip" : "processor"}. Video stays on this device.</p>}
      </div>

      <VideoTestPanel videoRef={videoRef} canvasRef={canvasRef} getEngine={getEngine} renewEngine={renewEngine} getClassifier={getClassifier}
        disabled={active} onBusy={setTesting} />
      </details>
    </section>
  );
}

function Row({ label, ok, text, off }: { label: string; ok: boolean; text: string; off: boolean }) {
  const mark = off ? "" : ok ? "✓" : "!";
  return (
    <div className={`row ${off ? "" : ok ? "row--ok" : "row--warn"}`}>
      <dt>{label}</dt>
      <dd><span aria-hidden="true" className="mark">{mark}</span>{text}</dd>
    </div>
  );
}
