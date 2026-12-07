import { useCallback, useEffect, useRef, useState } from "react";
import { describeCameraError, isCameraSupported } from "../core/camera";
import { drawFrame } from "../core/draw";
import { Ema, FpsMeter } from "../core/fps";
import { LandmarkEngine } from "../core/landmarks";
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

export default function CameraView() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const engineRef = useRef<Promise<LandmarkEngine> | null>(null); // one shared load
  const rafRef = useRef(0);
  const runId = useRef(0); // lets a loop know it has been cancelled
  const faceOnRef = useRef(true);

  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState<string | null>(null);
  const [faceOn, setFaceOn] = useState(true);
  const [readout, setReadout] = useState<Readout>(EMPTY);
  const [delegate, setDelegate] = useState<string>("");

  faceOnRef.current = faceOn;

  const stop = useCallback(() => {
    runId.current++;
    cancelAnimationFrame(rafRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    const c = canvasRef.current;
    c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
    setReadout(EMPTY);
    setPhase("idle");
  }, []);

  const runLoop = useCallback((engine: LandmarkEngine) => {
    const id = ++runId.current;
    const video = videoRef.current!;
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const probe = document.createElement("canvas");
    probe.width = 32; probe.height = 24;
    const probeCtx = probe.getContext("2d", { willReadFrequently: true })!;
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
      const result = engine.detect(video, faceWanted);
      drawFrame(ctx, result);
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
        lastUi = now;
      }
    };
    rafRef.current = requestAnimationFrame(frame);
  }, []);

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
  }, [runLoop, stop]);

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
        <button type="button" className="btn btn--primary" onClick={active ? stop : start}>
          {active ? "Stop camera" : "Start camera"}
        </button>
        <label className="check">
          <input type="checkbox" checked={faceOn} onChange={(e) => setFaceOn(e.target.checked)} />
          Track face
        </label>
      </div>

      {error && <p className="alert" role="alert">{error}</p>}

      <div className="panel" aria-labelledby="tracking-heading">
        <h3 id="tracking-heading">Tracking</h3>
        <p className={`advice ${running && advice !== "Tracking is working." ? "advice--warn" : ""}`} role="status">
          {running ? advice : "Start the camera to see tracking status."}
        </p>
        <dl className="rows">
          <Row label="Hands" ok={readout.hands > 0} text={running ? describeHands(readout.hands) : "–"} off={!running} />
          <Row label="Body" ok={readout.pose} text={running ? (readout.pose ? "Detected" : "Not detected") : "–"} off={!running} />
          <Row label="Face" ok={readout.face} text={running ? (faceOn ? (readout.face ? "Detected" : "Not detected") : "Turned off") : "–"} off={!running || !faceOn} />
          <Row label="Lighting" ok={readout.lighting === "ok"} text={running ? lightingLabel(readout.lighting) : "–"} off={!running} />
          <Row label="Speed" ok={fpsOk} text={running ? `${readout.fps.toFixed(0)} frames/s (${fpsOk ? "fast enough" : `below ${TARGET_FPS}`})` : "–"} off={!running} />
          <Row label="Model time" ok text={running ? `hands ${readout.ms.hands.toFixed(0)} ms, body ${readout.ms.pose.toFixed(0)} ms, face ${faceOn ? readout.ms.face.toFixed(0) : "off"} ms, whole frame ${readout.ms.frame.toFixed(0)} ms` : "–"} off={!running} />
        </dl>
        {running && <p className="fine">Processing on your {delegate === "GPU" ? "graphics chip" : "processor"}. Video stays on this device.</p>}
      </div>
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
