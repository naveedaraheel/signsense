import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BODY_LINES, HAND_LINES, SPEEDS, buildTimeline, locate, poseAt, type ClipLibrary } from "../core/avatar";

const SIZE = 360, X0 = -2.4, Y0 = -1.5, SPAN = 4.8; // visible area, in shoulder widths
const label = (g: string) => g.toLowerCase().replace(/_/g, " ");

interface Props { glosses: string[]; lib: ClipLibrary }

export default function AvatarPlayer({ glosses, lib }: Props) {
  const tl = useMemo(() => buildTimeline(glosses, lib), [glosses, lib]);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<number>(1);
  const tRef = useRef(0);
  tRef.current = t;

  useEffect(() => { setT(0); setPlaying(false); }, [tl]);

  useEffect(() => {
    if (!playing) return;
    let id = 0, last = performance.now();
    const tick = (now: number) => {
      const next = Math.min(tRef.current + (now - last) * speed, tl.total);
      last = now;
      setT(next);
      if (next >= tl.total) setPlaying(false); else id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, speed, tl.total]);

  const at = locate(tl, t);

  const draw = useCallback(() => {
    const c = canvas.current, ctx = c?.getContext("2d");
    if (!c || !ctx || !at) return;
    const css = getComputedStyle(c), ink = css.getPropertyValue("--ink").trim() || "#16212b", accent = css.getPropertyValue("--accent").trim() || "#0b6e78";
    const m = (p: [number, number]): [number, number] => [((p[0] - X0) / SPAN) * SIZE, ((p[1] - Y0) / SPAN) * SIZE];
    ctx.clearRect(0, 0, SIZE, SIZE);
    const seg = tl.segments[at.index];
    const pose = poseAt(lib, seg.clip, at.local, at.resting);
    ctx.lineCap = ctx.lineJoin = "round";
    const line = (a: [number, number], b: [number, number], w: number, col: string) => { ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath(); ctx.moveTo(...m(a)); ctx.lineTo(...m(b)); ctx.stroke(); };
    // torso and head
    const [ls, rs] = [pose.pose[1], pose.pose[2]];
    ctx.fillStyle = ink; ctx.globalAlpha = 0.12; ctx.beginPath();
    ctx.moveTo(...m(ls)); ctx.lineTo(...m(rs)); ctx.lineTo(...m([rs[0] - 0.1, 3.3])); ctx.lineTo(...m([ls[0] + 0.1, 3.3])); ctx.closePath(); ctx.fill();
    ctx.globalAlpha = 1; ctx.strokeStyle = ink; ctx.lineWidth = 3; ctx.beginPath();
    const [hx, hy] = m([pose.pose[0][0], pose.pose[0][1] - 0.1]); // the head follows the nose
    ctx.arc(hx, hy, 0.42 * (SIZE / SPAN), 0, Math.PI * 2); ctx.stroke();
    for (const [a, b] of BODY_LINES) line(pose.pose[a], pose.pose[b], 6, ink);
    pose.hands.forEach((h, s) => {
      if (!pose.handOn[s]) return;
      for (const [a, b] of HAND_LINES) line(h[a], h[b], 3, accent);
      ctx.fillStyle = accent;
      for (const p of h) { const [x, y] = m(p); ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2); ctx.fill(); }
    });
  }, [at, tl, lib]);
  useEffect(draw, [draw]);

  if (!tl.segments.length) return <p className="muted">None of these signs has a clip yet, so there is nothing to play.</p>;
  const current = tl.segments[at?.index ?? 0];
  return (
    <div className="avatar">
      <canvas ref={canvas} width={SIZE} height={SIZE} role="img"
        aria-label={`Animated figure signing: ${tl.segments.map((s) => label(s.gloss)).join(", ")}`} />
      <p className="avatar-now" aria-live="off">Now: <strong>{label(current.gloss)}</strong></p>
      <div className="avatar-controls">
        <button type="button" className="btn btn--primary" onClick={() => { if (!playing && t >= tl.total) setT(0); setPlaying(!playing); }}>
          {playing ? "Pause" : t >= tl.total && tl.total > 0 ? "Play again" : "Play"}
        </button>
        <button type="button" className="btn" onClick={() => { setT(0); setPlaying(true); }}>Replay</button>
        <label>Speed{" "}
          <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
            {SPEEDS.map((s) => <option key={s} value={s}>{s === 1 ? "Normal" : `${s}x (slower)`}</option>)}
          </select>
        </label>
      </div>
      <label className="avatar-scrub">Position
        <input type="range" min={0} max={Math.round(tl.total)} value={Math.round(t)} onChange={(e) => { setPlaying(false); setT(Number(e.target.value)); }} />
      </label>
      {tl.skipped.length > 0 && <p className="warn">No clip for: {tl.skipped.map(label).join(", ")}. They are skipped here, so sign them yourself.</p>}
    </div>
  );
}
