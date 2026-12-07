/** Draws landmarks on a 2D canvas. Plain canvas code, no MediaPipe drawing helper. */
import type { FrameLandmarks, NormalizedLandmark } from "./landmarks";
import { FACE_CONTOURS, HAND_CONNECTIONS, POSE_CONNECTIONS } from "./landmarks";

interface Connection { start: number; end: number }

function lines(ctx: CanvasRenderingContext2D, pts: NormalizedLandmark[], conns: Connection[], color: string, width: number) {
  const w = ctx.canvas.width, h = ctx.canvas.height;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  for (const { start, end } of conns) {
    const a = pts[start], b = pts[end];
    if (!a || !b) continue;
    ctx.moveTo(a.x * w, a.y * h);
    ctx.lineTo(b.x * w, b.y * h);
  }
  ctx.stroke();
}

function dots(ctx: CanvasRenderingContext2D, pts: NormalizedLandmark[], color: string, radius: number) {
  const w = ctx.canvas.width, h = ctx.canvas.height;
  ctx.fillStyle = color;
  for (const p of pts) {
    ctx.beginPath();
    ctx.arc(p.x * w, p.y * h, radius, 0, Math.PI * 2);
    ctx.fill();
  }
}

export function drawFrame(ctx: CanvasRenderingContext2D, frame: FrameLandmarks): void {
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  if (frame.face) lines(ctx, frame.face, FACE_CONTOURS, "rgba(255,255,255,0.55)", 1);
  if (frame.pose) {
    lines(ctx, frame.pose, POSE_CONNECTIONS, "rgba(255,255,255,0.8)", 2);
    dots(ctx, frame.pose, "#ffffff", 3);
  }
  for (const hand of frame.hands) {
    lines(ctx, hand, HAND_CONNECTIONS, "#ffd54a", 3);
    dots(ctx, hand, "#2ee6d6", 4);
  }
}
