/**
 * MediaPipe wrapper (FR-2). Runs hand, body and face landmarkers in the browser.
 * No video or landmarks are sent anywhere: only the model files are downloaded.
 */
import { FaceLandmarker, FilesetResolver, HandLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";
import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import { CADENCE, isDue } from "./schedule";

// Keep this equal to the installed @mediapipe/tasks-vision version in package.json.
const MEDIAPIPE_VERSION = "1.3.0";
const WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
const MODEL_BASE = "https://storage.googleapis.com/mediapipe-models";
const MODELS = {
  hand: `${MODEL_BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
  pose: `${MODEL_BASE}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`,
  face: `${MODEL_BASE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
};

export type { NormalizedLandmark };

export interface FrameLandmarks {
  hands: NormalizedLandmark[][];
  /** Model's own labels. NOT used yet: the model assumes a mirrored image, ours is not. */
  handedness: string[];
  pose: NormalizedLandmark[] | null;
  face: NormalizedLandmark[] | null;
  /** Milliseconds each model took on this frame; null if it was skipped (result reused). */
  timings: { hands: number | null; pose: number | null; face: number | null };
}

export type Delegate = "GPU" | "CPU";

export class LandmarkEngine {
  private lastTs = 0;
  private frame = 0;
  private last: Omit<FrameLandmarks, "timings"> = { hands: [], handedness: [], pose: null, face: null };

  private constructor(
    private readonly hands: HandLandmarker,
    private readonly pose: PoseLandmarker,
    private readonly face: FaceLandmarker,
    readonly delegate: Delegate,
  ) {}

  /**
   * Downloads and starts the three models. By default tries the GPU, falls back to the CPU.
   * Open the page with ?delegate=cpu or ?delegate=gpu to force one (for speed tests).
   */
  static async create(): Promise<LandmarkEngine> {
    const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
    const forced = new URLSearchParams(globalThis.location?.search ?? "").get("delegate");
    if (forced === "cpu") return LandmarkEngine.build(fileset, "CPU");
    if (forced === "gpu") return LandmarkEngine.build(fileset, "GPU");
    try {
      return await LandmarkEngine.build(fileset, "GPU");
    } catch {
      return await LandmarkEngine.build(fileset, "CPU");
    }
  }

  private static async build(
    fileset: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>,
    delegate: Delegate,
  ): Promise<LandmarkEngine> {
    const base = (url: string) => ({ modelAssetPath: url, delegate });
    const results = await Promise.allSettled([
      HandLandmarker.createFromOptions(fileset, { baseOptions: base(MODELS.hand), runningMode: "VIDEO", numHands: 2 }),
      PoseLandmarker.createFromOptions(fileset, { baseOptions: base(MODELS.pose), runningMode: "VIDEO", numPoses: 1 }),
      FaceLandmarker.createFromOptions(fileset, { baseOptions: base(MODELS.face), runningMode: "VIDEO", numFaces: 1 }),
    ]);
    const failed = results.find((r) => r.status === "rejected");
    if (failed) {
      for (const r of results) if (r.status === "fulfilled") r.value.close(); // do not leak
      throw (failed as PromiseRejectedResult).reason;
    }
    const [h, p, f] = results.map((r) => (r as PromiseFulfilledResult<unknown>).value);
    return new LandmarkEngine(h as HandLandmarker, p as PoseLandmarker, f as FaceLandmarker, delegate);
  }

  /** Process one video frame. `withFace=false` skips the face model to save time. */
  detect(video: HTMLVideoElement | HTMLCanvasElement, withFace: boolean): FrameLandmarks {
    const ts = Math.max(performance.now(), this.lastTs + 1); // MediaPipe needs increasing timestamps
    this.lastTs = ts;
    const frame = this.frame++;
    const timings: FrameLandmarks["timings"] = { hands: null, pose: null, face: null };

    if (isDue(frame, CADENCE.hands)) {
      const t = performance.now();
      const h = this.hands.detectForVideo(video, ts);
      this.last.hands = h.landmarks;
      this.last.handedness = h.handedness.map((c) => c[0]?.categoryName ?? "");
      timings.hands = performance.now() - t;
    }
    if (isDue(frame, CADENCE.pose)) {
      const t = performance.now();
      this.last.pose = this.pose.detectForVideo(video, ts).landmarks[0] ?? null;
      timings.pose = performance.now() - t;
    }
    if (!withFace) {
      this.last.face = null;
    } else if (isDue(frame, CADENCE.face)) {
      const t = performance.now();
      this.last.face = this.face.detectForVideo(video, ts).faceLandmarks[0] ?? null;
      timings.face = performance.now() - t;
    }
    return { ...this.last, timings };
  }

  /**
   * Forget the previous picture: run blank frames through every model (video mode tracks hands from
   * frame to frame) and clear the cached results. Used between unrelated test videos.
   */
  reset(blank: HTMLCanvasElement): void {
    for (let i = 0; i < 2; i++) {
      const ts = Math.max(performance.now(), this.lastTs + 1);
      this.lastTs = ts;
      this.hands.detectForVideo(blank, ts);
      this.pose.detectForVideo(blank, ts);
      this.face.detectForVideo(blank, ts);
    }
    this.frame = 0;
    this.last = { hands: [], handedness: [], pose: null, face: null };
  }

  close(): void {
    this.hands.close();
    this.pose.close();
    this.face.close();
  }
}

export const HAND_CONNECTIONS = HandLandmarker.HAND_CONNECTIONS;
export const POSE_CONNECTIONS = PoseLandmarker.POSE_CONNECTIONS;
export const FACE_CONTOURS = FaceLandmarker.FACE_LANDMARKS_CONTOURS;
