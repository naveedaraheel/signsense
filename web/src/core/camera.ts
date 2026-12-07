/** Camera helpers (FR-1). */

export function isCameraSupported(): boolean {
  return typeof navigator !== "undefined" && !!navigator.mediaDevices?.getUserMedia;
}

/** Turns a getUserMedia error into a message that says what happened and what to do. */
export function describeCameraError(err: unknown): string {
  const name = (err as { name?: string } | null)?.name ?? "";
  switch (name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera access was blocked. Click the camera icon in the address bar, allow the camera, then press Start camera again.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No camera was found. Connect a camera and press Start camera again.";
    case "NotReadableError":
    case "AbortError":
      return "The camera is in use by another app. Close it (for example Zoom or Teams) and try again.";
    default:
      return "The camera could not be started. Reload the page and try again.";
  }
}
