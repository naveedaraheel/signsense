/** Rolling frames-per-second meter. Pure logic, no browser APIs (easy to test). */
export class FpsMeter {
  private times: number[] = [];

  constructor(private readonly windowSize = 30) {}

  /** Call once per processed frame with a timestamp in milliseconds. */
  tick(nowMs: number): void {
    this.times.push(nowMs);
    if (this.times.length > this.windowSize) this.times.shift();
  }

  /** Average FPS over the recent window; 0 until two frames have been seen. */
  get fps(): number {
    const n = this.times.length;
    if (n < 2) return 0;
    const span = this.times[n - 1] - this.times[0];
    return span > 0 ? ((n - 1) * 1000) / span : 0;
  }

  reset(): void {
    this.times = [];
  }
}

/** Exponential moving average, to smooth jumpy timings for display. */
export class Ema {
  value = 0;
  private seeded = false;

  constructor(private readonly alpha = 0.1) {}

  update(x: number): number {
    this.value = this.seeded ? this.value + this.alpha * (x - this.value) : x;
    this.seeded = true;
    return this.value;
  }
}
