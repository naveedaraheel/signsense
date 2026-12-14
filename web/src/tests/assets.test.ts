import { describe, expect, it } from "vitest";
import { CDN_ASSETS, MEDIAPIPE_VERSION, ORT_VERSION, resolveAssets } from "../core/assets";

const manifest = {
  mediapipe: { wasm: "mediapipe/wasm", models: { hand: "mediapipe/models/h.task", pose: "mediapipe/models/p.task", face: "mediapipe/models/f.task" } },
  ort: "ort/",
};
const reply = (body: unknown, ok = true) => (async () => ({ ok, json: async () => body })) as unknown as typeof fetch;

describe("resolveAssets", () => {
  it("uses local files when the manifest exists", async () => {
    const a = await resolveAssets("/", reply(manifest));
    expect(a.offline).toBe(true);
    expect(a.mediapipeWasm).toBe("/vendor/mediapipe/wasm");
    expect(a.models.hand).toBe("/vendor/mediapipe/models/h.task");
    expect(a.ortWasmPaths).toBe("/vendor/ort/");
  });
  it("falls back to the CDNs when there is no manifest", async () => {
    expect(await resolveAssets("/", reply({}, false))).toEqual(CDN_ASSETS);
  });
  it("falls back when a development server answers with a web page instead of JSON", async () => {
    const html = (async () => ({ ok: true, json: async () => { throw new SyntaxError("Unexpected token <"); } })) as unknown as typeof fetch;
    expect(await resolveAssets("/", html)).toEqual(CDN_ASSETS);
  });
  it("falls back when the manifest is incomplete or the network fails", async () => {
    expect((await resolveAssets("/", reply({ ort: "ort/" }))).offline).toBe(false);
    const down = (async () => { throw new TypeError("Failed to fetch"); }) as unknown as typeof fetch;
    expect((await resolveAssets("/", down)).offline).toBe(false);
  });
  it("pins the CDN addresses to the installed versions", () => {
    expect(CDN_ASSETS.mediapipeWasm).toContain(`tasks-vision@${MEDIAPIPE_VERSION}`);
    expect(CDN_ASSETS.ortWasmPaths).toContain(`onnxruntime-web@${ORT_VERSION}`);
  });
});
