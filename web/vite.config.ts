/// <reference types="vitest" />
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

// onnxruntime-web is told to fetch its .wasm file from a CDN (see ORT_WASM_PATHS in
// src/core/classifier.ts), so the 15 MB copy that Vite would bundle automatically is never used.
// Leaving it out keeps the site small.
const dropBundledWasm = (): Plugin => ({
  name: "drop-bundled-ort-wasm",
  generateBundle(_options, bundle) {
    for (const name of Object.keys(bundle)) if (name.endsWith(".wasm")) delete bundle[name];
  },
});

// base "./" lets the static build work on GitHub Pages under any repo name.
export default defineConfig({
  base: "./",
  plugins: [react(), dropBundledWasm()],
  test: { environment: "node", include: ["src/tests/**/*.test.ts"] },
});
