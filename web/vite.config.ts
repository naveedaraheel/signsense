/// <reference types="vitest" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./" lets the static build work on GitHub Pages under any repo name.
export default defineConfig({
  base: "./",
  plugins: [react()],
  test: { environment: "node", include: ["src/tests/**/*.test.ts"] },
});
