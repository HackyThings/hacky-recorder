import { defineConfig } from "vite";

export default defineConfig({
  // Tauri serves the dev build from a fixed port and fails if it moves.
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
  },
  build: {
    // WebView2 on Windows 11 is current, so there is no reason to down-level.
    target: "chrome105",
    sourcemap: false,
  },
});
