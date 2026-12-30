import { defineConfig } from "vite";

export default defineConfig({
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: process.env.DEMO_SERVER_URL ?? "http://127.0.0.1:8790",
        changeOrigin: true,
      },
    },
  },
  worker: {
    format: "es",
  },
});
