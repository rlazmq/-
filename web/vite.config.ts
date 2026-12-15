import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Static site: data JSON is fetched from public/data (exported by the Python engine).
export default defineConfig({
  plugins: [react()],
  base: './',
  server: { host: '0.0.0.0', port: 3000 },
  preview: { host: '0.0.0.0', port: 3000 },
  test: {
    include: ['src/**/*.test.ts'],
    environment: 'node',
  },
});
