/**
 * Handwriting -> MNIST-style 28x28 preprocessing.
 *
 * The canvas is assumed to contain a white digit on black. The bounding box is
 * cropped, scaled so its longest side is 20 px, placed in 28x28, and shifted so
 * the intensity center of mass lands near (14, 14). This mirrors the standard
 * MNIST normalization and makes the browser drawing behave more like MNIST digits.
 */

export function preprocessCanvas(canvas: HTMLCanvasElement): number[] {
  const w = canvas.width;
  const h = canvas.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return new Array(784).fill(0);
  const image = ctx.getImageData(0, 0, w, h).data;
  const gray = new Float64Array(w * h);
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;
  const threshold = 0.08;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const v = (0.299 * image[idx] + 0.587 * image[idx + 1] + 0.114 * image[idx + 2]) / 255;
      gray[y * w + x] = v;
      if (v > threshold) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) return new Array(784).fill(0);

  const cropW = maxX - minX + 1;
  const cropH = maxY - minY + 1;
  const scale = 20 / Math.max(cropW, cropH);
  const targetW = Math.max(1, Math.min(20, Math.round(cropW * scale)));
  const targetH = Math.max(1, Math.min(20, Math.round(cropH * scale)));

  const temp = document.createElement('canvas');
  temp.width = targetW;
  temp.height = targetH;
  const tctx = temp.getContext('2d', { willReadFrequently: true });
  if (!tctx) return new Array(784).fill(0);
  tctx.imageSmoothingEnabled = true;
  tctx.imageSmoothingQuality = 'high';
  tctx.fillStyle = '#000';
  tctx.fillRect(0, 0, targetW, targetH);
  tctx.drawImage(canvas, minX, minY, cropW, cropH, 0, 0, targetW, targetH);
  const small = tctx.getImageData(0, 0, targetW, targetH).data;
  const resized = new Float64Array(targetW * targetH);
  let total = 0;
  let massX = 0;
  let massY = 0;
  for (let y = 0; y < targetH; y++) {
    for (let x = 0; x < targetW; x++) {
      const idx = (y * targetW + x) * 4;
      const v = Math.max(0, Math.min(1, (0.299 * small[idx] + 0.587 * small[idx + 1] + 0.114 * small[idx + 2]) / 255));
      resized[y * targetW + x] = v;
      total += v;
      massX += x * v;
      massY += y * v;
    }
  }
  if (total <= 1e-6) return new Array(784).fill(0);
  const comX = massX / total;
  const comY = massY / total;

  let x0 = Math.round((28 - targetW) / 2);
  let y0 = Math.round((28 - targetH) / 2);
  // Shift toward center of mass (14, 14), clamped so the digit stays inside 28x28.
  x0 += Math.round(14 - (x0 + comX));
  y0 += Math.round(14 - (y0 + comY));
  x0 = Math.max(0, Math.min(28 - targetW, x0));
  y0 = Math.max(0, Math.min(28 - targetH, y0));

  const out = new Array<number>(784).fill(0);
  for (let y = 0; y < targetH; y++) {
    for (let x = 0; x < targetW; x++) {
      out[(y0 + y) * 28 + (x0 + x)] = resized[y * targetW + x];
    }
  }
  return out;
}

/** Draw uint8 MNIST pixels (0..255, white on black) scaled into a canvas. */
export function drawPixelsToCanvas(canvas: HTMLCanvasElement, pixels: number[] | ArrayLike<number>): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.imageSmoothingEnabled = false;
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, w, h);
  const cw = w / 28;
  const ch = h / 28;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = Math.round(pixels[y * 28 + x] ?? 0);
      if (v <= 0) continue;
      ctx.fillStyle = `rgb(${v},${v},${v})`;
      ctx.fillRect(Math.floor(x * cw), Math.floor(y * ch), Math.ceil(cw), Math.ceil(ch));
    }
  }
}
