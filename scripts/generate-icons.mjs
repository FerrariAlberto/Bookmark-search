import { deflateSync } from "node:zlib";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const outDir = path.join(root, "public", "icons");

function crc32(buf) {
  let crc = ~0;
  for (let i = 0; i < buf.length; i += 1) {
    crc ^= buf[i];
    for (let j = 0; j < 8; j += 1) crc = (crc >>> 1) ^ (0xedb88320 & -(crc & 1));
  }
  return ~crc >>> 0;
}

function chunk(type, data) {
  const typeBuf = Buffer.from(type);
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])));
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

function encodePng(size, rgba) {
  const raw = Buffer.alloc((size * 4 + 1) * size);
  for (let y = 0; y < size; y += 1) {
    raw[y * (size * 4 + 1)] = 0;
    rgba.copy(raw, y * (size * 4 + 1) + 1, y * size * 4, (y + 1) * size * 4);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk("IHDR", ihdr),
    chunk("IDAT", deflateSync(raw)),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

function setPixel(rgba, size, x, y, r, g, b, a = 255) {
  if (x < 0 || y < 0 || x >= size || y >= size) return;
  const i = (y * size + x) * 4;
  rgba[i] = r;
  rgba[i + 1] = g;
  rgba[i + 2] = b;
  rgba[i + 3] = a;
}

function fillCircle(rgba, size, cx, cy, radius, color) {
  const r2 = radius * radius;
  for (let y = Math.floor(cy - radius); y <= Math.ceil(cy + radius); y += 1) {
    for (let x = Math.floor(cx - radius); x <= Math.ceil(cx + radius); x += 1) {
      const dx = x - cx;
      const dy = y - cy;
      if (dx * dx + dy * dy <= r2) setPixel(rgba, size, x, y, ...color);
    }
  }
}

function drawIcon(size, maskable = false) {
  const rgba = Buffer.alloc(size * size * 4);
  const pad = maskable ? Math.round(size * 0.1) : 0;
  const radius = maskable ? 0 : Math.round(size * 0.22);
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const insetX = Math.min(x, size - 1 - x);
      const insetY = Math.min(y, size - 1 - y);
      let inside = true;
      if (!maskable && insetX < radius && insetY < radius) {
        const dx = radius - insetX;
        const dy = radius - insetY;
        inside = dx * dx + dy * dy <= radius * radius;
      }
      if (inside) setPixel(rgba, size, x, y, 0, 0, 0);
    }
  }

  const scale = (size - pad * 2) / 128;
  const ox = pad;
  const oy = pad;
  const map = (v) => v * scale;

  // Bookmark body
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const lx = (x - ox) / scale;
      const ly = (y - oy) / scale;
      const inRect = lx >= 38 && lx <= 86 && ly >= 24 && ly <= 78;
      const inTip = ly > 78 && ly <= 104 && Math.abs(lx - 62) <= (104 - ly) * 0.95;
      if (inRect || inTip) setPixel(rgba, size, x, y, 29, 155, 240);
    }
  }

  fillCircle(rgba, size, ox + map(86), oy + map(86), map(18), [0, 0, 0]);
  // ring
  const cx = ox + map(86);
  const cy = oy + map(86);
  const outer = map(20);
  const inner = map(13);
  for (let y = Math.floor(cy - outer - 2); y <= Math.ceil(cy + outer + 2); y += 1) {
    for (let x = Math.floor(cx - outer - 2); x <= Math.ceil(cx + outer + 2); x += 1) {
      const d = Math.hypot(x - cx, y - cy);
      if (d <= outer && d >= inner) setPixel(rgba, size, x, y, 255, 255, 255);
    }
  }
  for (let t = 0; t < map(18); t += 0.5) {
    const x = cx + map(12) + t * 0.75;
    const y = cy + map(12) + t * 0.75;
    fillCircle(rgba, size, x, y, Math.max(1.5, map(3.2)), [255, 255, 255]);
  }
  return encodePng(size, rgba);
}

await mkdir(outDir, { recursive: true });
await writeFile(path.join(outDir, "icon-192.png"), drawIcon(192));
await writeFile(path.join(outDir, "icon-512.png"), drawIcon(512));
await writeFile(path.join(outDir, "icon-512-maskable.png"), drawIcon(512, true));
await writeFile(path.join(outDir, "apple-touch-icon.png"), drawIcon(180));
console.log("Wrote PWA icons");
