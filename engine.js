// VTF reading, block decoding and restoration. A port of vtf.py, bc.py and restore.py.
// Runs in the page (header parsing), in workers (the heavy part) and in Node (tests).

const NAMES = ['RGBA8888','ABGR8888','RGB888','BGR888','RGB565','I8','IA88','P8','A8','RGB888_BLUESCREEN','BGR888_BLUESCREEN','ARGB8888','BGRA8888','DXT1','DXT3','DXT5','BGRX8888','BGR565','BGRX5551','BGRA4444','DXT1_ONEBITALPHA','BGRA5551','UV88','UVWQ8888','RGBA16161616F','RGBA16161616','UVLX8888','R32F','RGB323232F','RGBA32323232F','NV_DST16','NV_DST24','NV_INTZ','NV_RAWZ','ATI_DST16','ATI_DST24','NV_NULL','ATI1N','ATI2N'];
const BPP = {RGBA8888:4,ABGR8888:4,RGB888:3,BGR888:3,RGB565:2,I8:1,IA88:2,P8:1,A8:1,RGB888_BLUESCREEN:3,BGR888_BLUESCREEN:3,ARGB8888:4,BGRA8888:4,BGRX8888:4,BGR565:2,BGRX5551:2,BGRA4444:2,BGRA5551:2,UV88:2,UVWQ8888:4,RGBA16161616F:8,RGBA16161616:8,UVLX8888:4,R32F:4,RGB323232F:12,RGBA32323232F:16};
export const BLOCK = {DXT1:8,DXT1_ONEBITALPHA:8,DXT3:16,DXT5:16,ATI1N:8,ATI2N:16};
const UNREADABLE = new Set(['P8','R32F','RGB323232F','RGBA32323232F']);
const ALPHA = new Set(['RGBA8888','ABGR8888','ARGB8888','BGRA8888','IA88','A8','BGRA4444','BGRA5551','RGBA16161616F','RGBA16161616','UVWQ8888']);

function imageSize(w, h, d, fmt) {
  return BLOCK[fmt] ? Math.max(1, (w + 3) >> 2) * Math.max(1, (h + 3) >> 2) * BLOCK[fmt] * d : w * h * d * BPP[fmt];
}

/** Parse a VTF. bytes: Uint8Array. Returns its header plus images: [{label, offset, size}]. */
export function parseVTF(bytes) {
  if (bytes.length < 64 || bytes[0] !== 86 || bytes[1] !== 84 || bytes[2] !== 70 || bytes[3] !== 0) throw new Error('This is not a VTF file.');
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  const minor = v.getUint32(8, true), flags = v.getUint32(20, true), startFrame = v.getUint16(26, true);
  const width = v.getUint16(16, true), height = v.getUint16(18, true);
  const frames = Math.max(1, v.getUint16(24, true)), mips = v.getUint8(56);
  const fmtId = v.getInt32(52, true), lowId = v.getInt32(57, true), lw = v.getUint8(61), lh = v.getUint8(62);
  const depth = minor >= 2 && bytes.length > 64 ? Math.max(1, v.getUint16(63, true)) : 1;
  const format = NAMES[fmtId] ?? `format ${fmtId}`;
  if (!width || !height) throw new Error('The header gives no image size.');
  if (!(BLOCK[format] || BPP[format]) || UNREADABLE.has(format)) throw new Error(`${format} textures are not supported.`);
  const faces = flags & 0x4000 ? (startFrame !== 0xffff && minor < 5 ? 7 : 6) : 1;
  let base = null;
  if (minor >= 3) {
    if (bytes.length < 80) throw new Error('The file is cut short.');
    const n = v.getUint32(68, true);
    for (let i = 0; i < n && 88 + 8 * i <= bytes.length; i++)
      if ((v.getUint32(80 + 8 * i, true) & 0xffffff) === 0x30) base = v.getUint32(84 + 8 * i, true);
    if (base === null) throw new Error('The file holds no image data.');
  } else {
    const low = NAMES[lowId];
    base = v.getUint32(12, true) + (low && lw && lh && (BLOCK[low] || BPP[low]) ? imageSize(lw, lh, 1, low) : 0);
  }
  for (let m = mips - 1; m > 0; m--)
    base += imageSize(Math.max(1, width >> m), Math.max(1, height >> m), Math.max(1, depth >> m), format) * frames * faces;
  const size = imageSize(width, height, 1, format), images = [];
  if (base + size * frames * faces * depth > bytes.length) throw new Error('The file is cut short: image data is missing.');
  for (let f = 0; f < frames; f++) for (let a = 0; a < faces; a++) for (let s = 0; s < depth; s++) {
    const p = [];
    if (frames > 1) p.push('frame' + f);
    if (faces > 1) p.push('face' + a);
    if (depth > 1) p.push('slice' + s);
    images.push({ label: p.join('_'), offset: base + size * (depth * (f * faces + a) + s), size });
  }
  return { width, height, format, flags, frames, faces, depth, images, compressed: !!BLOCK[format], normal: !!(flags & 0x80), version: '7.' + minor };
}

/** Does this image carry transparency worth keeping? */
export function hasAlpha(vtf, raw) {
  if (vtf.format !== 'DXT1') return vtf.compressed ? !vtf.format.startsWith('ATI') : ALPHA.has(vtf.format);
  const bw = Math.max(1, (vtf.width + 3) >> 2);
  for (let i = 0; i < raw.length; i += 8) {
    if ((raw[i] | raw[i + 1] << 8) > (raw[i + 2] | raw[i + 3] << 8)) continue;
    const bx = (i >> 3) % bw * 4, by = Math.floor((i >> 3) / bw) * 4;
    for (let p = 0; p < 16; p++)
      if ((raw[i + 4 + (p >> 2)] >> 2 * (p & 3) & 3) === 3 && bx + (p & 3) < vtf.width && by + (p >> 2) < vtf.height) return true;
  }
  return false;
}

// ---------------------------------------------------------------- block decoding

const SLACK = 1.5, PERP_BASE = 6, PERP_FRAC = 0.25;

// Interval of values that would have picked palette entry `v` (see bc._intervals).
function interval(pal, n, v, out) {
  let below = -Infinity, above = Infinity;
  for (let k = 0; k < n; k++) {
    if (pal[k] < v - 1e-4 && pal[k] > below) below = pal[k];
    if (pal[k] > v + 1e-4 && pal[k] < above) above = pal[k];
  }
  let lo = (below + v) / 2, hi = (above + v) / 2;
  if (below === -Infinity) lo = above === Infinity ? v : v - (hi - v);
  if (above === Infinity) hi = below === -Infinity ? v : v + (v - lo);
  out[0] = lo; out[1] = hi;
}

/**
 * Decode a w*h region that starts on a block boundary.
 * blocks: that region's blocks, row by row. Returns {w, h, rgba: Float32Array, line, scalars}.
 *  line:    9 floats a pixel: origin xyz, axis xyz, tlo, thi, rperp
 *  scalars: [{ch, lo, hi}]
 */
export function decodeBlocks(blocks, w, h, format) {
  const bs = BLOCK[format], bw = (w + 3) >> 2, bh = (h + 3) >> 2, rgba = new Float32Array(w * h * 4);
  const color = format.startsWith('DXT'), line = color ? new Float32Array(w * h * 9) : null, scalars = [];
  const scalar = ch => { const s = { ch, lo: new Float32Array(w * h), hi: new Float32Array(w * h) }; scalars.push(s); return s; };
  const pal = new Float64Array(12), t = new Float64Array(4), lohi = new Float64Array(8), io = [0, 0];

  const each = fn => { for (let by = 0, o = 0; by < bh; by++) for (let bx = 0; bx < bw; bx++, o += bs) fn(o, bx * 4, by * 4); };

  function bc4(byteOff, s) {
    const p = new Float64Array(8), lo = new Float64Array(8), hi = new Float64Array(8);
    each((o, x0, y0) => {
      const b = o + byteOff, a0 = blocks[b], a1 = blocks[b + 1], eight = a0 > a1;
      p[0] = a0; p[1] = a1;
      if (eight) for (let k = 1; k < 7; k++) p[k + 1] = Math.floor(((7 - k) * a0 + k * a1) / 7 + 0.5);
      else { for (let k = 1; k < 5; k++) p[k + 1] = Math.floor(((5 - k) * a0 + k * a1) / 5 + 0.5); p[6] = 0; p[7] = 255; }
      for (let k = 0; k < 8; k++) {
        if (!eight && k >= 6) { lo[k] = hi[k] = p[k]; continue; }      // stored exactly
        if (a0 === a1) { lo[k] = p[k] - 2; hi[k] = p[k] + 2; continue; }
        interval(p, 8, p[k], io); lo[k] = io[0] - 1; hi[k] = io[1] + 1;
      }
      for (let half = 0; half < 2; half++) {
        const q = b + 2 + half * 3, bits = blocks[q] | blocks[q + 1] << 8 | blocks[q + 2] << 16;
        for (let i = 0; i < 8; i++) {
          const x = x0 + (i & 3), y = y0 + half * 2 + (i >> 2);
          if (x >= w || y >= h) continue;
          const k = bits >> 3 * i & 7, j = y * w + x;
          rgba[j * 4 + s.ch] = p[k]; s.lo[j] = lo[k]; s.hi[j] = hi[k];
        }
      }
    });
  }

  if (color) {
    const al = scalar(3);
    each((o, x0, y0) => {
      const b = o + bs - 8, c0 = blocks[b] | blocks[b + 1] << 8, c1 = blocks[b + 2] | blocks[b + 3] << 8, four = bs === 16 || c0 > c1;
      for (let e = 0; e < 2; e++) {
        const c = e ? c1 : c0, r = c >> 11, g = c >> 5 & 63, bl = c & 31;
        pal[e * 3] = r << 3 | r >> 2; pal[e * 3 + 1] = g << 2 | g >> 4; pal[e * 3 + 2] = bl << 3 | bl >> 2;
      }
      let L = 0;
      for (let c = 0; c < 3; c++) {
        const a = pal[c], z = pal[3 + c];
        pal[6 + c] = four ? Math.floor((2 * a + z) / 3 + 0.5) : Math.floor((a + z) / 2);
        pal[9 + c] = four ? Math.floor((a + 2 * z) / 3 + 0.5) : 0;
        L += (z - a) ** 2;
      }
      L = Math.sqrt(L);
      const flat = L < 1e-3, ux = flat ? 0 : (pal[3] - pal[0]) / L, uy = flat ? 0 : (pal[4] - pal[1]) / L, uz = flat ? 0 : (pal[5] - pal[2]) / L;
      for (let k = 0; k < 4; k++) t[k] = (pal[k * 3] - pal[0]) * ux + (pal[k * 3 + 1] - pal[1]) * uy + (pal[k * 3 + 2] - pal[2]) * uz;
      const n = four ? 4 : 3;
      for (let k = 0; k < n; k++) {
        if (flat) { lohi[2 * k] = -1; lohi[2 * k + 1] = 1; continue; }
        interval(t, n, t[k], io); lohi[2 * k] = io[0] - SLACK; lohi[2 * k + 1] = io[1] + SLACK;
      }
      for (let i = 0; i < 16; i++) {
        const x = x0 + (i & 3), y = y0 + (i >> 2);
        if (x >= w || y >= h) continue;
        const k = blocks[b + 4 + (i >> 2)] >> 2 * (i & 3) & 3, j = y * w + x, q = j * 9, clear = !four && k === 3;
        rgba[j * 4] = pal[k * 3]; rgba[j * 4 + 1] = pal[k * 3 + 1]; rgba[j * 4 + 2] = pal[k * 3 + 2];
        if (bs === 8) rgba[j * 4 + 3] = al.lo[j] = al.hi[j] = clear ? 0 : 255;                 // 1-bit alpha stays exact
        else if (format === 'DXT3') {
          const a = (blocks[o + (i >> 1)] >> 4 * (i & 1) & 15) * 17;
          rgba[j * 4 + 3] = a; al.lo[j] = a - 9; al.hi[j] = a + 9;
        }
        line[q] = pal[0]; line[q + 1] = pal[1]; line[q + 2] = pal[2]; line[q + 3] = ux; line[q + 4] = uy; line[q + 5] = uz;
        line[q + 6] = clear ? -1e9 : lohi[2 * k]; line[q + 7] = clear ? 1e9 : lohi[2 * k + 1];
        line[q + 8] = clear ? Infinity : flat ? 4 + SLACK : PERP_BASE + PERP_FRAC * L;
      }
    });
    if (format === 'DXT5') bc4(0, al);
  } else {
    bc4(0, scalar(0));
    if (format === 'ATI2N') bc4(8, scalar(1));
    for (let j = 0; j < rgba.length; j += 4) {
      rgba[j + 3] = 255;
      if (format === 'ATI1N') rgba[j + 1] = rgba[j + 2] = rgba[j]; else deriveZ(rgba, j);
    }
  }
  return { w, h, rgba, line, scalars };
}

function deriveZ(a, j) {
  const x = a[j] / 127.5 - 1, y = a[j + 1] / 127.5 - 1;
  a[j + 2] = (Math.sqrt(Math.min(1, Math.max(0, 1 - x * x - y * y))) + 1) * 127.5;
}

// ---------------------------------------------------------------- projection
// Pull every pixel back to a colour the original encoder would have stored the same way.
export function project(x, dec) {
  const { line, scalars } = dec, n = dec.w * dec.h;
  if (line) for (let j = 0, i = 0, q = 0; j < n; j++, i += 4, q += 9) {
    const ux = line[q + 3], uy = line[q + 4], uz = line[q + 5];
    const dx = x[i] - line[q], dy = x[i + 1] - line[q + 1], dz = x[i + 2] - line[q + 2];
    const t = dx * ux + dy * uy + dz * uz, tc = t < line[q + 6] ? line[q + 6] : t > line[q + 7] ? line[q + 7] : t;
    const px = dx - t * ux, py = dy - t * uy, pz = dz - t * uz, pn = Math.sqrt(px * px + py * py + pz * pz), r = line[q + 8];
    const s = pn > r ? r / Math.max(pn, 1e-6) : 1;
    x[i] = line[q] + tc * ux + px * s; x[i + 1] = line[q + 1] + tc * uy + py * s; x[i + 2] = line[q + 2] + tc * uz + pz * s;
  }
  for (const { ch, lo, hi } of scalars) for (let j = 0, i = ch; j < n; j++, i += 4) x[i] = x[i] < lo[j] ? lo[j] : x[i] > hi[j] ? hi[j] : x[i];
  for (let i = 0; i < x.length; i++) x[i] = x[i] < 0 ? 0 : x[i] > 255 ? 255 : x[i];
}

// ---------------------------------------------------------------- total-variation smoothing
export function classic(dec, chans, iters = 30, step = 0.05, eps = 3) {
  const { w, h } = dec, x = dec.rgba.slice(), C = chans.length, gx = new Float32Array(w * h * C), gy = new Float32Array(w * h * C);
  for (let it = 0; it < iters; it++) {
    const s = step * (1 - 0.7 * it / (iters - 1)) * eps;
    for (let y = 0, j = 0; y < h; y++) for (let X = 0; X < w; X++, j++) {
      let m = eps * eps;
      for (let c = 0; c < C; c++) {
        const i = j * 4 + chans[c], a = X < w - 1 ? x[i + 4] - x[i] : 0, b = y < h - 1 ? x[i + 4 * w] - x[i] : 0;
        gx[j * C + c] = a; gy[j * C + c] = b; m += a * a + b * b;
      }
      m = 1 / Math.sqrt(m);
      for (let c = 0; c < C; c++) { gx[j * C + c] *= m; gy[j * C + c] *= m; }
    }
    for (let y = 0, j = 0; y < h; y++) for (let X = 0; X < w; X++, j++) for (let c = 0; c < C; c++) {
      const g = j * C + c;
      x[j * 4 + chans[c]] += s * (gx[g] - (X ? gx[g - C] : 0) + gy[g] - (y ? gy[g - w * C] : 0));
    }
    project(x, dec);
  }
  return x;
}

// ---------------------------------------------------------------- neural network
export async function loadNet(wasmBytes, weights) {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {}), e = instance.exports;
  // The last layer has 3 outputs; pad it to 4 so that every layer is whole SIMD lanes.
  const W = new Float32Array(e.memory.buffer, e.weights(), 70000);
  let q = 0, o = 0;
  for (let l = 0; l < 8; l++) {
    const ci = l ? 32 : 5, co = l === 7 ? 3 : 32, pad = l === 7 ? 4 : 32;
    for (let k = 0; k < 9 * ci + 1; k++, o += pad) for (let c = 0; c < co; c++) W[o + c] = weights[q++];
  }
  return (dec, x0, y0) => {
    const { w, h, rgba } = dec, inp = new Float32Array(e.memory.buffer, e.input(), w * h * 5), out = rgba.slice();
    for (let y = 0, j = 0; y < h; y++) for (let x = 0; x < w; x++, j++) {
      for (let c = 0; c < 3; c++) inp[j * 5 + c] = rgba[j * 4 + c] / 255 - 0.5;
      inp[j * 5 + 3] = ((y + y0) % 4) / 3 - 0.5; inp[j * 5 + 4] = ((x + x0) % 4) / 3 - 0.5;
    }
    const r = new Float32Array(e.memory.buffer, e.run(h, w), w * h * 4);
    for (let i = 0; i < out.length; i += 4) for (let c = 0; c < 3; c++) out[i + c] += r[i + c] * 255;
    return out;
  };
}

export const TILE = 256;
/** How far a method looks past a tile's edge; a multiple of 4. */
export const margin = (method, alpha) => method === 'none' ? 0 : method === 'classic' || alpha ? 32 : 12;

/**
 * Restore one tile. job: {blocks, w, h, x0, y0, format, method, strength, alpha, renormalize, cut: [x, y, w, h]}
 * Returns the cut-out part as RGBA bytes.
 */
export function restoreTile(job, net) {
  const { format, method, strength, w, h } = job, dec = decodeBlocks(job.blocks, w, h, format);
  let out = dec.rgba;
  if (method !== 'none') {
    const softAlpha = job.alpha && (format === 'DXT3' || format === 'DXT5');
    if (method === 'cnn') {
      out = net(dec, job.x0, job.y0);
      if (softAlpha) { const a = classic(dec, [3]); for (let i = 3; i < a.length; i += 4) out[i] = a[i]; }
    } else out = classic(dec, softAlpha ? [0, 1, 2, 3] : [0, 1, 2]);
    project(out, dec);
    if (strength !== 1) { for (let i = 0; i < out.length; i++) out[i] = dec.rgba[i] + strength * (out[i] - dec.rgba[i]); project(out, dec); }
    for (let i = 0; i < out.length; i += 4) {
      if (format === 'ATI2N') deriveZ(out, i);
      else if (format === 'ATI1N') out[i + 1] = out[i + 2] = out[i];
      else if (job.renormalize) {
        const x = out[i] / 127.5 - 1, y = out[i + 1] / 127.5 - 1, z = out[i + 2] / 127.5 - 1, m = Math.max(Math.sqrt(x * x + y * y + z * z), 1e-6);
        out[i] = (x / m + 1) * 127.5; out[i + 1] = (y / m + 1) * 127.5; out[i + 2] = (z / m + 1) * 127.5;
      }
    }
  }
  const [cx, cy, cw, ch] = job.cut, res = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y++) { const a = ((cy + y) * w + cx) * 4; res.set(out.subarray(a, a + cw * 4), y * cw * 4); }
  return res;
}

// ---------------------------------------------------------------- uncompressed formats: converted only
function half(v) {
  const s = v >> 15 ? -1 : 1, e = v >> 10 & 31, f = v & 1023;
  return e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
}
export function decodePlain(raw, w, h, fmt) {
  const n = w * h, out = new Uint8ClampedArray(n * 4), v = new DataView(raw.buffer, raw.byteOffset, raw.length), bpp = BPP[fmt];
  const order = { RGBA8888:[0,1,2,3], ABGR8888:[3,2,1,0], ARGB8888:[3,0,1,2], BGRA8888:[2,1,0,3], BGRX8888:[2,1,0,-1], UVWQ8888:[0,1,2,3], UVLX8888:[0,1,2,3],
    RGB888:[0,1,2,-1], BGR888:[2,1,0,-1], RGB888_BLUESCREEN:[0,1,2,-1], BGR888_BLUESCREEN:[2,1,0,-1], I8:[0,0,0,-1], A8:[-2,-2,-2,0], IA88:[0,0,0,1], UV88:[0,1,-2,-1] }[fmt];
  for (let j = 0, i = 0, p = 0; j < n; j++, i += 4, p += bpp) {
    if (order) {
      for (let c = 0; c < 4; c++) out[i + c] = order[c] === -1 ? 255 : order[c] === -2 ? 0 : raw[p + order[c]];
      if (fmt.endsWith('BLUESCREEN') && !out[i] && !out[i + 1] && out[i + 2] === 255) out[i + 2] = out[i + 3] = 0;
    } else if (bpp === 8) for (let c = 0; c < 4; c++) {
      const u = v.getUint16(p + 2 * c, true);
      out[i + c] = fmt === 'RGBA16161616' ? u / 257 : 255 * (c < 3 ? Math.max(0, half(u)) ** (1 / 2.2) : half(u));
    } else {
      const u = v.getUint16(p, true);
      if (fmt === 'RGB565' || fmt === 'BGR565') {
        const hi = (u >> 11) * 255 / 31, lo = (u & 31) * 255 / 31;
        out[i] = fmt === 'RGB565' ? lo : hi; out[i + 1] = (u >> 5 & 63) * 255 / 63; out[i + 2] = fmt === 'RGB565' ? hi : lo; out[i + 3] = 255;
      } else if (fmt === 'BGRA4444') { out[i] = (u >> 8 & 15) * 17; out[i + 1] = (u >> 4 & 15) * 17; out[i + 2] = (u & 15) * 17; out[i + 3] = (u >> 12) * 17; }
      else { out[i] = (u >> 10 & 31) * 255 / 31; out[i + 1] = (u >> 5 & 31) * 255 / 31; out[i + 2] = (u & 31) * 255 / 31; out[i + 3] = fmt === 'BGRA5551' ? (u >> 15) * 255 : 255; }
    }
  }
  return out;
}
