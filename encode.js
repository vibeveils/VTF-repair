// Image and zip encoding.
const table = new Uint32Array(256).map((_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ n >>> 1 : n >>> 1; return n; });
export function crc32(...parts) {
  let c = ~0;
  for (const b of parts) for (let i = 0; i < b.length; i++) c = table[(c ^ b[i]) & 255] ^ c >>> 8;
  return ~c >>> 0;
}
const pipe = (data, stream) => new Response(new Blob([data]).stream().pipeThrough(stream));
export const deflate = async (data, kind = 'deflate-raw') => new Uint8Array(await pipe(data, new CompressionStream(kind)).arrayBuffer());
export const inflate = async data => new Uint8Array(await pipe(data, new DecompressionStream('deflate-raw')).arrayBuffer());

/** Uncompressed TGA, bottom row first, the same bytes that Pillow writes. */
export function tga(px, w, h, alpha) {
  const n = alpha ? 4 : 3, out = new Uint8Array(18 + w * h * n + 26);
  out[2] = 2; out[12] = w & 255; out[13] = w >> 8; out[14] = h & 255; out[15] = h >> 8; out[16] = n * 8; out[17] = alpha ? 8 : 0;
  for (let y = h - 1, o = 18; y >= 0; y--) for (let x = 0, i = y * w * 4; x < w; x++, i += 4, o += n) {
    out[o] = px[i + 2]; out[o + 1] = px[i + 1]; out[o + 2] = px[i];
    if (alpha) out[o + 3] = px[i + 3];
  }
  out.set(new TextEncoder().encode('TRUEVISION-XFILE.\0'), out.length - 18);
  return out;
}

/** PNG written by hand: a canvas would lose the colour under transparent pixels. */
export async function png(px, w, h, alpha) {
  const n = alpha ? 4 : 3, row = w * n, raw = new Uint8Array((row + 1) * h);
  let prev = new Uint8Array(row), cur = new Uint8Array(row);
  const cand = [0, 1, 2, 3, 4].map(() => new Uint8Array(row));
  for (let y = 0; y < h; y++) {
    for (let x = 0, i = y * w * 4, o = 0; x < w; x++, i += 4) for (let c = 0; c < n; c++) cur[o++] = px[i + c];
    let best = 0, score = Infinity;
    for (let f = 0; f < 5; f++) {
      const d = cand[f]; let s = 0;
      for (let i = 0; i < row; i++) {
        const a = i < n ? 0 : cur[i - n], b = prev[i], c = i < n ? 0 : prev[i - n];
        let p = 0;
        if (f === 1) p = a; else if (f === 2) p = b; else if (f === 3) p = a + b >> 1;
        else if (f === 4) { const pa = Math.abs(b - c), pb = Math.abs(a - c), pc = Math.abs(a + b - 2 * c); p = pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
        const v = d[i] = cur[i] - p; s += v < 128 ? v : 256 - v;
      }
      if (s < score) { score = s; best = f; }
    }
    raw[y * (row + 1)] = best; raw.set(cand[best], y * (row + 1) + 1);
    [prev, cur] = [cur, prev];
  }
  const chunk = (type, data) => {
    const t = new TextEncoder().encode(type), o = new Uint8Array(data.length + 12), v = new DataView(o.buffer);
    v.setUint32(0, data.length); o.set(t, 4); o.set(data, 8); v.setUint32(data.length + 8, crc32(t, data)); return o;
  };
  const head = new Uint8Array(13), hv = new DataView(head.buffer);
  hv.setUint32(0, w); hv.setUint32(4, h); head[8] = 8; head[9] = alpha ? 6 : 2;
  const parts = [new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', head), chunk('IDAT', await deflate(raw, 'deflate')), chunk('IEND', new Uint8Array(0))];
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

/** Build a zip from [{name, data, crc, size, method}], data already packed. */
export function zip(files) {
  const parts = [], dir = [], enc = new TextEncoder(), now = new Date();
  const time = now.getHours() << 11 | now.getMinutes() << 5 | now.getSeconds() >> 1, date = now.getFullYear() - 1980 << 9 | now.getMonth() + 1 << 5 | now.getDate();
  let at = 0;
  for (const f of files) {
    const name = enc.encode(f.name), h = new Uint8Array(46 + name.length), v = new DataView(h.buffer);
    v.setUint32(0, 0x02014b50, true); v.setUint16(4, 20, true);
    v.setUint16(6, 20, true); v.setUint16(8, 0x800, true); v.setUint16(10, f.method, true); v.setUint16(12, time, true); v.setUint16(14, date, true);
    v.setUint32(16, f.crc, true); v.setUint32(20, f.data.length, true); v.setUint32(24, f.size, true); v.setUint16(28, name.length, true);
    v.setUint32(42, at, true); h.set(name, 46); dir.push(h);
    const l = new Uint8Array(30 + name.length);
    new DataView(l.buffer).setUint32(0, 0x04034b50, true); l.set(h.subarray(6, 32), 4); l.set(name, 30);
    parts.push(l, f.data); at += l.length + f.data.length;
  }
  const size = dir.reduce((s, d) => s + d.length, 0), end = new Uint8Array(22), v = new DataView(end.buffer);
  if (at + size > 0xffffffff || files.length > 65535) throw new Error('That is too much for one zip file (4 GB). Save as WebP or PNG, or repair fewer textures at a time.');
  v.setUint32(0, 0x06054b50, true); v.setUint16(8, files.length, true); v.setUint16(10, files.length, true); v.setUint32(12, size, true); v.setUint32(16, at, true);
  return new Blob([...parts, ...dir, end], { type: 'application/zip' });
}

/** List a zip without loading it whole. Returns [{name, size, read(): Promise<Uint8Array>}]. */
export async function unzip(blob) {
  const bytes = async (a, b) => new Uint8Array(await blob.slice(a, b).arrayBuffer()), start = Math.max(0, blob.size - 65557), tail = await bytes(start, blob.size), tv = new DataView(tail.buffer);
  let e = tail.length - 22;
  while (e >= 0 && tv.getUint32(e, true) !== 0x06054b50) e--;
  if (e < 0) throw new Error('This zip file is damaged or is not a zip.');
  let count = tv.getUint16(e + 10, true), size = tv.getUint32(e + 12, true), at = tv.getUint32(e + 16, true);
  if (at === 0xffffffff || count === 65535 || size === 0xffffffff) {                      // zip64
    const l = e - 20;
    if (l < 0 || tv.getUint32(l, true) !== 0x07064b50) throw new Error('This zip file is damaged.');
    const p = Number(tv.getBigUint64(l + 8, true)), z = new DataView((await bytes(p, p + 56)).buffer);
    count = Number(z.getBigUint64(32, true)); size = Number(z.getBigUint64(40, true)); at = Number(z.getBigUint64(48, true));
  }
  const d = await bytes(at, at + size), v = new DataView(d.buffer), out = [];
  for (let p = 0, i = 0; i < count && p + 46 <= d.length && v.getUint32(p, true) === 0x02014b50; i++) {
    const flags = v.getUint16(p + 8, true), method = v.getUint16(p + 10, true), nl = v.getUint16(p + 28, true), xl = v.getUint16(p + 30, true);
    let packed = v.getUint32(p + 20, true), full = v.getUint32(p + 24, true), off = v.getUint32(p + 42, true);
    const name = new TextDecoder().decode(d.subarray(p + 46, p + 46 + nl)).replaceAll('\\', '/');
    for (let x = p + 46 + nl, xe = x + xl; x + 4 <= xe; x += 4 + v.getUint16(x + 2, true)) if (v.getUint16(x, true) === 1) {
      let q = x + 4; const next = () => { const n = Number(v.getBigUint64(q, true)); q += 8; return n; };
      if (full === 0xffffffff) full = next(); if (packed === 0xffffffff) packed = next(); if (off === 0xffffffff) off = next();
    }
    if (!name.endsWith('/')) out.push({ name, size: full, async read() {
      if (flags & 1) throw new Error('This file is password-protected inside the zip.');
      if (method && method !== 8) throw new Error('This zip uses a compression type that browsers cannot open. Re-zip it the normal way.');
      const lh = new DataView((await bytes(off, off + 30)).buffer), a = off + 30 + lh.getUint16(26, true) + lh.getUint16(28, true), raw = await bytes(a, a + packed);
      return method ? inflate(raw).catch(() => { throw new Error('This file is damaged inside the zip.'); }) : raw;
    } });
    p += 46 + nl + xl + v.getUint16(p + 32, true);
  }
  return out;
}
