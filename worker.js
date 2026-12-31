import { loadNet, restoreTile, decodePlain } from './engine.js';
import { inflate, deflate, crc32, tga, png } from './encode.js';
import { WASM, WEIGHTS } from './model.js';

const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0));
let net, webp;
const getNet = () => net ??= loadNet(bytes(WASM), new Float32Array(bytes(WEIGHTS).buffer));

async function encodeWebp(px, w, h, alpha, quality) {
  webp ??= Promise.all([import('./webp_enc.js'), import('./webp_wasm.js')]).then(([m, b]) => m.default({ wasmBinary: bytes(b.default) }));
  const mod = await webp, lossless = quality >= 100;
  if (!alpha) for (let i = 3; i < px.length; i += 4) px[i] = 255;
  const r = mod.encode(px, w, h, { quality, target_size: 0, target_PSNR: 0, method: 4, sns_strength: 50, filter_strength: 60, filter_sharpness: 0, filter_type: 1, partitions: 0, segments: 4, pass: 1, show_compressed: 0, preprocessing: 0, autofilter: 0, partition_limit: 0, alpha_compression: 1, alpha_filtering: 1, alpha_quality: 100, lossless: +lossless, exact: 1, image_hint: 0, emulate_jpeg_size: 0, thread_level: 0, low_memory: 0, near_lossless: 100, use_delta_palette: 0, use_sharp_yuv: 0 });
  if (!r) throw new Error('This texture is too large for WebP.');
  return new Uint8Array(r);
}

const jobs = {
  tile: async j => restoreTile(j, j.method === 'cnn' ? await getNet() : null),
  plain: j => decodePlain(j.raw, j.w, j.h, j.format),
  // px arrives as deflated RGBA; the answer is ready to go into a zip.
  async encode({ packed, w, h, alpha, type, quality }) {
    const px = await inflate(packed), data = type === 'tga' ? tga(px, w, h, alpha) : type === 'png' ? await png(px, w, h, alpha) : await encodeWebp(px, w, h, alpha, quality);
    const crc = crc32(data), size = data.length;
    return type === 'tga' ? { data: await deflate(data), crc, size, method: 8 } : { data, crc, size, method: 0 };
  }
};
onmessage = async ({ data: { id, kind, job } }) => {
  try {
    const result = await jobs[kind](job), buf = result.data ?? result;
    postMessage({ id, result }, buf.byteLength === buf.buffer.byteLength ? [buf.buffer] : []);
  } catch (e) { postMessage({ id, error: e?.message || String(e) }); }
};
