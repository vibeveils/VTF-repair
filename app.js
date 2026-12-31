import { parseVTF, hasAlpha, BLOCK, TILE, margin } from './engine.js';
import { deflate, inflate, zip, unzip } from './encode.js';

const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };

// ------------------------------------------------ settings, remembered in this browser
const S = { type: 'tga', method: 'cnn', strength: 100, quality: 100, every: true, alpha: true, renorm: true };
try { const saved = JSON.parse(localStorage.getItem('vtf-repair') || '{}'); for (const k in S) if (typeof saved[k] === typeof S[k]) S[k] = saved[k]; } catch {}
function showSettings() {
  for (const r of document.getElementsByName('type')) r.checked = r.value === S.type;
  $('method').value = S.method; $('strength').value = S.strength; $('quality').value = S.quality;
  for (const k of ['every', 'alpha', 'renorm']) $(k).checked = S[k];
  $('strengthOut').value = S.strength + '%'; $('qualityOut').value = S.quality >= 100 ? 'Lossless' : S.quality;
  $('qualityRow').hidden = S.type !== 'webp'; $('strengthRow').hidden = S.method === 'none';
}
function set(k, v) { S[k] = v; try { localStorage.setItem('vtf-repair', JSON.stringify(S)); } catch {} showSettings(); }

// ------------------------------------------------ worker pool
const SIZE = Math.min(8, Math.max(1, (navigator.hardwareConcurrency || 4) - 1)), pool = [], queue = [], waiting = new Map();
let nextId = 0;
function spawn() {
  const w = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  const slot = { w, id: 0 };
  const settle = (error, result) => { const t = waiting.get(slot.id); waiting.delete(slot.id); slot.id = 0; if (t) error ? t.no(new Error(error)) : t.yes(result); pump(); };
  w.onmessage = ({ data }) => settle(data.error, data.result);
  w.onerror = e => { e.preventDefault?.(); w.terminate(); pool.splice(pool.indexOf(slot), 1); settle('The repair engine stopped. Reload the page and try again.'); };
  pool.push(slot); return slot;
}
function pump() {
  while (queue.length) {
    if (queue[0].stale?.()) { queue.shift().no(new Stale()); continue; }
    const slot = pool.find(s => !s.id) || (pool.length < SIZE && spawn());
    if (!slot) return;
    const t = queue.shift(); slot.id = ++nextId; waiting.set(slot.id, t); slot.w.postMessage({ id: slot.id, kind: t.kind, job: t.job });
  }
}
class Stale extends Error {}
const run = (kind, job, { stale, first } = {}) => new Promise((yes, no) => { queue[first ? 'unshift' : 'push']({ kind, job, yes, no, stale }); pump(); });

/** Repair one image of a VTF. Returns RGBA bytes. */
async function restore(vtf, bytes, image, opt, how = {}, tick) {
  const { width: w, height: h, format } = vtf, raw = bytes.subarray(image.offset, image.offset + image.size);
  if (!vtf.compressed) return run('plain', { raw: raw.slice(), w, h, format }, how);
  const px = new Uint8Array(w * h * 4), alpha = hasAlpha(vtf, raw), bs = BLOCK[format], bw = (w + 3) >> 2, jobs = [];
  const g = margin(opt.method, alpha && (format === 'DXT3' || format === 'DXT5'));
  for (let y = 0; y < h; y += TILE) for (let x = 0; x < w; x += TILE) {
    const x0 = Math.max(0, x - g), y0 = Math.max(0, y - g), x1 = Math.min(w, x + TILE + g), y1 = Math.min(h, y + TILE + g);
    const cw = Math.min(TILE, w - x), ch = Math.min(TILE, h - y), n = (x1 - x0 + 3) >> 2, m = (y1 - y0 + 3) >> 2, blocks = new Uint8Array(n * m * bs);
    for (let r = 0; r < m; r++) { const a = ((y0 / 4 + r) * bw + x0 / 4) * bs; blocks.set(raw.subarray(a, a + n * bs), r * n * bs); }
    const job = { blocks, w: x1 - x0, h: y1 - y0, x0, y0, format, method: opt.method, strength: opt.strength, alpha, renormalize: opt.renormalize, cut: [x - x0, y - y0, cw, ch] };
    jobs.push(run('tile', job, how).then(t => { for (let r = 0; r < ch; r++) px.set(t.subarray(r * cw * 4, (r + 1) * cw * 4), ((y + r) * w + x) * 4); tick?.(cw * ch); }));
  }
  const all = await Promise.allSettled(jobs), bad = all.find(r => r.status === 'rejected');
  if (bad) throw bad.reason;
  return px;
}

// ------------------------------------------------ textures
// item: {name (path without .vtf), read(), state, vtf, results: [{label, alpha, packed}], run, li...}
const items = [];
let sample, current = null, active = 0;
const isNormal = it => it.vtf.normal || /(_normal|_n|_nrm|_bump)$/i.test(it.name);
const cleanPath = p => p.replaceAll('\\', '/').split('/').map(s => s.replace(/[<>:"|?*\x00-\x1f]/g, '_').trim()).filter(s => s && s !== '.' && s !== '..').join('/') || 'texture';
const taken = new Set();
function unique(path) { let n = path, i = 2; while (taken.has(n.toLowerCase())) n = `${path} (${i++})`; taken.add(n.toLowerCase()); return n; }

function addItem(path, read) {
  const it = { name: unique(cleanPath(path).replace(/\.vtf$/i, '')), read, state: 'wait', run: 0, results: [] };
  const thumb = el('canvas', { width: 44, height: 44 }), sub = el('small', { textContent: 'Waiting' });
  const open = el('button', { className: 'open', title: it.name }, thumb, el('span', {}, el('b', { textContent: it.name.split('/').pop() }), sub));
  const x = el('button', { className: 'x', textContent: '×' }); x.setAttribute('aria-label', 'Remove ' + it.name);
  Object.assign(it, { thumb, sub, li: el('li', {}, open, x) });
  open.onclick = () => show(it, true);
  x.onclick = () => {
    const i = items.indexOf(it); it.run++; it.gone = true; items.splice(i, 1); taken.delete(it.name.toLowerCase()); it.li.remove();
    if (current === it) show(items[i] || items[i - 1] || sample); refresh();
  };
  items.push(it); $('list').append(it.li);
  return it;
}

async function repair(it) {
  const mine = it.run, stale = () => it.run !== mine || it.gone;
  const opt = { method: S.method, strength: S.strength / 100, renormalize: false };
  try {
    const bytes = await it.read();
    if (stale()) return;
    it.vtf = parseVTF(bytes);
    opt.renormalize = S.renorm && isNormal(it);
    const { vtf } = it, images = S.every ? vtf.images : vtf.images.slice(0, 1), results = [], total = vtf.width * vtf.height * images.length;
    let done = 0;
    label(it, 'Repairing');
    for (const image of images) {
      const px = await restore(vtf, bytes, image, opt, { stale, first: it === sample }, n => { done += n; if (!stale()) { it.part = done / total; label(it, `Repairing ${Math.floor(100 * it.part)}%`); progress(); } });
      if (stale()) return;
      if (!results.length) drawThumb(it, px);
      results.push({ label: image.label, alpha: hasAlpha(vtf, bytes.subarray(image.offset, image.offset + image.size)), packed: await deflate(px) });
      if (stale()) return;
    }
    it.results = results; it.state = 'done';
    label(it, `${vtf.width} × ${vtf.height} ${vtf.format}${images.length > 1 ? `, ${images.length} images` : ''}${vtf.compressed ? '' : ', converted only'}`);
  } catch (e) {
    if (stale()) return;
    it.state = 'fail'; it.error = e instanceof RangeError ? 'Not enough memory for this texture.' : e.message; label(it, it.error); it.li?.classList.add('fail');
  }
  if (it === current) show(it);
}
function label(it, text) { if (it.sub) it.sub.textContent = text; if (it === current) heading(); }
function drawThumb(it, px) {
  if (!it.thumb) return;
  const { width: w, height: h } = it.vtf, c = it.thumb.getContext('2d'), d = c.createImageData(44, 44), s = Math.min(w, h) / 44;
  for (let y = 0, o = 0; y < 44; y++) for (let x = 0; x < 44; x++, o += 4) { const i = (Math.floor(y * s) * w + Math.floor(x * s)) * 4; d.data[o] = px[i]; d.data[o + 1] = px[i + 1]; d.data[o + 2] = px[i + 2]; d.data[o + 3] = 255; }
  c.putImageData(d, 0, 0);
}

// A few textures at a time, so that small ones share the workers and big ones do not fill memory.
function work() {
  while (active < 4) {
    const it = items.find(i => i.state === 'wait'); if (!it) break;
    it.state = 'work'; it.part = 0; active++;
    repair(it).finally(() => { active--; refresh(); work(); });
  }
  refresh();
}
function redo() {
  made = null;
  for (const it of [sample, ...items]) { it.run++; it.state = 'wait'; it.part = 0; it.results = []; it.li?.classList.remove('fail'); label(it, 'Waiting'); }
  if (!items.length) { sample.state = 'work'; repair(sample); }
  if (current) show(current); work();
}

// ------------------------------------------------ taking files in
async function take(list) {                               // list: [{path, blob}]
  if (!list.length) return;
  hint('Reading files…');
  const problems = []; let found = 0, other = 0;
  const visit = async (path, blob, deep) => {
    if (/\.vtf$/i.test(path)) { found++; addItem(path, async () => new Uint8Array(await blob.arrayBuffer().catch(() => { throw new Error('This file can no longer be read. Add it again.'); }))); return; }
    if (!/\.zip$/i.test(path)) { other++; return; }
    try {
      const folder = path.includes('/') ? path.slice(0, path.lastIndexOf('/') + 1) : '';
      for (const f of await unzip(blob)) {
        if (/(^|\/)(__MACOSX\/|\._)/.test(f.name)) continue;
        if (/\.vtf$/i.test(f.name)) { found++; addItem(folder + f.name, f.read); }
        else if (/\.zip$/i.test(f.name) && deep < 3) await visit(folder + f.name, new Blob([await f.read()]), deep + 1);
        else other++;
      }
    } catch (e) { problems.push(`${path}: ${e.message}`); }
  };
  for (const { path, blob } of list) await visit(path, blob, 0);
  if (!found && !problems.length) problems.push('No .vtf files in there. Choose VTF textures, or a zip that holds them.');
  hint(problems.join(' ') || (other ? `Skipped ${other} other file${other > 1 ? 's' : ''}; only VTFs are repaired.` : ''), problems.length ? 0 : 6000);
  made = null;
  if ((!current || current === sample) && items.length) show(items[0]);
  work();
}
let hintTimer;
function hint(text, ms) { clearTimeout(hintTimer); $('note').textContent = text; $('note').hidden = !text; if (text && ms) hintTimer = setTimeout(() => hint(''), ms); }

const fromInput = e => { const l = [...e.target.files].map(f => ({ path: f.webkitRelativePath || f.name, blob: f })); e.target.value = ''; take(l); };
$('files').onchange = $('dir').onchange = fromInput;
$('add').onclick = () => $('files').click(); $('addDir').onclick = () => $('dir').click();
if (!('webkitdirectory' in $('dir')) || matchMedia('(pointer:coarse)').matches) $('addDir').hidden = true;

async function walk(entry, out) {
  if (entry.isFile) out.push({ path: entry.fullPath.slice(1), blob: await new Promise((y, n) => entry.file(y, n)) });
  else if (entry.isDirectory) { const r = entry.createReader(); for (;;) { const part = await new Promise((y, n) => r.readEntries(y, n)); if (!part.length) break; for (const e of part) await walk(e, out); } }
}
let dragging = 0;
const hasFiles = e => e.dataTransfer?.types.includes('Files');
addEventListener('dragenter', e => { if (hasFiles(e)) { e.preventDefault(); dragging++; $('drop').hidden = false; } });
addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
addEventListener('dragleave', e => { if (hasFiles(e) && --dragging <= 0) { dragging = 0; $('drop').hidden = true; } });
addEventListener('drop', async e => {
  if (!hasFiles(e)) return; e.preventDefault(); dragging = 0; $('drop').hidden = true;
  const entries = [...e.dataTransfer.items].map(i => i.webkitGetAsEntry?.()).filter(Boolean), plain = [...e.dataTransfer.files].map(f => ({ path: f.name, blob: f }));
  try { const out = []; for (const n of entries) await walk(n, out); take(entries.length ? out : plain); } catch { take(plain); }
});

// ------------------------------------------------ status and saving
let made = null, saving = false;
function progress() {
  const n = items.length, done = items.reduce((s, i) => s + (i.state === 'done' || i.state === 'fail' ? 1 : i.part || 0), 0);
  if (!saving) $('prog').value = n ? done / n : 0;
}
function refresh() {
  const n = items.length, ok = items.filter(i => i.state === 'done').length, bad = items.filter(i => i.state === 'fail').length, busy = ok + bad < n;
  $('empty').hidden = n > 0; $('list').hidden = $('foot').hidden = !n; progress();
  if (!saving) {
    $('prog').hidden = !busy;
    $('status').textContent = busy ? `Repaired ${ok} of ${n}` : `${ok} ${S.method === 'none' ? 'converted' : 'repaired'}${bad ? `, ${bad} could not be read` : ''}`;
    $('save').disabled = busy || !ok; $('save').textContent = ok === 1 ? 'Save' : `Save all ${ok}`;
  }
}
async function build(tick) {
  const jobs = items.filter(i => i.state === 'done').flatMap(it => it.results.map(r => ({ it, r, name: `${it.name}${r.label ? '_' + r.label : ''}.${S.type}` })));
  let done = 0;
  const files = await Promise.all(jobs.map(({ it, r, name }) => run('encode', { packed: r.packed, w: it.vtf.width, h: it.vtf.height, alpha: r.alpha && S.alpha, type: S.type, quality: S.quality })
    .then(f => { tick(++done / jobs.length); return { name, ...f }; })));
  if (files.length === 1 && S.type !== 'tga') return { filename: files[0].name.split('/').pop(), data: new Blob([files[0].data], { type: 'image/' + S.type }) };
  return { filename: files.length === 1 ? files[0].name.split('/').pop().replace(/\.\w+$/, '.zip') : 'repaired_textures.zip', data: zip(files) };
}
$('save').onclick = async () => {
  if (saving) return;
  saving = true; $('save').disabled = true; $('prog').hidden = false; $('prog').value = 0; $('status').textContent = 'Packing files'; hint('');
  const key = JSON.stringify([S.type, S.quality, S.alpha, items.map(i => i.name + i.run + i.state)]);
  try {
    if (made?.key !== key) made = { key, ...await build(v => { $('prog').value = v; }) };
    const { filename, data } = made;
    if (window.claude?.use) {
      const d = await window.claude.use('downloads');
      if (!d) throw new Error('Saving is not available in this view. Open the page in claude.ai to save.');
      await d.save({ filename, data });
    } else { const a = el('a', { href: URL.createObjectURL(data), download: filename }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 60000); }
  } catch (e) {
    const text = { declined: '', rate_limited: 'A save is already open. Finish that one, then try again.', host_unavailable: 'This app cannot save files. Open the page in a browser.', too_large: 'This is too large to save here. Try WebP, or fewer textures.' }[e.code];
    hint(text ?? (e.code ? 'The file could not be saved. Try again.' : e.message));
  }
  saving = false; refresh();
};
$('clear').onclick = () => { for (const it of items) { it.gone = true; it.li.remove(); } items.length = 0; taken.clear(); made = null; hint(''); show(sample); refresh(); };

let redoTimer;
const redoSoon = () => { clearTimeout(redoTimer); redoTimer = setTimeout(redo, 250); };
for (const r of document.getElementsByName('type')) r.onchange = () => set('type', r.value);
$('quality').oninput = e => set('quality', +e.target.value);
$('alpha').onchange = e => set('alpha', e.target.checked);
$('method').onchange = e => { set('method', e.target.value); redoSoon(); };
$('strength').oninput = e => { set('strength', +e.target.value); redoSoon(); };
$('every').onchange = e => { set('every', e.target.checked); redoSoon(); };
$('renorm').onchange = e => { set('renorm', e.target.checked); redoSoon(); };

// ------------------------------------------------ before and after viewer
const cv = $('stage'), ctx = cv.getContext('2d'), V = { split: 0.5, z: 1, x: 0, y: 0, fit: true, w: 0, h: 0, before: null, after: null, turn: 0, alpha: false, diff: false, px: null, delta: null };
function heading() {
  const it = current, v = it.vtf, t = $('title'), info = it.state === 'fail' ? it.error : v ? `${v.width} × ${v.height} ${v.format}, VTF ${v.version}` : 'Waiting';
  t.replaceChildren(it.name.split('/').pop() + '.vtf', el('span', { className: 'dim', textContent: (it === sample ? 'Sample. ' : '') + info + (it.state === 'work' ? '. Repairing…' : '') }));
}
async function show(it, scroll) {
  const fresh = current !== it;
  if (fresh) { current?.li?.classList.remove('on'); it.li?.classList.add('on'); current = it; $('which').value = ''; if (scroll && innerWidth <= 900) $('view').scrollIntoView({ block: 'center' }); }
  const turn = ++V.turn; heading();
  const pick = $('which'), many = it.results.length > 1, old = +pick.value || 0;
  pick.replaceChildren(...it.results.map((r, i) => new Option(r.label.replaceAll('_', ', ').replace(/([a-z])(\d)/g, '$1 $2'), i))); pick.hidden = !many;
  const n = old < it.results.length ? old : 0; if (many) pick.value = n;
  const res = it.results[n];
  $('alphaView').hidden = !res?.alpha; if (!res?.alpha) { V.alpha = false; $('alphaView').setAttribute('aria-pressed', false); }
  if (!res) { if (fresh || it.state === 'fail') { V.before = V.after = V.px = V.delta = null; draw(); } return; }
  try {
    const bytes = await it.read(), [a, b] = await Promise.all([restore(it.vtf, bytes, it.vtf.images[n], { method: 'none', strength: 1 }, { first: true }), inflate(res.packed)]);
    if (turn !== V.turn) return;
    const { width: w, height: h } = it.vtf, face = px => {
      const c = el('canvas', { width: w, height: h }), d = new ImageData(w, h);
      for (let i = 0; i < d.data.length; i += 4) { for (let k = 0; k < 3; k++) d.data[i + k] = px[i + (V.alpha ? 3 : k)]; d.data[i + 3] = 255; }
      c.getContext('2d').putImageData(d, 0, 0); return c;
    };
    V.before = face(a); V.after = face(b); V.px = [a, b]; V.delta = null;
    if (V.w !== w || V.h !== h || V.of !== it) { V.fit = true; V.w = w; V.h = h; V.of = it; }
    draw();
  } catch (e) { if (turn === V.turn) hint(e.message); }
}
$('which').onchange = () => show(current);
$('alphaView').onclick = e => { V.alpha = !V.alpha; e.currentTarget.setAttribute('aria-pressed', V.alpha); show(current); };

$('diffView').onclick = e => { V.diff = !V.diff; e.currentTarget.setAttribute('aria-pressed', V.diff); draw(); };

// How far each channel moved, made brighter so that small repairs can be seen. Black means unchanged.
const GAIN = 24;
function difference() {
  const [a, b] = V.px, c = el('canvas', { width: V.w, height: V.h }), d = new ImageData(V.w, V.h);
  let same = true;
  for (let i = 0; i < d.data.length; i += 4) {
    for (let k = 0; k < 3; k++) { const j = i + (V.alpha ? 3 : k), v = Math.abs(a[j] - b[j]); if (v) same = false; d.data[i + k] = v * GAIN; }
    d.data[i + 3] = 255;
  }
  c.getContext('2d').putImageData(d, 0, 0);
  return { img: c, same };
}

function draw() {
  const W = cv.clientWidth, H = cv.clientHeight, r = devicePixelRatio || 1;
  if (cv.width !== Math.round(W * r) || cv.height !== Math.round(H * r)) { cv.width = Math.round(W * r); cv.height = Math.round(H * r); }
  ctx.setTransform(r, 0, 0, r, 0, 0); ctx.clearRect(0, 0, W, H);
  const cut = Math.round(V.split * W); $('split').style.left = cut + 'px'; $('split').setAttribute('aria-valuenow', Math.round(V.split * 100));
  $('split').hidden = !V.before || V.diff; cv.classList.toggle('zoomed', !V.fit);
  $('tagA').hidden = !V.before; $('tagB').hidden = !V.before || V.diff;
  if (!V.before) return;
  if (V.diff) V.delta ??= difference();
  $('tagA').textContent = !V.diff ? 'Before' : V.delta.same ? 'No difference' : `Difference, ${GAIN}× brighter`;
  if (V.fit) V.z = Math.min(W / V.w, H / V.h, 32);
  const w = V.w * V.z, h = V.h * V.z;
  V.x = w <= W ? (W - w) / 2 : Math.min(0, Math.max(W - w, V.x)); V.y = h <= H ? (H - h) / 2 : Math.min(0, Math.max(H - h, V.y));
  ctx.imageSmoothingEnabled = V.z * r < 1; ctx.imageSmoothingQuality = 'high';
  for (const [img, a, b] of V.diff ? [[V.delta.img, 0, W]] : [[V.before, 0, cut], [V.after, cut, W]]) { ctx.save(); ctx.beginPath(); ctx.rect(a, 0, b - a, H); ctx.clip(); ctx.drawImage(img, V.x, V.y, w, h); ctx.restore(); }
}
function zoom(f, cx = cv.clientWidth / 2, cy = cv.clientHeight / 2) {
  if (!V.before) return;
  const z = Math.min(32, Math.max(Math.min(cv.clientWidth / V.w, cv.clientHeight / V.h, 32), V.z * f));
  V.x = cx - (cx - V.x) * z / V.z; V.y = cy - (cy - V.y) * z / V.z; V.fit = V.z * f < z; V.z = z; draw();
}
$('in').onclick = () => zoom(2); $('out').onclick = () => zoom(0.5); $('fit').onclick = () => { V.fit = true; draw(); };
$('view').addEventListener('wheel', e => {
  if (!V.before || (V.fit && e.deltaY > 0 && !e.ctrlKey)) return;          // already zoomed out: let the page scroll
  e.preventDefault();
  const b = cv.getBoundingClientRect(), d = e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1);
  zoom(Math.exp(-Math.max(-150, Math.min(150, d)) * (e.ctrlKey ? 0.01 : 0.0025)), e.clientX - b.left, e.clientY - b.top);
}, { passive: false });
cv.addEventListener('dblclick', e => { const b = cv.getBoundingClientRect(); zoom(2, e.clientX - b.left, e.clientY - b.top); });
let grab = null;
cv.onpointerdown = e => { if (V.fit || e.button) return; grab = [e.clientX - V.x, e.clientY - V.y]; cv.setPointerCapture(e.pointerId); cv.classList.add('pan'); };
cv.onpointermove = e => { if (!grab) return; V.x = e.clientX - grab[0]; V.y = e.clientY - grab[1]; draw(); };
cv.onpointerup = cv.onpointercancel = () => { grab = null; cv.classList.remove('pan'); };
const split = $('split'), move = v => { V.split = Math.min(1, Math.max(0, v)); draw(); };
split.onpointerdown = e => { split.setPointerCapture(e.pointerId); split.drag = true; };
split.onpointermove = e => { if (split.drag) { const b = cv.getBoundingClientRect(); move((e.clientX - b.left) / b.width); } };
split.onpointerup = split.onpointercancel = () => { split.drag = false; };
split.onkeydown = e => { const d = { ArrowLeft: -.02, ArrowRight: .02, ArrowDown: -.02, ArrowUp: .02, Home: -1, End: 1 }[e.key]; if (d) { e.preventDefault(); move(V.split + d); } };
const sized = new ResizeObserver(draw); sized.observe(cv);

// ------------------------------------------------ first view: a sample texture
showSettings();
sample = { name: 'brick_wall', state: 'work', run: 0, results: [], read: async () => Uint8Array.from(atob((await import('./sample.js')).default), c => c.charCodeAt(0)) };
current = sample; V.fit = true; heading(); refresh(); repair(sample);
