#!/usr/bin/env python3
"""
vtf_restore - repair DXT block-compression artifacts in Valve VTF textures
and export them as TGA, WebP or PNG.

  python vtf_restore.py brick01.vtf
  python vtf_restore.py materials/ -o restored/ --format webp
  python vtf_restore.py wall.vtf --method classic --strength 0.7 --compare

Methods
  auto     use the CNN if the weights file is present, else classic (default)
  cnn      small neural network trained on DXT1/DXT5 artifacts
  classic  constraint-aware total-variation smoothing (no model)
  none     plain conversion, no restoration

Either way, every output pixel is kept consistent with the compressed data:
it is a colour that the original DXT encoder would have stored the same way.
"""
import argparse, os, sys, time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vtf as vtflib
import restore as R


def renormalize(rgba):
    n = rgba[..., :3] / 127.5 - 1.0
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    out = rgba.copy()
    out[..., :3] = (n + 1.0) * 127.5
    return out


def save(img, path, fmt, keep_alpha, quality):
    arr = np.clip(np.round(img), 0, 255).astype(np.uint8)
    im = Image.fromarray(arr if keep_alpha else arr[..., :3], 'RGBA' if keep_alpha else 'RGB')
    if fmt == 'tga':
        im.save(path, 'TGA', rle=False)
    elif fmt == 'webp':
        if quality >= 100:
            im.save(path, 'WEBP', lossless=True, quality=100, method=6, exact=True)
        else:
            im.save(path, 'WEBP', quality=quality, method=6)
    else:
        im.save(path, 'PNG', optimize=True)


def process(path, args, layers, out_dir):
    v = vtflib.VTF(path)
    base = os.path.splitext(os.path.basename(path))[0]
    is_normal = v.is_normal_map or base.lower().endswith(('_normal', '_n', '_nrm', '_bump'))
    msgs = []
    for label, fr, fa, sl in v.images():
        if not args.all_frames and (fr or fa or sl):
            continue
        dec = v.decode(fr, fa, sl)
        if dec.get('compressed') and args.method != 'none':
            out = R.restore(dec, args.method, layers=layers, strength=args.strength)
            if dec.get('derive_z'):
                x, y = out[..., 0] / 127.5 - 1, out[..., 1] / 127.5 - 1
                out[..., 2] = (np.sqrt(np.clip(1 - x * x - y * y, 0, 1)) + 1) * 127.5
            elif is_normal and not args.no_renormalize:
                out = renormalize(out)
        else:
            out = dec['rgba']
            if not dec.get('compressed'):
                msgs.append(f'{v.format} is not block-compressed; converted only')
        keep_alpha = dec.get('has_alpha', False) and not args.drop_alpha
        name = base + (('_' + label) if label else '') + args.suffix + '.' + args.format
        dst = os.path.join(out_dir, name)
        save(out, dst, args.format, keep_alpha, args.quality)
        if args.compare:
            a = np.clip(np.round(dec['rgba'][..., :3]), 0, 255).astype(np.uint8)
            b = np.clip(np.round(out[..., :3]), 0, 255).astype(np.uint8)
            sep = np.full((a.shape[0], 4, 3), 255, np.uint8)
            Image.fromarray(np.concatenate([a, sep, b], 1)).save(
                os.path.join(out_dir, base + (('_' + label) if label else '') + '_compare.png'))
    return v, sorted(set(msgs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', nargs='+', help='.vtf files or folders (searched recursively)')
    ap.add_argument('-o', '--output', help='output folder (default: next to each input)')
    ap.add_argument('-f', '--format', choices=['tga', 'webp', 'png'], default='tga')
    ap.add_argument('-m', '--method', choices=['auto', 'cnn', 'classic', 'none'], default='auto')
    ap.add_argument('-s', '--strength', type=float, default=1.0, help='0 = plain decode, 1 = full restoration')
    ap.add_argument('-q', '--quality', type=int, default=100, help='WebP quality; 100 = lossless (default)')
    ap.add_argument('--suffix', default='', help='text appended to output file names')
    ap.add_argument('--first-only', dest='all_frames', action='store_false',
                    help='only export frame 0 / face 0 instead of every frame, cubemap face and slice')
    ap.add_argument('--drop-alpha', action='store_true', help='always write RGB without alpha')
    ap.add_argument('--no-renormalize', action='store_true', help="don't renormalise normal maps after restoring")
    ap.add_argument('--compare', action='store_true', help='also write a before|after PNG')
    ap.add_argument('--weights', help='path to dxt_restore_weights.npz')
    args = ap.parse_args()

    files = []
    for p in args.inputs:
        if os.path.isdir(p):
            for root, _, names in os.walk(p):
                files += [(os.path.join(root, n), os.path.relpath(root, p)) for n in sorted(names) if n.lower().endswith('.vtf')]
        else:
            files.append((p, '.'))
    if not files:
        sys.exit('no .vtf files found')

    layers = None
    if args.method in ('auto', 'cnn'):
        layers = R.load_model(args.weights) if args.weights else R.load_model()
        if layers is None:
            if args.method == 'cnn':
                sys.exit('CNN weights not found (dxt_restore_weights.npz next to this script)')
            args.method = 'classic'
        else:
            args.method = 'cnn'

    ok = 0
    for path, rel in files:
        out_dir = os.path.join(args.output, rel) if args.output else os.path.dirname(os.path.abspath(path))
        os.makedirs(out_dir, exist_ok=True)
        t = time.time()
        try:
            v, msgs = process(path, args, layers, out_dir)
            note = ('  (' + '; '.join(msgs) + ')') if msgs else ''
            print(f'{path}: {v.width}x{v.height} {v.format} -> {args.format} [{args.method}] {time.time() - t:.1f}s{note}')
            ok += 1
        except Exception as e:
            print(f'{path}: FAILED - {e}', file=sys.stderr)
    print(f'{ok}/{len(files)} textures done')


if __name__ == '__main__':
    main()
