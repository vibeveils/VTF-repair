"""
Restoration of block-compressed (DXTn) textures.

Two methods, both finished with a projection onto the "DXT consistency set"
(every restored pixel must still be one the original encoder would have
given the same block index), so detail is never invented that contradicts
the compressed data:

  * 'classic' - edge-preserving smoothing (Huber total variation) by
                projected gradient descent.  No model needed.
  * 'cnn'     - a small residual CNN trained on synthetic DXT1/DXT5 pairs,
                run in pure numpy, followed by the same projection.
"""
import os
import numpy as np

# ---------------------------------------------------------- projection

def project_color(x, cons):
    """x: (H,W,3) float. Projects every pixel into its block's allowed region."""
    o, u = cons['origin'], cons['axis']
    d = x - o
    t = (d * u).sum(-1)
    tc = np.clip(t, cons['tlo'], cons['thi'])
    perp = d - t[..., None] * u
    pn = np.sqrt((perp * perp).sum(-1))
    r = cons['rperp']
    scale = np.where(pn > r, r / np.maximum(pn, 1e-6), 1.0)
    return o + tc[..., None] * u + perp * scale[..., None]


def project(rgba, dec):
    out = rgba.copy()
    if 'color_cons' in dec:
        out[..., :3] = project_color(out[..., :3], dec['color_cons'])
        lo, hi = dec['alpha_cons']
        out[..., 3] = np.clip(out[..., 3], lo, hi)
    for ch, lo, hi in dec.get('scalar_cons', []):
        out[..., ch] = np.clip(out[..., ch], lo, hi)
    return np.clip(out, 0, 255)


def violation_rate(orig_rgba, dec, tol=0.5):
    p = project(orig_rgba.astype(np.float32), dec)
    return float((np.abs(p - orig_rgba).max(-1) > tol).mean())


# ------------------------------------------------------- classic method

def _huber_tv_grad(x, eps):
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    gx[:, :-1] = x[:, 1:] - x[:, :-1]
    gy[:-1] = x[1:] - x[:-1]
    # couple colour channels so edges are shared (vectorial TV)
    mag = np.sqrt((gx * gx + gy * gy).sum(-1, keepdims=True) + eps * eps)
    px, py = gx / mag, gy / mag
    div = np.zeros_like(x)
    div[:, :-1] += px[:, :-1]
    div[:, 1:] -= px[:, :-1]
    div[:-1] += py[:-1]
    div[1:] -= py[:-1]
    return -div


def restore_classic(dec, iters=30, step=0.05, eps=3.0, channels=None):
    x = dec['rgba'].astype(np.float32).copy()
    soft_alpha = dec.get('has_alpha') and not dec.get('exact_alpha')
    chans = channels if channels is not None else ([0, 1, 2, 3] if soft_alpha else [0, 1, 2])
    for i in range(iters):
        s = step * (1 - 0.7 * i / max(1, iters - 1))
        g = _huber_tv_grad(x[..., chans], eps)
        x[..., chans] -= s * g * eps
        x = project(x, dec)
    return x


# ----------------------------------------------------------- CNN method

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dxt_restore_weights.npz')


def load_model(path=_MODEL_PATH):
    if not os.path.exists(path):
        return None
    z = np.load(path)
    n = int(z['n_layers'])
    return [(z[f'w{i}'], z[f'b{i}']) for i in range(n)]


def _conv3x3(x, w, b):
    """x: (H,W,Cin) float32, w: (3,3,Cin,Cout). 'same' padding (edge)."""
    H, W, C = x.shape
    xp = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode='edge')
    out = np.broadcast_to(b, (H, W, w.shape[-1])).astype(np.float32).copy()
    for dy in range(3):
        for dx in range(3):
            out += xp[dy:dy + H, dx:dx + W] @ w[dy, dx]
    return out


def _block_phase(H, W, y0=0, x0=0):
    yy = ((np.arange(H) + y0) % 4)[:, None].repeat(W, 1)
    xx = ((np.arange(W) + x0) % 4)[None].repeat(H, 0)
    return np.stack([yy, xx], -1).astype(np.float32) / 3.0 - 0.5


def cnn_forward(layers, x_rgb01, phase):
    """x_rgb01: (H,W,3) in 0..1.  Returns restored (H,W,3) in 0..1."""
    h = np.concatenate([x_rgb01 - 0.5, phase], -1).astype(np.float32)
    for i, (w, b) in enumerate(layers):
        h = _conv3x3(h, w, b)
        if i < len(layers) - 1:
            h = np.maximum(h, 0.1 * h)    # leaky relu
    return x_rgb01 + h


def restore_cnn(dec, layers, tile=256, also_alpha=True):
    rgba = dec['rgba'].astype(np.float32)
    H, W = rgba.shape[:2]
    rf = len(layers) + 2                  # receptive-field margin
    out = rgba.copy()

    def run(img01):
        res = np.empty_like(img01)
        for y in range(0, H, tile):
            for x in range(0, W, tile):
                y0, x0 = max(0, y - rf), max(0, x - rf)
                y1, x1 = min(H, y + tile + rf), min(W, x + tile + rf)
                patch = img01[y0:y1, x0:x1]
                r = cnn_forward(layers, patch, _block_phase(y1 - y0, x1 - x0, y0, x0))
                res[y:y + tile, x:x + tile] = r[y - y0:y - y0 + min(tile, H - y), x - x0:x - x0 + min(tile, W - x)]
        return res

    out[..., :3] = run(rgba[..., :3] / 255.0) * 255.0
    if also_alpha and dec.get('has_alpha') and not dec.get('exact_alpha') and 'alpha_cons' in dec:
        # DXT3/DXT5 alpha is coded differently from colour; the network was
        # trained on colour blocks, so alpha gets the constrained TV method.
        out[..., 3] = restore_classic(dec, channels=[3])[..., 3]
    return project(out, dec)


def restore(dec, method='auto', layers=None, strength=1.0):
    if method == 'auto':
        layers = layers if layers is not None else load_model()
        method = 'cnn' if layers is not None else 'classic'
    if method == 'cnn':
        layers = layers if layers is not None else load_model()
        if layers is None:
            raise RuntimeError('model weights not found: ' + _MODEL_PATH)
        r = restore_cnn(dec, layers)
    elif method == 'classic':
        r = restore_classic(dec)
    elif method == 'none':
        r = dec['rgba'].astype(np.float32)
    else:
        raise ValueError(method)
    if strength != 1.0:
        r = project(dec['rgba'] + strength * (r - dec['rgba']), dec)
    if dec.get('gray'):                   # ATI1N holds one channel: keep the result neutral
        r[..., 1] = r[..., 2] = r[..., 0]
    return r
