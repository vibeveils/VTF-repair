"""
Block-compression (S3TC / DXTn / BC1-5) decoding that also returns the
"consistency constraints" implied by each compressed block.

A DXT colour block stores two 5:6:5 endpoint colours and a 2-bit index per
pixel.  All palette colours lie on one line segment, so the index tells us
*which slice* of that line the original pixel projected into, but almost
nothing about how far off the line it was.  Restoration may therefore move
pixels freely as long as they would still be given the same index -- the
same idea that QGAC uses with JPEG quantisation tables.

Constraint representation (per pixel, float32):
    origin  (H,W,3)  point on the palette line
    axis    (H,W,3)  unit direction of the line (zeros for flat blocks)
    tlo,thi (H,W)    allowed interval of the projection onto the axis
    rperp   (H,W)    allowed distance from the line (inf = unconstrained)
Scalar channels (alpha, BC4/BC5 channels) get (lo, hi) intervals.
"""
import numpy as np

# ---------------------------------------------------------------- helpers

def _expand565(c):
    r = (c >> 11) & 31
    g = (c >> 5) & 63
    b = c & 31
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1).astype(np.float32)


def _blocks_to_image(vals, bw, bh, w, h):
    """vals: (nblocks, 16, C) in row-major pixel order -> (h, w, C)."""
    C = vals.shape[-1]
    img = vals.reshape(bh, bw, 4, 4, C).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, C)
    return img[:h, :w]


def _intervals(pal_vals, idx, outer):
    """
    pal_vals: (N, K) scalar position of every palette entry along the axis.
    idx:      (N, 16) chosen index per pixel.
    Returns lo, hi (N,16): the Voronoi interval of the chosen entry, extended
    by `outer` (fraction of the neighbouring gap) past the extreme entries.
    """
    N, K = pal_vals.shape
    v = np.take_along_axis(pal_vals, idx, 1)                    # (N,16)
    allv = pal_vals[:, None, :]                                  # (N,1,K)
    vv = v[:, :, None]
    big = np.float32(1e9)
    below = np.where(allv < vv - 1e-4, allv, -big).max(-1)
    above = np.where(allv > vv + 1e-4, allv, big).min(-1)
    lo = np.where(below > -big / 2, (below + v) * 0.5, np.nan)
    hi = np.where(above < big / 2, (above + v) * 0.5, np.nan)
    # extreme entries: mirror the inner half-gap, scaled by `outer`
    gap_lo = hi - v
    gap_hi = v - lo
    lo = np.where(np.isnan(lo), v - np.nan_to_num(gap_lo, nan=0.0) * outer, lo)
    hi = np.where(np.isnan(hi), v + np.nan_to_num(gap_hi, nan=0.0) * outer, hi)
    return lo.astype(np.float32), hi.astype(np.float32)


# ------------------------------------------------------------ colour block

PARAMS = dict(outer=1.0, slack=1.5, perp_base=6.0, perp_frac=0.25)


def decode_color_blocks(blk, four_color_only, outer=None, slack=None, perp_base=None, perp_frac=None):
    """
    blk: (N, 8) uint8 colour blocks.
    Returns rgb (N,16,3), alpha (N,16) [255 or 0 for DXT1 punch-through],
    and constraint arrays per pixel.
    """
    outer = PARAMS['outer'] if outer is None else outer
    slack = PARAMS['slack'] if slack is None else slack
    perp_base = PARAMS['perp_base'] if perp_base is None else perp_base
    perp_frac = PARAMS['perp_frac'] if perp_frac is None else perp_frac
    c0 = blk[:, 0].astype(np.uint32) | (blk[:, 1].astype(np.uint32) << 8)
    c1 = blk[:, 2].astype(np.uint32) | (blk[:, 3].astype(np.uint32) << 8)
    bits = (blk[:, 4].astype(np.uint32) | (blk[:, 5].astype(np.uint32) << 8) |
            (blk[:, 6].astype(np.uint32) << 16) | (blk[:, 7].astype(np.uint32) << 24))
    idx = ((bits[:, None] >> (2 * np.arange(16, dtype=np.uint32))[None]) & 3).astype(np.int64)

    p0 = _expand565(c0)
    p1 = _expand565(c1)
    four = (c0 > c1) | bool(four_color_only)
    four_ = four[:, None]
    p2 = np.where(four_, np.floor((2 * p0 + p1) / 3 + 0.5), np.floor((p0 + p1) / 2))
    p3 = np.where(four_, np.floor((p0 + 2 * p1) / 3 + 0.5), 0.0)
    pal = np.stack([p0, p1, p2, p3], 1)                          # (N,4,3)
    rgb = np.take_along_axis(pal, idx[:, :, None].repeat(3, -1), 1)
    transparent = (~four_) & (idx == 3)
    alpha = np.where(transparent, 0.0, 255.0).astype(np.float32)

    # line constraint
    d = p1 - p0
    L = np.linalg.norm(d, axis=-1)
    flat = L < 1e-3
    u = np.where(flat[:, None], 0.0, d / np.maximum(L, 1e-6)[:, None])
    t = np.einsum('nkc,nc->nk', pal - p0[:, None], u)            # (N,4)
    # in 3-colour mode entry 3 is "transparent", exclude it from the line
    t = np.where((~four_) & (np.arange(4)[None] == 3), 1e9, t)
    lo, hi = _intervals(t.astype(np.float32), idx, outer)
    lo -= slack
    hi += slack
    rperp = (perp_base + perp_frac * L)[:, None].repeat(16, 1)
    # flat block: everything is within a small ball around the colour
    lo = np.where(flat[:, None], -1.0, lo)
    hi = np.where(flat[:, None], 1.0, hi)
    rperp = np.where(flat[:, None], 4.0 + slack, rperp)
    # transparent pixels: colour is meaningless -> unconstrained
    lo = np.where(transparent, -1e9, lo)
    hi = np.where(transparent, 1e9, hi)
    rperp = np.where(transparent, np.inf, rperp).astype(np.float32)

    cons = dict(origin=np.repeat(p0[:, None], 16, 1), axis=np.repeat(u[:, None], 16, 1),
                tlo=lo, thi=hi, rperp=rperp)
    return rgb.astype(np.float32), alpha, cons


# ------------------------------------------------------------- alpha block

def decode_bc4_blocks(blk, outer=1.0, slack=1.0):
    """blk: (N,8) uint8 -> values (N,16), lo, hi."""
    a0 = blk[:, 0].astype(np.float32)
    a1 = blk[:, 1].astype(np.float32)
    bits = np.zeros(len(blk), np.uint64)
    for i in range(6):
        bits |= blk[:, 2 + i].astype(np.uint64) << np.uint64(8 * i)
    idx = ((bits[:, None] >> (3 * np.arange(16, dtype=np.uint64))[None]) & np.uint64(7)).astype(np.int64)
    eight = (a0 > a1)[:, None]
    k = np.arange(1, 7, dtype=np.float32)[None]
    pal8 = np.concatenate([a0[:, None], a1[:, None],
                           np.floor(((7 - k) * a0[:, None] + k * a1[:, None]) / 7 + 0.5)[:, :6]], 1)
    k5 = np.arange(1, 5, dtype=np.float32)[None]
    pal6 = np.concatenate([a0[:, None], a1[:, None],
                           np.floor(((5 - k5) * a0[:, None] + k5 * a1[:, None]) / 5 + 0.5),
                           np.zeros((len(blk), 1), np.float32), np.full((len(blk), 1), 255, np.float32)], 1)
    pal = np.where(eight, pal8, pal6).astype(np.float32)
    vals = np.take_along_axis(pal, idx, 1)
    lo, hi = _intervals(pal, idx, outer)
    lo -= slack
    hi += slack
    flat = (a0 == a1)[:, None]
    lo = np.where(flat, vals - 2.0, lo)
    hi = np.where(flat, vals + 2.0, hi)
    # explicit 0 / 255 entries in 6-value mode are exact
    exact = (~eight) & (idx >= 6)
    lo = np.where(exact, vals, lo)
    hi = np.where(exact, vals, hi)
    return vals, lo, hi


def decode_dxt3_alpha(blk):
    a = np.zeros((len(blk), 16), np.float32)
    for i in range(8):
        b = blk[:, i].astype(np.float32)
        a[:, 2 * i] = (b % 16) * 17
        a[:, 2 * i + 1] = (b // 16) * 17
    return a, a - 9.0, a + 9.0


# ------------------------------------------------------------- top level

def decode(data, w, h, fmt):
    """
    fmt: 'DXT1', 'DXT1A', 'DXT3', 'DXT5', 'ATI1N', 'ATI2N'
    Returns dict: rgba (h,w,4) float32 0..255, and constraint images.
    """
    bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
    bs = 8 if fmt in ('DXT1', 'DXT1A', 'ATI1N') else 16
    n = bw * bh
    raw = np.frombuffer(data, np.uint8, n * bs).reshape(n, bs)
    out = {}
    W4, H4 = bw * 4, bh * 4
    img = lambda v: _blocks_to_image(v, bw, bh, W4, H4)

    if fmt in ('DXT1', 'DXT1A', 'DXT3', 'DXT5'):
        cblk = raw[:, 8:16] if bs == 16 else raw
        rgb, a, cons = decode_color_blocks(cblk, four_color_only=(bs == 16))
        alo, ahi = a, a                      # DXT1's 1-bit alpha is stored exactly
        out['exact_alpha'] = bs == 8
        if fmt == 'DXT3':
            a, alo, ahi = decode_dxt3_alpha(raw[:, :8])
        elif fmt == 'DXT5':
            a, alo, ahi = decode_bc4_blocks(raw[:, :8])
        out['rgba'] = img(np.concatenate([rgb, a[..., None]], -1))
        out['color_cons'] = {k: img(v if v.ndim == 3 else v[..., None]) for k, v in cons.items()}
        for k in ('tlo', 'thi', 'rperp'):
            out['color_cons'][k] = out['color_cons'][k][..., 0]
        out['alpha_cons'] = (img(alo[..., None])[..., 0], img(ahi[..., None])[..., 0])
        out['has_alpha'] = fmt != 'DXT1' or bool((a < 128).any())
    elif fmt == 'ATI1N':
        v, lo, hi = decode_bc4_blocks(raw)
        V = img(v[..., None])[..., 0]
        out['rgba'] = np.stack([V, V, V, np.full_like(V, 255)], -1)
        out['gray'] = True
        out['scalar_cons'] = [(0, img(lo[..., None])[..., 0], img(hi[..., None])[..., 0])]
        out['has_alpha'] = False
    elif fmt == 'ATI2N':
        x, xlo, xhi = decode_bc4_blocks(raw[:, :8])
        y, ylo, yhi = decode_bc4_blocks(raw[:, 8:])
        X, Y = img(x[..., None])[..., 0], img(y[..., None])[..., 0]
        nx, ny = X / 127.5 - 1, Y / 127.5 - 1
        Z = (np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1)) + 1) * 127.5
        out['rgba'] = np.stack([X, Y, Z, np.full_like(X, 255)], -1)
        out['scalar_cons'] = [(0, img(xlo[..., None])[..., 0], img(xhi[..., None])[..., 0]),
                              (1, img(ylo[..., None])[..., 0], img(yhi[..., None])[..., 0])]
        out['has_alpha'] = False
        out['derive_z'] = True
    else:
        raise ValueError(fmt)

    # crop everything to the real image size
    def crop(o):
        if isinstance(o, np.ndarray):
            return o[:h, :w]
        if isinstance(o, dict):
            return {k: crop(v) for k, v in o.items()}
        if isinstance(o, tuple):
            return tuple(crop(v) for v in o)
        if isinstance(o, list):
            return [(c, crop(a), crop(b)) for c, a, b in o]
        return o
    return {k: crop(v) for k, v in out.items()}


# ------------------------------------------------- encoder (training only)

def _q565(c):
    c = np.clip(np.round(c), 0, 255)
    r = np.clip(np.round(c[..., 0] * 31 / 255), 0, 31).astype(np.uint32)
    g = np.clip(np.round(c[..., 1] * 63 / 255), 0, 63).astype(np.uint32)
    b = np.clip(np.round(c[..., 2] * 31 / 255), 0, 31).astype(np.uint32)
    return (r << 11) | (g << 5) | b


def encode_bc1_color(rgb, rng=None, inset=True, refine=True):
    """
    Simple PCA-range-fit BC1 encoder (numpy, vectorised).
    rgb: (H,W,3) uint8/float with H,W multiples of 4.  Returns (N,8) uint8.
    """
    H, W, _ = rgb.shape
    x = rgb.astype(np.float32).reshape(H // 4, 4, W // 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3)
    mean = x.mean(1, keepdims=True)
    d = x - mean
    cov = np.einsum('npi,npj->nij', d, d)
    v = np.ones((len(x), 3), np.float32)
    for _ in range(8):
        v = np.einsum('nij,nj->ni', cov, v)
        v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
    proj = np.einsum('npc,nc->np', d, v)
    tmin, tmax = proj.min(1), proj.max(1)
    if inset:
        ins = (tmax - tmin) / 16
        tmin, tmax = tmin + ins, tmax - ins
    e0 = mean[:, 0] + tmax[:, None] * v
    e1 = mean[:, 0] + tmin[:, None] * v

    def pick(e0, e1):
        c0, c1 = _q565(e0), _q565(e1)
        swap = c0 < c1
        c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)
        eq = c0 == c1
        # force 4-colour mode by nudging when equal
        c1 = np.where(eq & (c1 > 0), c1 - 1, c1)
        c0 = np.where(eq & (c1 == 0) & (c0 == 0), 1, c0)
        p0, p1 = _expand565(c0), _expand565(c1)
        pal = np.stack([p0, p1, np.floor((2 * p0 + p1) / 3 + 0.5), np.floor((p0 + 2 * p1) / 3 + 0.5)], 1)
        dist = ((x[:, :, None, :] - pal[:, None]) ** 2).sum(-1)
        idx = dist.argmin(-1)
        return c0, c1, idx, pal

    c0, c1, idx, pal = pick(e0, e1)
    if refine:
        # one least-squares endpoint refit given the indices
        wts = np.array([1.0, 0.0, 2 / 3, 1 / 3], np.float32)[idx]      # weight of p0
        a, b = wts, 1 - wts
        A = np.stack([np.stack([(a * a).sum(1), (a * b).sum(1)], -1),
                      np.stack([(a * b).sum(1), (b * b).sum(1)], -1)], -2)
        rhs = np.stack([(a[..., None] * x).sum(1), (b[..., None] * x).sum(1)], 1)
        det = np.linalg.det(A)
        ok = np.abs(det) > 1e-3
        A_ = np.where(ok[:, None, None], A, np.eye(2)[None])
        sol = np.linalg.solve(A_, rhs)
        n0, n1 = sol[:, 0], sol[:, 1]
        c0b, c1b, idxb, palb = pick(np.clip(n0, 0, 255), np.clip(n1, 0, 255))
        err_a = ((np.take_along_axis(pal, idx[..., None].repeat(3, -1), 1) - x) ** 2).sum((1, 2))
        err_b = ((np.take_along_axis(palb, idxb[..., None].repeat(3, -1), 1) - x) ** 2).sum((1, 2))
        better = ok & (err_b < err_a)
        c0, c1 = np.where(better, c0b, c0), np.where(better, c1b, c1)
        idx = np.where(better[:, None], idxb, idx)
    bits = np.zeros(len(x), np.uint32)
    for p in range(16):
        bits |= idx[:, p].astype(np.uint32) << np.uint32(2 * p)
    out = np.zeros((len(x), 8), np.uint8)
    out[:, 0], out[:, 1] = c0 & 255, c0 >> 8
    out[:, 2], out[:, 3] = c1 & 255, c1 >> 8
    for i in range(4):
        out[:, 4 + i] = (bits >> np.uint32(8 * i)) & 255
    return out


def blocks_to_bytes_rowmajor(blocks):
    return np.ascontiguousarray(blocks).tobytes()
