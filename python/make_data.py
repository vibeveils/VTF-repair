"""Builds synthetic (DXT-decoded, clean) patch pairs for training."""
import os, glob, random, sys, numpy as np, etcpak
from PIL import Image
import bc

P = 64
random.seed(1)
fs = sorted(glob.glob(os.path.join(os.environ.get('VTFR_DATA', 'data'), '*/**/*.png'), recursive=True))
random.shuffle(fs)
test, val, train = fs[:16], fs[16:40], fs[40:]


def degrade(im, rng):
    H, W = im.shape[:2]
    r = rng.random()
    if r < 0.45:
        enc = bc.encode_bc1_color(im, inset=rng.random() < 0.5, refine=rng.random() < 0.7).tobytes()
    elif r < 0.8:
        enc = etcpak.compress_bc1(np.dstack([im, np.full((H, W), 255, np.uint8)]).tobytes(), W, H)
    else:
        enc = etcpak.compress_bc1_dither(np.dstack([im, np.full((H, W), 255, np.uint8)]).tobytes(), W, H)
    return bc.decode(enc, W, H, 'DXT1')['rgba'][..., :3]


def build(files, per_img, seed):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for i, f in enumerate(files):
        try:
            im = np.array(Image.open(f).convert('RGB'))
        except Exception:
            continue
        H, W = im.shape[:2]
        if H < P or W < P or im.std() < 2:
            continue
        for _ in range(per_img):
            y = rng.integers(0, (H - P) // 4 + 1) * 4
            x = rng.integers(0, (W - P) // 4 + 1) * 4
            p = im[y:y + P, x:x + P]
            p = np.rot90(p, rng.integers(4))
            if rng.random() < 0.5:
                p = p[:, ::-1]
            p = np.ascontiguousarray(p[..., rng.permutation(3)])
            if p.std() < 3:
                continue
            X.append(degrade(p, rng).astype(np.uint8))
            Y.append(p)
        if i % 100 == 0:
            print(i, len(X), flush=True)
    return np.array(X), np.array(Y)


if __name__ == '__main__':
    Xt, Yt = build(train, 12, 0)
    Xv, Yv = build(val, 8, 1)
    np.savez(os.path.join(os.environ.get('VTFR_DATA', 'data'), 'pairs.npz'), Xt=Xt, Yt=Yt, Xv=Xv, Yv=Yv)
    print('train', Xt.shape, 'val', Xv.shape)
