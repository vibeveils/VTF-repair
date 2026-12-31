"""PSNR of plain decode vs classic vs CNN on held-out textures."""
import sys, os, glob, random, numpy as np, etcpak
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
import bc, restore
random.seed(1)
fs = sorted(glob.glob(os.path.join(os.environ.get('VTFR_DATA', 'data'), '*/**/*.png'), recursive=True)); random.shuffle(fs)
test = fs[:16]
psnr = lambda a, b: 10*np.log10(255**2/max(((a-b)**2).mean(), 1e-9))
layers = restore.load_model()
rows = []
for f in test:
    im = np.array(Image.open(f).convert('RGB'))
    H, W = im.shape[0]//4*4, im.shape[1]//4*4
    im = np.ascontiguousarray(im[:min(H, 512), :min(W, 512)]); H, W = im.shape[:2]
    rgba = np.dstack([im, np.full((H, W), 255, np.uint8)])
    for enc in ['pca', 'etcpak']:
        data = bc.encode_bc1_color(im).tobytes() if enc == 'pca' else etcpak.compress_bc1(rgba.tobytes(), W, H)
        d = bc.decode(data, W, H, 'DXT1')
        a = psnr(d['rgba'][..., :3], im)
        b = psnr(restore.restore_classic(d)[..., :3], im)
        c = psnr(restore.restore_cnn(d, layers)[..., :3], im)
        rows.append((os.path.basename(f), enc, a, b, c))
for x in rows: print(f'{x[0][:28]:28s} {x[1]:7s} {x[2]:6.2f} {x[3]:6.2f} {x[4]:6.2f}')
for enc in ['pca', 'etcpak']:
    r = np.array([x[2:] for x in rows if x[1] == enc])
    r = r[r[:,0] < 60]  # drop near-lossless flat images
    print(f'{enc:7s} decoded {r[:,0].mean():.2f} dB | classic {r[:,1].mean():.2f} (+{(r[:,1]-r[:,0]).mean():.2f}) '
          f'| cnn {r[:,2].mean():.2f} (+{(r[:,2]-r[:,0]).mean():.2f}) | cnn better on {(r[:,2]>r[:,0]).sum()}/{len(r)}')
