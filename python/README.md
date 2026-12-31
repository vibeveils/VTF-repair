# vtf_restore

Repairs DXT (S3TC / BC1–BC5) compression artifacts in Valve `.vtf` textures and
exports them as **TGA**, **WebP** (lossless by default) or **PNG**.

## Install

Python 3.9+ with NumPy and Pillow:

```
pip install numpy pillow
```

No GPU and no deep-learning framework are needed. The network runs in plain NumPy.

## Use

```
python vtf_restore.py brick01.vtf                      # writes brick01.tga next to it
python vtf_restore.py materials/ -o restored/ -f webp  # whole folder tree, keeps sub-folders
python vtf_restore.py wall.vtf --compare               # also writes wall_compare.png (before | after)
python vtf_restore.py wall.vtf -m classic -s 0.7       # no network, 70 % strength
```

| option | meaning |
|---|---|
| `-f tga\|webp\|png` | output format (default `tga`) |
| `-m auto\|cnn\|classic\|none` | restoration method (default `auto` = CNN if weights present) |
| `-s 0..1` | strength; blends between the plain decode (0) and the full restoration (1) |
| `-q N` | WebP quality, 100 = lossless (default) |
| `--first-only` | export only frame 0 / face 0 (default exports every frame, cubemap face and volume slice) |
| `--drop-alpha` | always write RGB |
| `--no-renormalize` | don't renormalise normal maps (detected by the VTF normal flag or a `_normal`/`_n` name) |

## How it works

DXT stores each 4×4 block as two 5:6:5 endpoint colours and a 2-bit index per
pixel. All four palette colours lie on a single line in RGB space. That gives
the typical artifacts: blockiness, colour banding, and hue shifts in blocks
that hold more than two colours.

The decoder (`bc.py`) also records **what the compressed data proves about the
original** (the same idea as QGAC, which reads JPEG quantisation tables):

* along the palette line, the original pixel must have been closer to its
  chosen palette entry than to any other, so it sits in a known interval;
* across the line, where DXT throws most information away, it is only loosely
  bounded.

Both methods change the image freely and then **project it back** into that
allowed region. The result never contradicts the compressed file:

* **cnn**: a small 8-layer residual CNN (~58k parameters) trained on
  about 13,000 texture patches. Each patch was compressed with two different
  DXT1 encoders, one of them in a dithered variant. The 4×4 block phase is fed
  in as an extra input so the network knows where block edges are.
* **classic**: vector total-variation smoothing by projected gradient descent.
  Gains are smaller, and it needs no weights.

Alpha in DXT3/DXT5 is restored with the constrained TV method, and the
ATI2N Z channel is rebuilt after restoration.

## Limits

DXT throws information away for good. The restoration removes blocking and
banding and recovers some lost colour, but it can't bring back detail that
was never stored. Uncompressed VTF formats are just converted.

## Files

* `vtf_restore.py`: command-line tool
* `vtf.py`: VTF 7.0–7.5 reader (layout from VTFLib / VTFEdit Reloaded)
* `bc.py`: DXT1/1A/3/5, ATI1N/ATI2N decoder and constraint extraction (plus a training encoder)
* `restore.py`: projection, classic and CNN restoration
* `dxt_restore_weights.npz`: trained network
* `train.py`, `make_data.py`, `tests/`: training and evaluation scripts

## Retraining

`make_data.py` and `train.py` need `jax`, `optax` and `etcpak`. Put clean
textures (PNG) in sub-folders of `./data` or set `VTFR_DATA`, then run
`python make_data.py && python train.py 32 7000`. The bundled weights were
trained on the CC-licensed Red Eclipse texture packs (torley, philipk, dziq,
nieb, nobiax). Training took about 40 minutes on 2 CPU cores.
