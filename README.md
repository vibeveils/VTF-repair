# VTF repair

A web app that cleans up DXT compression damage (blocking, colour banding, hue shifts) in Valve `.vtf` textures and exports them as TGA, PNG or WebP.

Everything runs in the browser. Textures are never uploaded; the only outside request is for a Google font.

![Before and after view of a sample brick texture](docs/screenshot.png)

## Features

- Drop in one VTF, several, a folder, or a zip (zips inside zips work too)
- Compare before and after with a draggable divider and an alpha view
- Scroll over the image to zoom in on the pointer, and drag to pan
- Show the difference between before and after, amplified 24×
- Save a whole batch as one zip, with the folder structure kept
- Handles animated textures, cubemaps and volume textures
- Detects normal maps and renormalises them after repair
- Marks damaged files with the reason and carries on with the rest

## Run it

There is no build step and nothing to install. The app only needs to be served over HTTP, because browsers block module workers on `file://` pages:

```
python -m http.server 8000
```

Then open <http://localhost:8000>. Any static host works, including GitHub Pages.

You need a recent browser with WebAssembly SIMD, module workers and `CompressionStream`. It has been tested in Chromium only.

## Command line

The original Python tool that this app is ported from is in [`python/`](python/). Use it for scripting or for retraining the network. It needs Python 3.9+:

```
pip install numpy pillow
python python/vtf_restore.py materials/ -o restored/ -f webp
```

See [`python/README.md`](python/README.md) for all options.

## Settings

| Setting | What it does |
|---|---|
| Save as | TGA, PNG or WebP. TGA always downloads inside a zip |
| Method | **Neural network** (default), **Smoothing only** (total variation, no network) or **Convert only** |
| Strength | Blends between the plain decode (0%) and the full repair (100%) |
| WebP quality | Lossless at 100, lossy below |
| Every frame, cubemap face and slice | Turn off to export only the first image |
| Keep the alpha channel | Turn off to export RGB |
| Renormalise normal maps | Applies to files with the VTF normal flag, or names ending in `_normal`, `_n`, `_nrm` or `_bump` |

## Supported formats

VTF 7.0 to 7.5.

- **Repaired:** DXT1, DXT1 with 1-bit alpha, DXT3, DXT5, ATI1N, ATI2N
- **Converted only:** the common uncompressed 8-bit and 16-bit formats, and RGBA16161616(F). Half-float images get a simple tone map
- **Not supported:** P8, R32F, RGB323232F, RGBA32323232F and the depth formats

## How it works

DXT stores each 4×4 block as two endpoint colours and a 2-bit index per pixel, so every colour in a block sits on one line in RGB space. That causes the blocking and banding.

The compressed data also limits what the original pixel could have been: it must have been closer to its chosen palette entry than to any other. The decoder records those limits. After the network or the smoothing has changed the image, each pixel is projected back inside them, which keeps the result consistent with the compressed file.

The network is an 8-layer residual CNN with about 58,000 parameters. It was trained on about 13,000 texture patches from the CC-licensed Red Eclipse texture packs (torley, philipk, dziq, nieb, nobiax). It runs in WebAssembly SIMD, with 256×256 tiles spread across up to 8 workers.

## Limits

- DXT discards information for good. The repair removes artifacts and recovers some lost colour, but it can't restore detail that was never stored.
- Output is an image, not a new `.vtf` file.
- A single download zip can't exceed 4 GB.

## Matching the Python tool

This is a port of the `vtf_restore` command-line tool in `python/`. In 86 comparisons across formats and methods, results matched to within one brightness level out of 255.

## Files

| File | Purpose |
|---|---|
| `index.html`, `app.js` | Page, file handling, worker pool and viewer |
| `engine.js` | VTF parsing, block decoding, projection and smoothing |
| `encode.js` | TGA, PNG and zip reading and writing |
| `worker.js` | Runs repairs and encoding off the main thread |
| `model.js` | Generated: compiled kernel and network weights |
| `sample.js` | The sample texture shown on first load |
| `webp_enc.js`, `webp_wasm.js` | WebP encoder |
| `python/` | The original command-line tool, network weights, training and test scripts |
| `tools/` | Kernel source and the script that generates `model.js` |

## Rebuild the model file

Only needed if you change the kernel or retrain the network. Retraining is done with `python/train.py`.

```
pip install numpy ziglang
python tools/build_model.py python/dxt_restore_weights.npz
```

## Credits

- VTF layout follows [VTFLib](https://github.com/NeilJed/VTFLib) and [VTFEdit Reloaded](https://developer.valvesoftware.com/wiki/VTFEdit_Reloaded)
- WebP encoding by libwebp, through [@jsquash/webp](https://www.npmjs.com/package/@jsquash/webp) 1.5.0 (Apache-2.0)

Not affiliated with Valve.
