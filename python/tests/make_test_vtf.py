"""Writes a VTF 7.5 DXT1/DXT5 file with mipmaps (for testing the reader)."""
import struct, sys, numpy as np, etcpak
from PIL import Image

def write_vtf(path, rgba, fmt='DXT1', frames=1):
    h, w = rgba.shape[:2]
    mips = []
    im = Image.fromarray(rgba)
    lw, lh = w, h
    while True:
        a = np.ascontiguousarray(np.array(im.resize((lw, lh), Image.BOX)))
        pw, ph = max(4, lw), max(4, lh)
        if (pw, ph) != (lw, lh):
            a = np.pad(a, ((0, ph - lh), (0, pw - lw), (0, 0)), mode='edge')
        enc = (etcpak.compress_bc1 if fmt == 'DXT1' else etcpak.compress_bc3)(np.ascontiguousarray(a).tobytes(), pw, ph)
        mips.append(enc)
        if lw == 1 and lh == 1: break
        lw, lh = max(1, lw // 2), max(1, lh // 2)
    fmt_id = {'DXT1': 13, 'DXT5': 15}[fmt]
    hdr_size = 80 + 8 * 1
    data = b''.join(m * frames for m in reversed(mips))
    hdr = struct.pack('<4sIII', b'VTF\0', 7, 5, hdr_size)
    hdr += struct.pack('<HHIHH4x3f4xfiBiBBH', w, h, 0x2000 if fmt == 'DXT5' else 0, frames, 0,
                       0.5, 0.5, 0.5, 1.0, fmt_id, len(mips), -1, 0, 0, 1)
    hdr += b'\0' * 3 + struct.pack('<I', 1) + b'\0' * 8
    assert len(hdr) == 80, len(hdr)
    hdr += struct.pack('<II', 0x30, hdr_size)
    open(path, 'wb').write(hdr + data)
    return mips[0]

if __name__ == '__main__':
    src, dst, fmt = sys.argv[1], sys.argv[2], sys.argv[3]
    im = np.array(Image.open(src).convert('RGBA'))
    write_vtf(dst, im, fmt)
