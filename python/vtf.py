"""
Minimal VTF (Valve Texture Format) reader, versions 7.0 - 7.5.
Layout follows VTFLib (VTFFormat.h / VTFFile.cpp in VTFEdit Reloaded).
"""
import struct
import numpy as np
import bc

_names = ['RGBA8888', 'ABGR8888', 'RGB888', 'BGR888', 'RGB565', 'I8', 'IA88', 'P8', 'A8',
          'RGB888_BLUESCREEN', 'BGR888_BLUESCREEN', 'ARGB8888', 'BGRA8888', 'DXT1', 'DXT3', 'DXT5',
          'BGRX8888', 'BGR565', 'BGRX5551', 'BGRA4444', 'DXT1_ONEBITALPHA', 'BGRA5551', 'UV88',
          'UVWQ8888', 'RGBA16161616F', 'RGBA16161616', 'UVLX8888', 'R32F', 'RGB323232F',
          'RGBA32323232F', 'NV_DST16', 'NV_DST24', 'NV_INTZ', 'NV_RAWZ', 'ATI_DST16', 'ATI_DST24',
          'NV_NULL', 'ATI1N', 'ATI2N']
FMT = dict(enumerate(_names))

BPP = {'RGBA8888': 4, 'ABGR8888': 4, 'RGB888': 3, 'BGR888': 3, 'RGB565': 2, 'I8': 1, 'IA88': 2,
       'P8': 1, 'A8': 1, 'RGB888_BLUESCREEN': 3, 'BGR888_BLUESCREEN': 3, 'ARGB8888': 4,
       'BGRA8888': 4, 'BGRX8888': 4, 'BGR565': 2, 'BGRX5551': 2, 'BGRA4444': 2, 'BGRA5551': 2,
       'UV88': 2, 'UVWQ8888': 4, 'RGBA16161616F': 8, 'RGBA16161616': 8, 'UVLX8888': 4,
       'R32F': 4, 'RGB323232F': 12, 'RGBA32323232F': 16}
BLOCK = {'DXT1': 8, 'DXT1_ONEBITALPHA': 8, 'DXT3': 16, 'DXT5': 16, 'ATI1N': 8, 'ATI2N': 16}
COMPRESSED = set(BLOCK)

FLAG_NORMAL = 0x80
FLAG_ENVMAP = 0x4000


def image_size(w, h, d, fmt):
    if fmt in BLOCK:
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * BLOCK[fmt] * d
    return w * h * d * BPP[fmt]


class VTF:
    def __init__(self, path):
        with open(path, 'rb') as f:
            self.data = f.read()
        b = self.data
        if b[:4] != b'VTF\0':
            raise ValueError('not a VTF file')
        self.version = struct.unpack_from('<II', b, 4)
        self.header_size, = struct.unpack_from('<I', b, 12)
        (self.width, self.height, self.flags, self.frames, self.start_frame) = struct.unpack_from('<HHIHH', b, 16)
        self.bumpscale, fmt, self.mipcount, lfmt, self.lw, self.lh = struct.unpack_from('<fiBiBB', b, 48)
        minor = self.version[1]
        self.depth = struct.unpack_from('<H', b, 63)[0] if minor >= 2 else 1
        self.depth = max(1, self.depth)
        self.format = FMT.get(fmt, f'UNKNOWN({fmt})')
        self.lowres_format = FMT.get(lfmt, None) if lfmt >= 0 else None
        self.frames = max(1, self.frames)
        if self.flags & FLAG_ENVMAP:
            self.faces = 7 if (self.start_frame != 0xFFFF and minor < 5) else 6
        else:
            self.faces = 1
        # where does the high-res image data start?
        if minor >= 3:
            count, = struct.unpack_from('<I', b, 68)
            self.image_offset = None
            for i in range(count):
                tid, off = struct.unpack_from('<II', b, 80 + 8 * i)
                if (tid & 0xFFFFFF) == 0x30:
                    self.image_offset = off
            if self.image_offset is None:
                raise ValueError('VTF has no image resource')
        else:
            thumb = image_size(self.lw, self.lh, 1, self.lowres_format) if (self.lowres_format and self.lw and self.lh) else 0
            self.image_offset = self.header_size + thumb

    @property
    def is_normal_map(self):
        return bool(self.flags & FLAG_NORMAL)

    def _mip_dims(self, level):
        return (max(1, self.width >> level), max(1, self.height >> level), max(1, self.depth >> level))

    def raw(self, frame=0, face=0, slice_=0, mip=0):
        """Raw bytes of one 2-D image. Data is stored smallest mip first."""
        fmt = self.format
        if fmt not in BLOCK and fmt not in BPP:
            raise ValueError(f'unsupported VTF format {fmt}')
        off = self.image_offset
        for lvl in range(self.mipcount - 1, mip, -1):
            w, h, d = self._mip_dims(lvl)
            off += image_size(w, h, d, fmt) * self.frames * self.faces
        w, h, d = self._mip_dims(mip)
        slice_sz = image_size(w, h, 1, fmt)
        off += slice_sz * d * (frame * self.faces + face) + slice_sz * slice_
        return self.data[off:off + slice_sz], w, h

    def images(self):
        """Yields (label, frame, face, slice) for every top-level image."""
        for fr in range(self.frames):
            for fa in range(self.faces):
                for sl in range(self.depth):
                    parts = []
                    if self.frames > 1: parts.append(f'frame{fr}')
                    if self.faces > 1: parts.append(f'face{fa}')
                    if self.depth > 1: parts.append(f'slice{sl}')
                    yield '_'.join(parts), fr, fa, sl

    def decode(self, frame=0, face=0, slice_=0):
        """
        Returns the bc.decode-style dict: rgba float32 (h,w,4) 0..255,
        plus constraints for block-compressed formats.
        """
        data, w, h = self.raw(frame, face, slice_)
        fmt = self.format
        if fmt in COMPRESSED:
            name = {'DXT1_ONEBITALPHA': 'DXT1A'}.get(fmt, fmt)
            d = bc.decode(data, w, h, name)
            if fmt == 'DXT1' and not (self.flags & 0x3000):
                d['has_alpha'] = bool((d['rgba'][..., 3] < 128).any())
            d['compressed'] = True
            return d
        return {'rgba': decode_uncompressed(data, w, h, fmt), 'compressed': False,
                'has_alpha': fmt in ('RGBA8888', 'ABGR8888', 'ARGB8888', 'BGRA8888', 'IA88', 'A8',
                                     'BGRA4444', 'BGRA5551', 'RGBA16161616F', 'RGBA16161616',
                                     'UVWQ8888', 'RGBA32323232F')}

    def __repr__(self):
        return (f'VTF {self.version[0]}.{self.version[1]} {self.width}x{self.height} {self.format} '
                f'mips={self.mipcount} frames={self.frames} faces={self.faces} depth={self.depth} '
                f'flags=0x{self.flags:08x}')


def decode_uncompressed(data, w, h, fmt):
    n = w * h
    a = np.frombuffer(data, np.uint8)
    full = lambda v: np.full(n, v, np.float32)
    if BPP.get(fmt) == 4 and fmt not in ('R32F',):
        p = a[:n * 4].reshape(n, 4).astype(np.float32)
        order = {'RGBA8888': (0, 1, 2, 3), 'ABGR8888': (3, 2, 1, 0), 'ARGB8888': (3, 0, 1, 2),
                 'BGRA8888': (2, 1, 0, 3), 'BGRX8888': (2, 1, 0, None), 'UVWQ8888': (0, 1, 2, 3),
                 'UVLX8888': (0, 1, 2, 3)}[fmt]
        ch = [p[:, i] if i is not None else full(255) for i in order]
    elif fmt in ('RGB888', 'BGR888', 'RGB888_BLUESCREEN', 'BGR888_BLUESCREEN'):
        p = a[:n * 3].reshape(n, 3).astype(np.float32)
        if fmt.startswith('BGR'):
            p = p[:, ::-1]
        alpha = full(255)
        if 'BLUESCREEN' in fmt:
            key = (p[:, 0] == 0) & (p[:, 1] == 0) & (p[:, 2] == 255)
            alpha = np.where(key, 0, 255).astype(np.float32)
            p = np.where(key[:, None], 0, p)
        ch = [p[:, 0], p[:, 1], p[:, 2], alpha]
    elif fmt in ('RGB565', 'BGR565', 'BGRX5551', 'BGRA5551', 'BGRA4444'):
        v = np.frombuffer(data, '<u2', n).astype(np.uint32)
        if fmt in ('RGB565', 'BGR565'):
            hi5, g6, lo5 = (v >> 11) & 31, (v >> 5) & 63, v & 31
            x = lambda c, bits: (c * 255 / ((1 << bits) - 1)).astype(np.float32)
            r, b = (x(lo5, 5), x(hi5, 5)) if fmt == 'RGB565' else (x(hi5, 5), x(lo5, 5))
            # VTFLib: RGB565 stores R in the low bits, BGR565 stores B in the low bits
            ch = [r, x(g6, 6), b, full(255)]
        elif fmt in ('BGRX5551', 'BGRA5551'):
            x = lambda c: (c * 255 / 31).astype(np.float32)
            ch = [x((v >> 10) & 31), x((v >> 5) & 31), x(v & 31),
                  ((v >> 15) & 1).astype(np.float32) * 255 if fmt == 'BGRA5551' else full(255)]
        else:
            x = lambda c: (c * 17).astype(np.float32)
            ch = [x((v >> 8) & 15), x((v >> 4) & 15), x(v & 15), x((v >> 12) & 15)]
    elif fmt in ('I8', 'A8'):
        p = a[:n].astype(np.float32)
        ch = [p, p, p, full(255)] if fmt == 'I8' else [full(0)] * 3 + [p]
    elif fmt in ('IA88', 'UV88'):
        p = a[:n * 2].reshape(n, 2).astype(np.float32)
        ch = [p[:, 0], p[:, 0], p[:, 0], p[:, 1]] if fmt == 'IA88' else [p[:, 0], p[:, 1], full(0), full(255)]
    elif fmt == 'RGBA16161616F':
        p = np.frombuffer(data, '<f2', n * 4).reshape(n, 4).astype(np.float32)
        p[:, :3] = (np.clip(p[:, :3], 0, None) ** (1 / 2.2))   # crude tonemap for preview
        p = np.clip(p, 0, 1) * 255
        ch = [p[:, i] for i in range(4)]
    elif fmt == 'RGBA16161616':
        p = np.frombuffer(data, '<u2', n * 4).reshape(n, 4).astype(np.float32) / 257
        ch = [p[:, i] for i in range(4)]
    else:
        raise ValueError(f'unsupported VTF format {fmt}')
    return np.stack(ch, -1).reshape(h, w, 4)
