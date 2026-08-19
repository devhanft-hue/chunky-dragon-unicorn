"""
Dependency-free software renderer: z-buffered, Gouraud-shaded turntable sheet.
Writes a PNG using only zlib + struct so the model can be eyeballed without
any 3D viewer installed.
"""

import zlib
import struct
from math import sqrt, sin, cos, radians

from sdfkit import bounds, vertex_normals


def write_png(path, width, height, rgb_rows):
    raw = bytearray()
    for row in rgb_rows:
        raw.append(0)
        raw.extend(row)
    comp = zlib.compress(bytes(raw), 9)

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", comp)
    png += chunk(b"IEND", b"")
    with open(path, "wb") as fh:
        fh.write(png)


def _shade(nx, ny, nz, base, lights, ambient):
    r = base[0] * ambient[0]
    g = base[1] * ambient[1]
    b = base[2] * ambient[2]
    for (lx, ly, lz), (cr, cg, cb) in lights:
        d = nx * lx + ny * ly + nz * lz
        if d <= 0.0:
            continue
        # half-lambert softening keeps the chunky forms readable
        w = d
        r += base[0] * cr * w
        g += base[1] * cg * w
        b += base[2] * cb * w
    # rim light for that vinyl-toy sheen
    return r, g, b


def render_view(verts, faces, face_color, size, azim, elev, bg, zoom=0.92,
                normals=None):
    W = H = size
    ca, sa = cos(radians(azim)), sin(radians(azim))
    ce, se = cos(radians(elev)), sin(radians(elev))

    def view(p):
        x = p[0] * ca + p[2] * sa
        z = -p[0] * sa + p[2] * ca
        y = p[1] * ce - z * se
        zz = p[1] * se + z * ce
        return x, y, zz

    vv = [view(p) for p in verts]
    if normals is None:
        normals = vertex_normals(verts, faces)
    vn = [view(n) for n in normals]

    xs = [p[0] for p in vv]
    ys = [p[1] for p in vv]
    cx = (min(xs) + max(xs)) * 0.5
    cy = (min(ys) + max(ys)) * 0.5
    span = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    scale = size * zoom / span

    def project(p):
        return (W * 0.5 + (p[0] - cx) * scale,
                H * 0.5 - (p[1] - cy) * scale,
                p[2])

    pts = [project(p) for p in vv]

    zbuf = [-1e30] * (W * H)
    fb = bytearray()
    for j in range(H):
        t = j / (H - 1)
        for i in range(W):
            u = i / (W - 1)
            # soft retro radial vignette background
            d = sqrt((u - 0.5) ** 2 + (t - 0.55) ** 2)
            k = 1.0 - 0.55 * d
            fb.append(int(bg[0] * k))
            fb.append(int(bg[1] * k))
            fb.append(int(bg[2] * k))

    lights = (
        ((-0.42, 0.68, 0.60), (0.95, 0.92, 0.84)),   # key
        ((0.70, 0.10, 0.35), (0.26, 0.28, 0.34)),    # fill
        ((0.10, -0.85, 0.20), (0.16, 0.13, 0.09)),   # bounce
    )
    ambient = (0.30, 0.31, 0.34)

    for fi, (ia, ib, ic) in enumerate(faces):
        pa, pb, pc = pts[ia], pts[ib], pts[ic]
        # backface cull (screen space, y is flipped so use negative area)
        area = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pc[0] - pa[0]) * (pb[1] - pa[1])
        if area >= -1e-9:
            continue
        minx = int(max(0, min(pa[0], pb[0], pc[0])))
        maxx = int(min(W - 1, max(pa[0], pb[0], pc[0]) + 1))
        miny = int(max(0, min(pa[1], pb[1], pc[1])))
        maxy = int(min(H - 1, max(pa[1], pb[1], pc[1]) + 1))
        if minx > maxx or miny > maxy:
            continue
        base = face_color[fi]
        na, nb, nc = vn[ia], vn[ib], vn[ic]
        inv = 1.0 / area
        for py in range(miny, maxy + 1):
            yc = py + 0.5
            row = py * W
            for px in range(minx, maxx + 1):
                xc = px + 0.5
                w0 = ((pb[0] - xc) * (pc[1] - yc) - (pc[0] - xc) * (pb[1] - yc)) * inv
                if w0 < 0.0:
                    continue
                w1 = ((pc[0] - xc) * (pa[1] - yc) - (pa[0] - xc) * (pc[1] - yc)) * inv
                if w1 < 0.0:
                    continue
                w2 = 1.0 - w0 - w1
                if w2 < 0.0:
                    continue
                z = pa[2] * w0 + pb[2] * w1 + pc[2] * w2
                o = row + px
                if z <= zbuf[o]:
                    continue
                zbuf[o] = z
                nx_ = na[0] * w0 + nb[0] * w1 + nc[0] * w2
                ny_ = na[1] * w0 + nb[1] * w1 + nc[1] * w2
                nz_ = na[2] * w0 + nb[2] * w1 + nc[2] * w2
                l = sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_) or 1.0
                nx_ /= l; ny_ /= l; nz_ /= l
                r, g, b = _shade(nx_, ny_, nz_, base, lights, ambient)
                # fresnel-ish rim
                rim = (1.0 - abs(nz_)) ** 3 * 0.28
                r += rim; g += rim; b += rim
                p3 = o * 3
                fb[p3] = 255 if r >= 1.0 else int(r * 255)
                fb[p3 + 1] = 255 if g >= 1.0 else int(g * 255)
                fb[p3 + 2] = 255 if b >= 1.0 else int(b * 255)
    return fb


def render_sheet(path, verts, faces, face_color, size=430,
                 views=((25, 12), (-35, 14), (90, 8), (180, 14)),
                 bg=(238, 226, 196), cols=2):
    normals = vertex_normals(verts, faces)
    tiles = [render_view(verts, faces, face_color, size, az, el, bg,
                         normals=normals) for az, el in views]
    rows = (len(tiles) + cols - 1) // cols
    W = size * cols
    H = size * rows
    out_rows = []
    for ry in range(rows):
        for j in range(size):
            row = bytearray()
            for cxi in range(cols):
                t = ry * cols + cxi
                if t < len(tiles):
                    row.extend(tiles[t][j * size * 3:(j + 1) * size * 3])
                else:
                    row.extend(bytes([bg[0], bg[1], bg[2]] * size))
            out_rows.append(row)
    write_png(path, W, H, out_rows)
    return W, H
