"""
sdfkit -- a tiny, dependency-free signed-distance-field modeller + polygonizer.

Pure standard library (no numpy). Provides:
  * primitives (sphere, ellipsoid, tapered capsule, rounded box) as SDFs
  * affine transform wrapper (translate / rotate / non-uniform scale)
  * smooth-blend union / subtraction ("chunky toy" look)
  * a sparse scatter-based field builder (only evaluates near primitives)
  * marching tetrahedra polygonizer -> shared-vertex, watertight mesh
  * Taubin smoothing (volume preserving)
  * per-face material labelling via a nearest-primitive label grid
  * OBJ + MTL and binary STL exporters
"""

from array import array
from math import sqrt, sin, cos, radians, inf
import struct

BIG = 1.0e5


# ----------------------------------------------------------------------------
# small vector / matrix helpers
# ----------------------------------------------------------------------------
def vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vmul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vlen(a):
    return sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def vnorm(a):
    l = vlen(a)
    if l < 1e-12:
        return (0.0, 0.0, 0.0)
    return (a[0] / l, a[1] / l, a[2] / l)


def vcross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def lerp(a, b, t):
    return a + (b - a) * t


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def mat_mul(a, b):
    """3x3 row-major matrix product."""
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def mat_rot(rx, ry, rz):
    """Euler rotation in degrees, applied X then Y then Z."""
    ax, ay, az = radians(rx), radians(ry), radians(rz)
    cx, sx = cos(ax), sin(ax)
    cy, sy = cos(ay), sin(ay)
    cz, sz = cos(az), sin(az)
    mx = ((1, 0, 0), (0, cx, -sx), (0, sx, cx))
    my = ((cy, 0, sy), (0, 1, 0), (-sy, 0, cy))
    mz = ((cz, -sz, 0), (sz, cz, 0), (0, 0, 1))
    return mat_mul(mz, mat_mul(my, mx))


def mat_apply(m, v):
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def mat_t(m):
    return ((m[0][0], m[1][0], m[2][0]),
            (m[0][1], m[1][1], m[2][1]),
            (m[0][2], m[1][2], m[2][2]))


# ----------------------------------------------------------------------------
# smooth min / max (polynomial, C1 continuous)
# ----------------------------------------------------------------------------
def smin(a, b, k):
    if k <= 1e-6:
        return a if a < b else b
    h = 0.5 + 0.5 * (b - a) / k
    h = 0.0 if h < 0.0 else (1.0 if h > 1.0 else h)
    return b + (a - b) * h - k * h * (1.0 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


# ----------------------------------------------------------------------------
# primitives
# ----------------------------------------------------------------------------
class Prim:
    """A signed distance primitive plus how it participates in the model.

    op:  'add'   smooth-union into the surface
         'sub'   smooth-subtract from the surface
         'paint' does not affect geometry, only material labelling
    """

    __slots__ = ("sdf", "bmin", "bmax", "k", "label", "op", "bias", "no_label")

    def __init__(self, sdf, bmin, bmax, k=0.0, label=None, op="add",
                 bias=0.0, no_label=False):
        self.sdf = sdf
        self.bmin = bmin
        self.bmax = bmax
        self.k = k
        self.label = label
        self.op = op
        self.bias = bias          # labelling bias: bigger => wins more area
        self.no_label = no_label  # skip in the label pass


def sphere(c, r, **kw):
    cx, cy, cz = c

    def f(x, y, z):
        dx, dy, dz = x - cx, y - cy, z - cz
        return sqrt(dx * dx + dy * dy + dz * dz) - r

    return Prim(f, (cx - r, cy - r, cz - r), (cx + r, cy + r, cz + r), **kw)


def ellipsoid(c, rad, **kw):
    cx, cy, cz = c
    rx, ry, rz = rad
    rmin = min(rad)

    def f(x, y, z):
        dx, dy, dz = (x - cx) / rx, (y - cy) / ry, (z - cz) / rz
        return (sqrt(dx * dx + dy * dy + dz * dz) - 1.0) * rmin

    return Prim(f, (cx - rx, cy - ry, cz - rz), (cx + rx, cy + ry, cz + rz), **kw)


def capsule(a, b, r1, r2=None, **kw):
    """Tapered capsule (round cone): sphere of r1 at a, r2 at b, hull between."""
    if r2 is None:
        r2 = r1
    ax, ay, az = a
    bx, by, bz = b
    ex, ey, ez = bx - ax, by - ay, bz - az
    ll = ex * ex + ey * ey + ez * ez
    if ll < 1e-12:
        return sphere(a, max(r1, r2), **kw)
    dr = r2 - r1

    def f(x, y, z):
        px, py, pz = x - ax, y - ay, z - az
        t = (px * ex + py * ey + pz * ez) / ll
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        qx, qy, qz = px - ex * t, py - ey * t, pz - ez * t
        return sqrt(qx * qx + qy * qy + qz * qz) - (r1 + dr * t)

    rmax = max(r1, r2)
    bmin = (min(ax, bx) - rmax, min(ay, by) - rmax, min(az, bz) - rmax)
    bmax = (max(ax, bx) + rmax, max(ay, by) + rmax, max(az, bz) + rmax)
    return Prim(f, bmin, bmax, **kw)


def rbox(c, half, r, **kw):
    """Rounded box."""
    cx, cy, cz = c
    hx, hy, hz = half[0] - r, half[1] - r, half[2] - r

    def f(x, y, z):
        dx = abs(x - cx) - hx
        dy = abs(y - cy) - hy
        dz = abs(z - cz) - hz
        ox, oy, oz = max(dx, 0.0), max(dy, 0.0), max(dz, 0.0)
        outside = sqrt(ox * ox + oy * oy + oz * oz)
        inside = min(max(dx, max(dy, dz)), 0.0)
        return outside + inside - r

    bmin = (cx - half[0], cy - half[1], cz - half[2])
    bmax = (cx + half[0], cy + half[1], cz + half[2])
    return Prim(f, bmin, bmax, **kw)


def plane_above(y0, **kw):
    """Half space y >= y0 (used with op='sub' to slice flat bases)."""

    def f(x, y, z):
        return y0 - y

    return Prim(f, (-BIG, -BIG, -BIG), (BIG, BIG, BIG), **kw)


def transform(prim, translate=(0, 0, 0), rotate=(0, 0, 0), scale=(1, 1, 1),
              label=None, k=None, op=None, bias=None):
    """Place a primitive: local -> scale -> rotate -> translate -> world."""
    R = mat_rot(*rotate)
    Rt = mat_t(R)
    tx, ty, tz = translate
    sx, sy, sz = scale
    smin_ = min(abs(sx), abs(sy), abs(sz))
    inner = prim.sdf

    def f(x, y, z):
        lx, ly, lz = mat_apply(Rt, (x - tx, y - ty, z - tz))
        return inner(lx / sx, ly / sy, lz / sz) * smin_

    # world AABB from the 8 transformed corners of the local AABB
    xs, ys, zs = [], [], []
    for cx in (prim.bmin[0], prim.bmax[0]):
        for cy in (prim.bmin[1], prim.bmax[1]):
            for cz in (prim.bmin[2], prim.bmax[2]):
                w = mat_apply(R, (cx * sx, cy * sy, cz * sz))
                xs.append(w[0] + tx)
                ys.append(w[1] + ty)
                zs.append(w[2] + tz)
    return Prim(
        f,
        (min(xs), min(ys), min(zs)),
        (max(xs), max(ys), max(zs)),
        k=prim.k if k is None else k,
        label=prim.label if label is None else label,
        op=prim.op if op is None else op,
        bias=prim.bias if bias is None else bias,
        no_label=prim.no_label,
    )


# ----------------------------------------------------------------------------
# field builder
# ----------------------------------------------------------------------------
class Field:
    def __init__(self, prims, cell=1.0, pad=3.0):
        add = [p for p in prims if p.op == "add"]
        if not add:
            raise ValueError("model needs at least one additive primitive")
        x0 = min(p.bmin[0] for p in add) - pad
        y0 = min(p.bmin[1] for p in add) - pad
        z0 = min(p.bmin[2] for p in add) - pad
        x1 = max(p.bmax[0] for p in add) + pad
        y1 = max(p.bmax[1] for p in add) + pad
        z1 = max(p.bmax[2] for p in add) + pad

        self.cell = cell
        self.org = (x0, y0, z0)
        self.nx = int((x1 - x0) / cell) + 2
        self.ny = int((y1 - y0) / cell) + 2
        self.nz = int((z1 - z0) / cell) + 2
        n = self.nx * self.ny * self.nz
        self.f = array("f", bytes(4 * n))
        for i in range(n):
            self.f[i] = BIG
        self.label = bytearray(n)
        self.ldist = array("f", bytes(4 * n))
        for i in range(n):
            self.ldist[i] = BIG
        self.label_names = []
        self.prims = prims

    # -- index helpers -------------------------------------------------------
    def idx(self, ix, iy, iz):
        return (iz * self.ny + iy) * self.nx + ix

    def pos(self, ix, iy, iz):
        c = self.cell
        return (self.org[0] + ix * c, self.org[1] + iy * c, self.org[2] + iz * c)

    def _cell_range(self, p, margin):
        c = self.cell
        ox, oy, oz = self.org
        ix0 = max(0, int((p.bmin[0] - margin - ox) / c))
        iy0 = max(0, int((p.bmin[1] - margin - oy) / c))
        iz0 = max(0, int((p.bmin[2] - margin - oz) / c))
        ix1 = min(self.nx - 1, int((p.bmax[0] + margin - ox) / c) + 1)
        iy1 = min(self.ny - 1, int((p.bmax[1] + margin - oy) / c) + 1)
        iz1 = min(self.nz - 1, int((p.bmax[2] + margin - oz) / c) + 1)
        return ix0, iy0, iz0, ix1, iy1, iz1

    # -- build ---------------------------------------------------------------
    def build(self, verbose=True, do_labels=False):
        # additive pass, then subtractive pass (order matters)
        for op in ("add", "sub"):
            for p in self.prims:
                if p.op != op:
                    continue
                self._apply(p, verbose)
        # optional coarse labelling grid (LabelIndex is crisper; see below)
        if do_labels:
            for p in self.prims:
                if p.no_label or p.label is None or p.op == "sub":
                    continue
                self._apply_label(p)
        return self

    def _apply(self, p, verbose):
        margin = p.k + 4.0 * self.cell
        ix0, iy0, iz0, ix1, iy1, iz1 = self._cell_range(p, margin)
        if ix1 < ix0 or iy1 < iy0 or iz1 < iz0:
            return
        c = self.cell
        ox, oy, oz = self.org
        nx, ny = self.nx, self.ny
        f = self.f
        sdf = p.sdf
        k = p.k
        sub = p.op == "sub"
        for iz in range(iz0, iz1 + 1):
            z = oz + iz * c
            for iy in range(iy0, iy1 + 1):
                y = oy + iy * c
                base = (iz * ny + iy) * nx
                x = ox + ix0 * c
                for ix in range(ix0, ix1 + 1):
                    d = sdf(x, y, z)
                    i = base + ix
                    cur = f[i]
                    if sub:
                        f[i] = smax(cur, -d, k)
                    else:
                        if d - k < cur:
                            f[i] = smin(cur, d, k)
                    x += c

    def _apply_label(self, p):
        if p.label not in self.label_names:
            self.label_names.append(p.label)
        lid = self.label_names.index(p.label) + 1
        margin = 2.0 * self.cell
        ix0, iy0, iz0, ix1, iy1, iz1 = self._cell_range(p, margin + p.bias + 6.0)
        c = self.cell
        ox, oy, oz = self.org
        nx, ny = self.nx, self.ny
        ld = self.ldist
        lab = self.label
        sdf = p.sdf
        bias = p.bias
        for iz in range(iz0, iz1 + 1):
            z = oz + iz * c
            for iy in range(iy0, iy1 + 1):
                y = oy + iy * c
                base = (iz * ny + iy) * nx
                x = ox + ix0 * c
                for ix in range(ix0, ix1 + 1):
                    d = sdf(x, y, z) - bias
                    i = base + ix
                    if d < ld[i]:
                        ld[i] = d
                        lab[i] = lid
                    x += c

    def label_at(self, x, y, z):
        c = self.cell
        ix = int(round((x - self.org[0]) / c))
        iy = int(round((y - self.org[1]) / c))
        iz = int(round((z - self.org[2]) / c))
        ix = clamp(ix, 0, self.nx - 1)
        iy = clamp(iy, 0, self.ny - 1)
        iz = clamp(iz, 0, self.nz - 1)
        return self.label[self.idx(ix, iy, iz)]


# ----------------------------------------------------------------------------
# marching tetrahedra
# ----------------------------------------------------------------------------
# cube corner offsets
_C = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
      (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
# 6 tets all sharing the 0-6 body diagonal: consistent between adjacent cubes
_TETS = ((0, 6, 1, 2), (0, 6, 2, 3), (0, 6, 3, 7),
         (0, 6, 7, 4), (0, 6, 4, 5), (0, 6, 5, 1))
_TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def polygonize(field, verbose=True):
    nx, ny, nz = field.nx, field.ny, field.nz
    f = field.f
    cell = field.cell
    ox, oy, oz = field.org

    sign = bytearray(nx * ny * nz)
    for i, v in enumerate(f):
        if v < 0.0:
            sign[i] = 1

    verts = []
    faces = []
    vcache = {}
    plane = nx * ny

    for iz in range(nz - 1):
        for iy in range(ny - 1):
            b0 = (iz * ny + iy) * nx
            b1 = b0 + nx
            b2 = b0 + plane
            b3 = b1 + plane
            # cheap row rejection: if all 4 relevant rows are uniformly
            # inside or uniformly outside, no surface crosses this row
            s0 = sign[b0:b0 + nx]
            s1 = sign[b1:b1 + nx]
            s2 = sign[b2:b2 + nx]
            s3 = sign[b3:b3 + nx]
            if (max(s0) == min(s0) == max(s1) == min(s1)
                    == max(s2) == min(s2) == max(s3) == min(s3)):
                continue
            for ix in range(nx - 1):
                ci = (
                    b0 + ix, b0 + ix + 1, b1 + ix + 1, b1 + ix,
                    b2 + ix, b2 + ix + 1, b3 + ix + 1, b3 + ix,
                )
                m = (sign[ci[0]] + sign[ci[1]] + sign[ci[2]] + sign[ci[3]]
                     + sign[ci[4]] + sign[ci[5]] + sign[ci[6]] + sign[ci[7]])
                if m == 0 or m == 8:
                    continue
                px = ox + ix * cell
                py = oy + iy * cell
                pz = oz + iz * cell
                for tet in _TETS:
                    gi = (ci[tet[0]], ci[tet[1]], ci[tet[2]], ci[tet[3]])
                    fv = (f[gi[0]], f[gi[1]], f[gi[2]], f[gi[3]])
                    nin = (fv[0] < 0) + (fv[1] < 0) + (fv[2] < 0) + (fv[3] < 0)
                    if nin == 0 or nin == 4:
                        continue
                    pv = []
                    for ti in tet:
                        cc = _C[ti]
                        pv.append((px + cc[0] * cell,
                                   py + cc[1] * cell,
                                   pz + cc[2] * cell))
                    cross = []
                    for (ea, eb) in _TET_EDGES:
                        fa, fb = fv[ea], fv[eb]
                        if (fa < 0.0) == (fb < 0.0):
                            continue
                        ga, gb = gi[ea], gi[eb]
                        key = (ga * 2654435761 + gb) if ga < gb else (gb * 2654435761 + ga)
                        vi = vcache.get(key)
                        if vi is None:
                            t = fa / (fa - fb)
                            t = 0.001 if t < 0.001 else (0.999 if t > 0.999 else t)
                            a, b = pv[ea], pv[eb]
                            verts.append([a[0] + (b[0] - a[0]) * t,
                                          a[1] + (b[1] - a[1]) * t,
                                          a[2] + (b[2] - a[2]) * t])
                            vi = len(verts) - 1
                            vcache[key] = vi
                        cross.append(vi)
                    if len(cross) < 3:
                        continue
                    # gradient estimate for consistent outward winding
                    mx = (pv[0][0] + pv[1][0] + pv[2][0] + pv[3][0]) * 0.25
                    my = (pv[0][1] + pv[1][1] + pv[2][1] + pv[3][1]) * 0.25
                    mz = (pv[0][2] + pv[1][2] + pv[2][2] + pv[3][2]) * 0.25
                    mf = (fv[0] + fv[1] + fv[2] + fv[3]) * 0.25
                    gx = gy = gz = 0.0
                    for j in range(4):
                        w = fv[j] - mf
                        gx += w * (pv[j][0] - mx)
                        gy += w * (pv[j][1] - my)
                        gz += w * (pv[j][2] - mz)
                    tris = ((cross[0], cross[1], cross[2]),)
                    if len(cross) == 4:
                        tris = ((cross[0], cross[1], cross[3]),
                                (cross[0], cross[3], cross[2]))
                    for tri in tris:
                        a, b, c = verts[tri[0]], verts[tri[1]], verts[tri[2]]
                        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                        wx, wy, wz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
                        cxn = uy * wz - uz * wy
                        cyn = uz * wx - ux * wz
                        czn = ux * wy - uy * wx
                        if cxn * gx + cyn * gy + czn * gz < 0.0:
                            faces.append((tri[0], tri[2], tri[1]))
                        else:
                            faces.append(tri)
    if verbose:
        print(f"  polygonized: {len(verts)} verts, {len(faces)} tris")
    return verts, faces


# ----------------------------------------------------------------------------
# mesh post-processing
# ----------------------------------------------------------------------------
def adjacency(verts, faces):
    adj = [set() for _ in verts]
    for a, b, c in faces:
        adj[a].add(b); adj[a].add(c)
        adj[b].add(a); adj[b].add(c)
        adj[c].add(a); adj[c].add(b)
    return [tuple(s) for s in adj]


def taubin_smooth(verts, faces, iterations=4, lam=0.5, mu=-0.53):
    """Volume preserving Laplacian smoothing (removes tet-grid faceting)."""
    adj = adjacency(verts, faces)
    for _ in range(iterations):
        for w in (lam, mu):
            new = []
            for i, v in enumerate(verts):
                nb = adj[i]
                if not nb:
                    new.append(v)
                    continue
                sx = sy = sz = 0.0
                for j in nb:
                    o = verts[j]
                    sx += o[0]; sy += o[1]; sz += o[2]
                inv = 1.0 / len(nb)
                new.append([v[0] + w * (sx * inv - v[0]),
                            v[1] + w * (sy * inv - v[1]),
                            v[2] + w * (sz * inv - v[2])])
            verts = new
    return verts


def vertex_normals(verts, faces):
    nrm = [[0.0, 0.0, 0.0] for _ in verts]
    for a, b, c in faces:
        va, vb, vc = verts[a], verts[b], verts[c]
        ux, uy, uz = vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]
        wx, wy, wz = vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]
        nx_ = uy * wz - uz * wy
        ny_ = uz * wx - ux * wz
        nz_ = ux * wy - uy * wx
        for i in (a, b, c):
            n = nrm[i]
            n[0] += nx_; n[1] += ny_; n[2] += nz_
    out = []
    for n in nrm:
        l = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
        out.append((0.0, 1.0, 0.0) if l < 1e-12
                   else (n[0] / l, n[1] / l, n[2] / l))
    return out


def bounds(verts):
    x0 = y0 = z0 = inf
    x1 = y1 = z1 = -inf
    for v in verts:
        if v[0] < x0: x0 = v[0]
        if v[1] < y0: y0 = v[1]
        if v[2] < z0: z0 = v[2]
        if v[0] > x1: x1 = v[0]
        if v[1] > y1: y1 = v[1]
        if v[2] > z1: z1 = v[2]
    return (x0, y0, z0), (x1, y1, z1)


def fit_height(verts, height, sit_on_ground=True):
    """Uniformly scale so the model is `height` tall; centre X/Z, base at y=0."""
    (x0, y0, z0), (x1, y1, z1) = bounds(verts)
    s = height / (y1 - y0)
    cx = (x0 + x1) * 0.5
    cz = (z0 + z1) * 0.5
    out = []
    for v in verts:
        out.append([(v[0] - cx) * s,
                    (v[1] - y0) * s if sit_on_ground else v[1] * s,
                    (v[2] - cz) * s])
    return out


def mesh_stats(verts, faces):
    """Volume/area plus a manifold check (every edge used exactly twice)."""
    edges = {}
    vol = 0.0
    area = 0.0
    for a, b, c in faces:
        va, vb, vc = verts[a], verts[b], verts[c]
        vol += (va[0] * (vb[1] * vc[2] - vb[2] * vc[1])
                - va[1] * (vb[0] * vc[2] - vb[2] * vc[0])
                + va[2] * (vb[0] * vc[1] - vb[1] * vc[0])) / 6.0
        ux, uy, uz = vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]
        wx, wy, wz = vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]
        cx_ = uy * wz - uz * wy
        cy_ = uz * wx - ux * wz
        cz_ = ux * wy - uy * wx
        area += 0.5 * sqrt(cx_ * cx_ + cy_ * cy_ + cz_ * cz_)
        for e in ((a, b), (b, c), (c, a)):
            key = (e[0], e[1]) if e[0] < e[1] else (e[1], e[0])
            edges[key] = edges.get(key, 0) + 1
    bad = sum(1 for v in edges.values() if v != 2)
    return {"volume": vol, "area": area, "open_edges": bad,
            "verts": len(verts), "tris": len(faces)}


# ----------------------------------------------------------------------------
# exporters
# ----------------------------------------------------------------------------
def write_obj(path, verts, faces, face_mat=None, materials=None,
              mtl_name=None, obj_name="model"):
    normals = vertex_normals(verts, faces)
    lines = []
    if mtl_name:
        lines.append(f"mtllib {mtl_name}")
    lines.append(f"o {obj_name}")
    for v in verts:
        lines.append("v %.4f %.4f %.4f" % (v[0], v[1], v[2]))
    for n in normals:
        lines.append("vn %.4f %.4f %.4f" % (n[0], n[1], n[2]))
    if face_mat is None:
        for a, b, c in faces:
            lines.append(f"f {a+1}//{a+1} {b+1}//{b+1} {c+1}//{c+1}")
    else:
        order = {}
        for fi, m in enumerate(face_mat):
            order.setdefault(m, []).append(fi)
        for m in sorted(order, key=lambda x: str(x)):
            lines.append(f"g {m}")
            lines.append(f"usemtl {m}")
            for fi in order[m]:
                a, b, c = faces[fi]
                lines.append(f"f {a+1}//{a+1} {b+1}//{b+1} {c+1}//{c+1}")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def write_mtl(path, materials):
    out = ["# 1970s toy palette"]
    for name, m in materials.items():
        r, g, b = m["color"]
        out.append(f"newmtl {name}")
        out.append("Ka %.3f %.3f %.3f" % (r * 0.2, g * 0.2, b * 0.2))
        out.append("Kd %.3f %.3f %.3f" % (r, g, b))
        spec = m.get("spec", 0.25)
        out.append("Ks %.3f %.3f %.3f" % (spec, spec, spec))
        out.append("Ns %.1f" % m.get("shine", 30.0))
        out.append("d 1.0")
        out.append("illum 2")
        out.append("")
    with open(path, "w") as fh:
        fh.write("\n".join(out))


def write_stl(path, verts, faces):
    with open(path, "wb") as fh:
        fh.write(b"chunky 70s dragon-unicorn : generated with sdfkit".ljust(80, b" "))
        fh.write(struct.pack("<I", len(faces)))
        pack = struct.Struct("<12fH").pack
        for a, b, c in faces:
            va, vb, vc = verts[a], verts[b], verts[c]
            ux, uy, uz = vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]
            wx, wy, wz = vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]
            nx_ = uy * wz - uz * wy
            ny_ = uz * wx - ux * wz
            nz_ = ux * wy - uy * wx
            l = sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_) or 1.0
            fh.write(pack(nx_ / l, ny_ / l, nz_ / l,
                          va[0], va[1], va[2],
                          vb[0], vb[1], vb[2],
                          vc[0], vc[1], vc[2], 0))



# ----------------------------------------------------------------------------
# exact per-point material labelling (crisper than the coarse grid)
# ----------------------------------------------------------------------------
class LabelIndex:
    """Nearest-primitive material lookup, accelerated by a bucket grid."""

    def __init__(self, prims, bucket=12.0, default=None):
        self.bucket = bucket
        self.default = default
        self.cells = {}
        for p in prims:
            if p.no_label or p.label is None or p.op == "sub":
                continue
            grow = 5.0 + max(0.0, p.bias) + p.k
            if p.op == "paint":
                grow += 5.0
            b0 = [(p.bmin[i] - grow) for i in range(3)]
            b1 = [(p.bmax[i] + grow) for i in range(3)]
            if max(abs(v) for v in b0 + b1) > BIG / 2:
                continue
            for ix in range(int(b0[0] // bucket), int(b1[0] // bucket) + 1):
                for iy in range(int(b0[1] // bucket), int(b1[1] // bucket) + 1):
                    for iz in range(int(b0[2] // bucket), int(b1[2] // bucket) + 1):
                        self.cells.setdefault((ix, iy, iz), []).append(p)

    def at(self, x, y, z):
        b = self.bucket
        lst = self.cells.get((int(x // b), int(y // b), int(z // b)))
        if not lst:
            return self.default
        best = BIG
        lab = self.default
        for p in lst:
            d = p.sdf(x, y, z) - p.bias
            if d < best:
                best = d
                lab = p.label
        return lab
