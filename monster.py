"""
Chunky 70's dragon-unicorn -- procedural model.

A small, pot-bellied monster toy: fat barrel body, stubby legs, oversized
head, googly glued-on eyes, a spiral unicorn horn, little vestigial dragon
wings, a row of soft dorsal plates and a curled tail with a heart-shaped
spade. Colour scheme is period-correct: avocado, harvest gold, burnt orange.

Everything is one blended signed distance field, so limbs fuse into the body
with fat fillets instead of hard seams -- that soft-vinyl look.

Run:  python3 monster.py --cell 0.85
Units are millimetres; the mesh is finally scaled to --height mm tall and
sits with its base on y = 0, ready for slicing.
"""

import argparse
import os
import time
from math import sin, cos, pi, radians

import sdfkit as S
from sdfkit import (Prim, sphere, ellipsoid, capsule, transform, Field,
                    polygonize, taubin_smooth, fit_height, mesh_stats,
                    bounds, write_obj, write_mtl, write_stl, LabelIndex)

# ---------------------------------------------------------------------------
# 1970s toy palette
# ---------------------------------------------------------------------------
MATERIALS = {
    "avocado_hide":  {"color": (0.40, 0.49, 0.19), "spec": 0.22, "shine": 26},
    "harvest_gold":  {"color": (0.89, 0.69, 0.23), "spec": 0.20, "shine": 22},
    "burnt_orange":  {"color": (0.80, 0.31, 0.09), "spec": 0.26, "shine": 32},
    "bone_horn":     {"color": (0.95, 0.90, 0.75), "spec": 0.40, "shine": 55},
    "cocoa_hoof":    {"color": (0.27, 0.17, 0.11), "spec": 0.30, "shine": 40},
    "eye_white":     {"color": (0.97, 0.96, 0.92), "spec": 0.60, "shine": 90},
    "eye_pupil":     {"color": (0.05, 0.04, 0.05), "spec": 0.70, "shine": 110},
    "wing_membrane": {"color": (0.84, 0.44, 0.12), "spec": 0.24, "shine": 28},
}
DEFAULT_MAT = "avocado_hide"

BODY = "avocado_hide"
BELLY = "harvest_gold"
SPIKE = "burnt_orange"
HORN = "bone_horn"
HOOF = "cocoa_hoof"
WING = "wing_membrane"

# the head assembly is modelled around y=43 then lifted as one group,
# which gives the little guy an actual neck
HEAD_LIFT = (0.0, 5.0, 1.5)
HEAD_PIVOT = (0.0, 45.0, 25.0)
HEAD_SCALE = 1.10


def clip_below(y0):
    """Intersect the model with the half-space y >= y0 (flat, printable feet)."""
    return Prim(lambda x, y, z: y - y0,
                (-S.BIG, -S.BIG, -S.BIG), (S.BIG, S.BIG, S.BIG),
                k=0.7, op="sub", no_label=True)


def mirrored(fn):
    """Build a part for the right side (x>0) and its mirror image."""
    out = []
    for side in (1, -1):
        out.extend(fn(side))
    return out


def shift(prims, d):
    return [transform(p, translate=d) for p in prims]


def scale_group(prims, s, pivot, extra=(0.0, 0.0, 0.0)):
    """Scale a group about `pivot`, then translate by `extra`."""
    t = (extra[0] + (1.0 - s) * pivot[0],
         extra[1] + (1.0 - s) * pivot[1],
         extra[2] + (1.0 - s) * pivot[2])
    return [transform(p, translate=t, scale=(s, s, s)) for p in prims]


# ---------------------------------------------------------------------------
# body parts
# ---------------------------------------------------------------------------
def torso():
    return [
        # fat barrel + sagging tummy: the whole point of the character
        ellipsoid((0, 7, 0), (26, 25, 30), k=9.0, label=BODY),
        ellipsoid((0, -3, 6), (24, 18, 26), k=9.0, label=BODY),
        ellipsoid((0, 12, 16), (21, 19, 18), k=8.0, label=BODY),   # chest
        ellipsoid((0, 7, -20), (21, 20, 16), k=8.0, label=BODY),   # rump
        # neck: short and thick, but present
        capsule((0, 22, 11), (0, 38, 19), 13.5, 11.0, k=7.0, label=BODY),
        # paint only: pale underside
        ellipsoid((0, -10, 11), (19.5, 13, 21), op="paint",
                  label=BELLY, bias=2.0),
        capsule((0, 24, 22), (0, 38, 27), 8.0, 6.5, op="paint",
                label=BELLY, bias=1.2),
    ]


def head_group():
    """Head parts, authored around y=43 / z=20 then lifted by HEAD_LIFT."""
    parts = [
        ellipsoid((0, 43, 20), (17.5, 16.0, 17.0), k=6.0, label=BODY),   # skull
        ellipsoid((0, 48, 26), (14.0, 8.0, 10.5), k=5.0, label=BODY),    # brow
        capsule((0, 40, 26), (0, 35.0, 41.0), 11.0, 8.6, k=4.0, label=BODY),
        sphere((0, 35.0, 42.5), 8.4, k=3.0, label=BODY),                 # nose ball
        # pale muzzle + chin
        sphere((0, 32.5, 39.5), 7.8, op="paint", label=BELLY, bias=1.6),
        sphere((0, 33.5, 47.0), 5.0, op="paint", label=BELLY, bias=1.0),
    ]
    parts += mirrored(lambda s: [
        sphere((s * 10.0, 38.5, 24.0), 8.5, k=6.0, label=BODY),          # cheeks
        # googly toy eyes, only lightly sunk in
        sphere((s * 9.0, 46.0, 30.0), 5.7, k=0.8, label="eye_white"),
        ellipsoid((s * 9.0, 50.6, 28.5), (6.6, 3.3, 5.6), k=3.0, label=BODY),
        sphere((s * 8.7, 45.4, 35.7), 2.8, op="paint",
               label="eye_pupil", bias=0.9),
        sphere((s * 7.2, 47.1, 34.8), 1.3, op="paint",
               label="eye_white", bias=1.5),                             # catchlight
        # nostrils, out on the actual muzzle surface
        sphere((s * 4.0, 38.6, 49.0), 2.6, k=1.0, op="sub"),
    ])
    # a big dopey smile, cut as three grooves that curl up at the corners
    parts.append(capsule((-4.8, 29.8, 47.0), (4.8, 29.8, 47.0),
                         2.7, k=0.9, op="sub"))
    parts += mirrored(lambda s: [
        capsule((s * 4.8, 29.8, 47.0), (s * 9.2, 32.8, 43.0),
                2.5, 2.0, k=0.9, op="sub"),
    ])
    return parts


def horn_group():
    """Spiral unicorn horn with a helical ridge (authored in head space)."""
    parts = []
    segs = 10

    def spine(t):
        return (0.0, 56.0 + 27.0 * t, 22.0 + 7.0 * t + 3.0 * t * t,
                5.2 * (1.0 - t) ** 0.85 + 0.55)

    for i in range(segs):
        _, y0, z0, r0 = spine(i / segs)
        _, y1, z1, r1 = spine((i + 1) / segs)
        parts.append(capsule((0, y0, z0), (0, y1, z1), r0, r1,
                             k=1.6, label=HORN))
    # helical ridge: little beads twisting up the horn
    beads, turns = 54, 2.6
    for i in range(beads):
        t = i / (beads - 1)
        _, y, z, r = spine(t)
        a = 2.0 * pi * turns * t
        off = r * 0.72
        parts.append(sphere((cos(a) * off, y, z + sin(a) * off),
                            2.65 * (1.0 - 0.70 * t), k=0.7, label=HORN))
    # collar of scales where the horn meets the forehead
    for i in range(7):
        a = radians(-180 + i * 60.0)
        parts.append(sphere((cos(a) * 5.6, 55.5, 21.5 + sin(a) * 5.6), 2.4,
                            k=1.6, label=HORN))
    return parts


def ears_group():
    def side(s):
        ear = capsule((0, 0, 0), (0, 15.0, 0), 7.2, 2.8)
        return [transform(ear,
                          translate=(s * 12.5, 49.0, 11.0),
                          rotate=(-18.0, s * 24.0, s * -40.0),
                          scale=(1.0, 1.0, 0.46),
                          k=3.0, label=BODY)]
    return mirrored(side)


def wings():
    """Stubby, useless little dragon wings."""
    def side(s):
        out = []
        web = ellipsoid((13, 2, 0), (14.5, 11.5, 3.2))
        bones = (capsule((0, 0, 0), (22, 10, 0), 3.2, 1.8),
                 capsule((2, 1, 0), (25, 1, 0), 2.6, 1.4),
                 capsule((2, 1, 0), (17, -8, 0), 2.6, 1.4))
        scallops = (sphere((20, -8, 0), 6.6), sphere((28, 4, 0), 6.2))
        place = dict(translate=(s * 11.5, 22.5, -9.0),
                     rotate=(0.0, s * 40.0, s * 28.0))
        out.append(transform(web, k=2.2, label=WING, **place))
        for b in bones:
            out.append(transform(b, k=2.2, label=BODY, **place))
        for sc in scallops:
            out.append(transform(sc, k=1.2, op="sub", **place))
        return out
    return mirrored(side)


def dorsal_plates():
    """Soft rounded ridge plates down the spine -- 70s toys were never sharp."""
    rows = [
        (33.5, 6.0, 3.2, 8.5, 42),
        (34.0, -2.0, 4.4, 15.0, 20),
        (33.0, -10.0, 4.2, 14.0, 24),
        (30.5, -17.0, 3.6, 11.0, 28),
        (26.5, -23.0, 3.0, 8.5, 36),
        (19.0, -29.0, 2.6, 6.5, 50),
    ]
    out = []
    for (y, z, rb, h, tilt) in rows:
        plate = capsule((0, 0, 0), (0, h, 0), rb, 1.15)
        out.append(transform(plate, translate=(0, y, z),
                             rotate=(-tilt, 0, 0), scale=(0.66, 1.0, 1.0),
                             k=1.1, label=SPIKE))
    return out


def tail():
    path = [
        (0, 10, -28, 8.5),
        (0, 8, -37, 7.2),
        (0, 11, -45, 5.8),
        (0, 18, -50, 4.4),
        (0, 26, -49, 3.2),
        (0, 32, -45.5, 2.4),
    ]
    out = []
    for i in range(len(path) - 1):
        x0, y0, z0, r0 = path[i]
        x1, y1, z1, r1 = path[i + 1]
        out.append(capsule((x0, y0, z0), (x1, y1, z1), r0, r1,
                           k=4.0, label=BODY))
    # heart-shaped spade on the tip
    place = dict(translate=(0, 37.0, -42.0), rotate=(34.0, 0, 0),
                 scale=(0.46, 1.0, 1.0))
    for lobe in (sphere((0, 3.0, -3.4), 5.0), sphere((0, 3.0, 3.4), 5.0)):
        out.append(transform(lobe, k=1.4, label=SPIKE, **place))
    out.append(transform(capsule((0, 3.5, 0), (0, -7.5, 0), 3.4, 0.9),
                         k=1.4, label=SPIKE, **place))
    out.append(transform(sphere((0, 9.5, 0), 3.4), k=1.0, op="sub", **place))
    # two little spikes riding the curl
    for (y, z, h, tilt) in ((13.0, -47.5, 4.4, 80), (21.5, -52.0, 3.8, 115)):
        spike = capsule((0, 0, 0), (0, h, 0), 2.4, 1.0)
        out.append(transform(spike, translate=(0, y, z),
                             rotate=(-tilt, 0, 0), scale=(0.55, 1.0, 1.0),
                             k=1.6, label=SPIKE))
    return out


def legs():
    def side(s):
        out = [
            # front leg
            sphere((s * 14.0, 5.0, 14.0), 10.0, k=7.0, label=BODY),
            capsule((s * 15.0, 0.0, 15.0), (s * 15.0, -22.0, 16.0),
                    8.6, 7.6, k=5.0, label=BODY),
            ellipsoid((s * 15.0, -26.0, 18.0), (8.9, 5.6, 10.6),
                      k=3.0, label=HOOF),
            # hind leg
            ellipsoid((s * 16.0, 3.0, -16.0), (11.0, 13.0, 12.0),
                      k=7.0, label=BODY),
            capsule((s * 16.0, -4.0, -14.0), (s * 15.0, -22.0, -10.0),
                    8.2, 7.6, k=5.0, label=BODY),
            ellipsoid((s * 15.0, -26.0, -8.0), (8.9, 5.6, 10.6),
                      k=3.0, label=HOOF),
        ]
        # fat little toes
        for dx in (-4.6, 0.0, 4.6):
            out.append(sphere((s * 15.0 + dx, -27.0, 25.6), 3.3,
                              k=1.3, label=HOOF))
            out.append(sphere((s * 15.0 + dx, -27.0, -0.4), 3.3,
                              k=1.3, label=HOOF))
        return out
    return mirrored(side)


def build_model():
    prims = []
    prims += torso()
    prims += scale_group(head_group() + horn_group() + ears_group(),
                         HEAD_SCALE, HEAD_PIVOT, HEAD_LIFT)
    prims += wings()
    prims += dorsal_plates()
    prims += tail()
    prims += legs()
    prims.append(clip_below(-30.6))
    return prims


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=float, default=0.85,
                    help="voxel size in mm (smaller = finer, slower)")
    ap.add_argument("--height", type=float, default=90.0,
                    help="final model height in mm")
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--preview", type=int, default=430,
                    help="preview tile size in px (0 = skip)")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    prims = build_model()
    print(f"model: {len(prims)} primitives")

    field = Field(prims, cell=args.cell)
    print(f"grid: {field.nx} x {field.ny} x {field.nz} "
          f"= {field.nx*field.ny*field.nz/1e6:.2f}M cells @ {args.cell}mm")
    field.build()
    print(f"  field built in {time.time()-t0:.1f}s")

    t1 = time.time()
    verts, faces = polygonize(field)
    print(f"  marched in {time.time()-t1:.1f}s")

    # material per triangle: exact nearest-primitive lookup on the raw surface
    t2 = time.time()
    index = LabelIndex(prims, default=DEFAULT_MAT)
    face_mat = []
    for a, b, c in faces:
        va, vb, vc = verts[a], verts[b], verts[c]
        face_mat.append(index.at((va[0] + vb[0] + vc[0]) / 3.0,
                                 (va[1] + vb[1] + vc[1]) / 3.0,
                                 (va[2] + vb[2] + vc[2]) / 3.0))
    print(f"  materials assigned in {time.time()-t2:.1f}s")

    if args.smooth:
        t3 = time.time()
        verts = taubin_smooth(verts, faces, iterations=args.smooth)
        print(f"  smoothed x{args.smooth} in {time.time()-t3:.1f}s")

    verts = fit_height(verts, args.height)
    (x0, y0, z0), (x1, y1, z1) = bounds(verts)
    st = mesh_stats(verts, faces)
    print(f"  size: {x1-x0:.1f} x {y1-y0:.1f} x {z1-z0:.1f} mm "
          f"(W x H x D), volume {st['volume']/1000.0:.1f} cm^3")
    print(f"  mesh: {st['verts']} verts, {st['tris']} tris, "
          f"non-manifold edges: {st['open_edges']}")

    obj = os.path.join(args.out, "chunky_dragon_unicorn.obj")
    mtl = os.path.join(args.out, "chunky_dragon_unicorn.mtl")
    stl = os.path.join(args.out, "chunky_dragon_unicorn.stl")
    write_mtl(mtl, MATERIALS)
    write_obj(obj, verts, faces, face_mat, MATERIALS,
              mtl_name=os.path.basename(mtl), obj_name="chunky_dragon_unicorn")
    write_stl(stl, verts, faces)
    for p in (obj, mtl, stl):
        print(f"  wrote {p} ({os.path.getsize(p)/1024.0:.0f} KB)")

    if args.preview:
        import preview
        t4 = time.time()
        cols = {n: m["color"] for n, m in MATERIALS.items()}
        face_color = [cols.get(m, (0.6, 0.6, 0.6)) for m in face_mat]
        png = os.path.join(args.out, "preview.png")
        w, h = preview.render_sheet(png, verts, faces, face_color,
                                    size=args.preview)
        print(f"  wrote {png} ({w}x{h}, {time.time()-t4:.1f}s)")

    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
