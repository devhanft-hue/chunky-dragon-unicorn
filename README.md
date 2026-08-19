# Chunky 70's Dragon-Unicorn

A small pot-bellied monster toy: barrel body, stubby legs, oversized head with
googly eyes and a dopey grin, spiral unicorn horn, vestigial dragon wings, a
row of soft dorsal plates, and a curled tail with a heart-shaped spade.
Avocado / harvest-gold / burnt-orange palette.

## Files

| File | What it is |
|---|---|
| `out/chunky_dragon_unicorn.stl` | Binary STL — 3D printing / slicers |
| `out/chunky_dragon_unicorn.obj` | OBJ with per-material face groups + vertex normals |
| `out/chunky_dragon_unicorn.mtl` | Material colours for the OBJ |
| `out/preview.png` | Four-view render (no 3D viewer needed) |

Model: 42.6 × 90.0 × 81.3 mm (W×H×D), 72 cm³, 230,676 triangles.
Watertight and manifold (every edge shared by exactly 2 triangles), base sliced
flat at y = 0 so it stands on a build plate without supports under the feet.

## Regenerating / editing

Pure Python 3, no dependencies.

```bash
python3 monster.py --cell 1.0 --height 90 --smooth 3 --out out
```

* `--cell` voxel size in model units (smaller = finer + slower; 1.6 for quick drafts)
* `--height` final height in mm
* `--smooth` Taubin smoothing passes (volume preserving)
* `--preview` preview tile size in px, `0` to skip

### How it works

* `sdfkit.py` — signed-distance-field primitives (sphere, ellipsoid, tapered
  capsule, rounded box), affine transforms, smooth-blend union/subtract, a
  sparse field builder, marching-tetrahedra polygonizer, Taubin smoothing,
  nearest-primitive material labelling, OBJ/MTL/STL writers.
* `monster.py` — the creature: 147 primitives grouped into `torso`, `head_group`,
  `horn_group`, `ears_group`, `wings`, `dorsal_plates`, `tail`, `legs`.
* `preview.py` — z-buffered Gouraud software renderer that writes a PNG with
  only `zlib`.

Because the whole body is one blended distance field, limbs fuse into the torso
with fat fillets rather than visible seams — that soft-vinyl toy look. Tweak a
part by editing its function; `k=` on any primitive controls how fat the blend
is, `op="paint"` primitives only tint the surface without changing geometry.
