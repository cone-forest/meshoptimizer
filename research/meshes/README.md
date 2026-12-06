# Watertight evaluation meshes

Small, closed, manifold triangle meshes for DiffSimp bake/eval runs. All files are position-only OBJ (`v`/`f` triangles), in their original source units.

```
clusterlod_eval --obj research/meshes/bunny.obj [--refine-chain ...]
```

| File | Source | Verts | Tris | Size | Genus | License |
|------|--------|------:|-----:|-----:|------:|---------|
| `bunny.obj` | Stanford Bunny, `bun_zipper_res2.ply`: <https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz> | 8189 | 16374 | 504 KB | 0 | Stanford (non-commercial, credit) |
| `dragon.obj` | Stanford Dragon, `dragon_vrip_res3.ply`: <https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz> | 22403 | 44806 | 1.4 MB | 1 | Stanford (non-commercial, credit) |
| `teapot.obj` | Utah teapot (Martin Newell, 1975), tessellation from <https://github.com/alecjacobson/common-3d-test-models> (`data/teapot.obj`) | 3354 | 6708 | 194 KB | 1 | public-domain model; see below |
| `spot.obj` | Spot the cow, Keenan Crane: <https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/> (`spot.zip`) | 2930 | 5856 | 178 KB | 0 | CC0 1.0 |

## Licenses

- **Stanford models (bunny, dragon)**: from the Stanford 3D Scanning Repository (<https://graphics.stanford.edu/data/3Dscanrep/>). They may be used freely for research and published in scholarly work with credit to the Stanford Computer Graphics Laboratory; they must not be used commercially or appear in a product for sale without permission. Stanford asks that the dragon not be morphed, animated, or subjected to Boolean operators; this applies to the dragon here only through the hole repair noted below. Treat these two files as non-commercial research data, not as MIT-licensed meshoptimizer content.
- **Spot**: CC0 1.0 public-domain dedication by Keenan Crane.
- **Teapot**: the Newell teapot is a widely redistributed 1975 dataset with no explicit license statement. The OBJ tessellation comes from alecjacobson/common-3d-test-models, which carries no license file. Treat it as a long-standing community test model.

## Processing and watertightness

The Stanford `_res*` files are decimated by a crude algorithm that does not preserve topology (the Stanford READMEs say so), and the raw bunny reconstruction also has scan holes. `prepare_meshes.py` regenerates every file here from the source URLs:

- **bunny, dragon**: keep the largest connected component, then fill holes with `pymeshfix`.
- **teapot**: the source is four open parts (body, spout, handle, lid). Each part is capped separately and the parts are Boolean-unioned with `manifold3d` into one closed surface.
- **spot**: used as published (already watertight); only the `v`/`f` records are kept.

Verified on the committed files with an independent edge/vertex check (not the repair library): 0 boundary edges, 0 non-manifold edges, 0 non-manifold vertices, consistently oriented (no directed edge used twice), 1 connected component. Euler characteristic gives the genus column: the repaired dragon decimation has genus 1 (the full-resolution Stanford dragon has no holes, but this decimated version does), and the teapot has genus 1 from its handle. Self-intersections were not checked.

## 10k–1M ladder

In-repo files stay under ~45k tris. Larger meshes are **not committed**; fetch them into gitignored `research/meshes/large/`.

| Mesh | Tris (approx) | Location | How to get |
|------|--------------:|----------|------------|
| `spot.obj` | 6k | in-repo | committed |
| `teapot.obj` | 7k | in-repo | committed |
| `bunny.obj` | 16k | in-repo | committed |
| `dragon.obj` (res3) | 45k | in-repo | committed |
| `armadillo.obj` | 100k | `large/` | `fetch_large_meshes.py --armadillo` — alecjacobson common-3d-test-models OBJ (~4.6 MB). Same Stanford terms as bunny/dragon. |
| `dragon_full.obj` | 871k | `large/` | `fetch_large_meshes.py --dragon` — Stanford `dragon_recon.tar.gz` (~34MB+), `dragon_vrip.ply` converted to position-only OBJ. |
| `hakone_1M.glb` | 1M | `large/` (optional) | `fetch_large_meshes.py --hakone` — CuRast README URL. **GLB ≠ OBJ**; `clusterlod_hierarchy_search --obj` does not load GLB. Convert with trimesh/Blender if you need OBJ. |

```
python3 research/meshes/fetch_large_meshes.py            # armadillo + full dragon
python3 research/meshes/fetch_large_meshes.py --all      # include Hakone GLB
python3 research/meshes/fetch_large_meshes.py --dry-run  # URLs only
```

Default output directory: `research/meshes/large/` (gitignored). Do not commit those binaries.

## Other candidates (not committed)

- Armadillo (Stanford, ~100k tris, watertight genus 0, ~4.6 MB): <https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/armadillo.obj>. Same Stanford terms; omitted for repository size — use `fetch_large_meshes.py`.
- Full-resolution Stanford bunny (`bun_zipper.ply`, 69k tris) and dragon (`dragon_vrip.ply`, 871k tris, 34 MB): too large for in-repo; `fetch_large_meshes.py --dragon` pulls the dragon tar. `prepare_meshes.py` can be pointed at the bunny archive.

## Regenerating

```
pip install numpy trimesh pymeshfix manifold3d
python3 research/meshes/prepare_meshes.py
```
