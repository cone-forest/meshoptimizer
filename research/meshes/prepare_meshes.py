#!/usr/bin/env python3
"""Fetch the classic watertight evaluation meshes and write position-only OBJ files.

Requires: numpy, trimesh, pymeshfix, manifold3d (pip install trimesh pymeshfix manifold3d).
Usage: python3 prepare_meshes.py [output_dir]   (default: the directory of this script)
"""
import io
import os
import sys
import tarfile
import urllib.request
import zipfile

import manifold3d
import numpy as np
import pymeshfix
import trimesh

STANFORD = "https://graphics.stanford.edu/pub/3Dscanrep"
JACOBSON = "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data"
CRANE = "https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository"


def fetch(url):
    print("fetch", url)
    with urllib.request.urlopen(url) as r:
        return r.read()


def parse_obj(text):
    verts, faces = [], []
    for line in text.splitlines():
        t = line.split()
        if t and t[0] == "v":
            verts.append([float(x) for x in t[1:4]])
        elif t and t[0] == "f":
            idx = [int(x.split("/")[0]) - 1 for x in t[1:]]
            faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return trimesh.Trimesh(verts, faces, process=True)


def fill_holes(mesh):
    mf = pymeshfix.MeshFix(mesh.vertices.copy(), mesh.faces.copy())
    mf.repair(joincomp=False, remove_smallest_components=False)
    out = trimesh.Trimesh(mf.points, mf.faces, process=True)
    if out.volume < 0:
        out.invert()
    return out


def repair_single(mesh):
    # Largest component only: drops the isolated debris that decimation leaves behind.
    mesh = max(mesh.split(only_watertight=False), key=lambda c: len(c.faces))
    return fill_holes(mesh)


def repair_union(mesh):
    # Multi-part model (teapot): close each part separately, then Boolean-union into one manifold.
    parts = [fill_holes(c) for c in mesh.split(only_watertight=False)]
    ms = [
        manifold3d.Manifold(
            manifold3d.Mesh(
                vert_properties=np.asarray(p.vertices, dtype=np.float32),
                tri_verts=np.asarray(p.faces, dtype=np.uint32),
            )
        )
        for p in parts
    ]
    u = ms[0]
    for m in ms[1:]:
        u = u + m
    o = u.to_mesh()
    return trimesh.Trimesh(o.vert_properties[:, :3], o.tri_verts, process=True)


def write_obj(mesh, path, header):
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    with open(path, "w") as f:
        for line in header:
            f.write("# %s\n" % line)
        for v in mesh.vertices:
            f.write("v %.7g %.7g %.7g\n" % tuple(v))
        for t in mesh.faces:
            f.write("f %d %d %d\n" % (t[0] + 1, t[1] + 1, t[2] + 1))
    print("wrote", path, len(mesh.vertices), "verts", len(mesh.faces), "tris")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out, exist_ok=True)

    tar = tarfile.open(fileobj=io.BytesIO(fetch(STANFORD + "/bunny.tar.gz")))
    ply = tar.extractfile("bunny/reconstruction/bun_zipper_res2.ply").read()
    bunny = trimesh.load(io.BytesIO(ply), file_type="ply", process=True)
    write_obj(repair_single(bunny), os.path.join(out, "bunny.obj"), [
        "Stanford Bunny (bun_zipper_res2.ply), (c) Stanford Computer Graphics Laboratory.",
        "Non-commercial research use with credit; see README.md. Holes filled with pymeshfix.",
        "Source: " + STANFORD + "/bunny.tar.gz",
    ])

    tar = tarfile.open(fileobj=io.BytesIO(fetch(STANFORD + "/dragon/dragon_recon.tar.gz")))
    ply = tar.extractfile("dragon_recon/dragon_vrip_res3.ply").read()
    dragon = trimesh.load(io.BytesIO(ply), file_type="ply", process=True)
    write_obj(repair_single(dragon), os.path.join(out, "dragon.obj"), [
        "Stanford Dragon (dragon_vrip_res3.ply), (c) Stanford Computer Graphics Laboratory.",
        "Non-commercial research use with credit; see README.md. Holes filled with pymeshfix.",
        "Source: " + STANFORD + "/dragon/dragon_recon.tar.gz",
    ])

    teapot = parse_obj(fetch(JACOBSON + "/teapot.obj").decode())
    write_obj(repair_union(teapot), os.path.join(out, "teapot.obj"), [
        "Utah teapot (Martin Newell, 1975), tessellation from alecjacobson/common-3d-test-models.",
        "Body/spout/handle/lid capped separately and unioned into one manifold (manifold3d).",
        "Source: " + JACOBSON + "/teapot.obj",
    ])

    zf = zipfile.ZipFile(io.BytesIO(fetch(CRANE + "/spot.zip")))
    name = next(n for n in zf.namelist() if n.endswith("spot_triangulated.obj"))
    spot = parse_obj(zf.read(name).decode())
    write_obj(spot, os.path.join(out, "spot.obj"), [
        "Spot the cow, Keenan Crane, CC0 1.0 (public domain). Positions only, unmodified topology.",
        "Source: " + CRANE + "/spot.zip",
    ])


if __name__ == "__main__":
    main()
