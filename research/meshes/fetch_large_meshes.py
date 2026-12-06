#!/usr/bin/env python3
"""Download large (not-in-repo) evaluation meshes into research/meshes/large/.

The in-repo set stops at ~45k tris. This script fetches the 100k–1M ladder
without committing binaries. Default output is a sibling `large/` directory
that is gitignored.

  python3 research/meshes/fetch_large_meshes.py            # armadillo + full dragon
  python3 research/meshes/fetch_large_meshes.py --hakone   # also Hakone 1M GLB
  python3 research/meshes/fetch_large_meshes.py --dry-run  # print URLs only

Armadillo arrives as OBJ. The full Stanford dragon is a ~34MB+ tar of PLY;
converted to position-only OBJ when trimesh is installed, otherwise the PLY
is left as-is. Hakone is GLB (not OBJ) — clusterlod_hierarchy_search loads
OBJ only; convert separately (e.g. trimesh / Blender) if you need an OBJ.
"""
from __future__ import print_function

import argparse
import io
import os
import sys
import tarfile
import urllib.request

STANFORD = "https://graphics.stanford.edu/pub/3Dscanrep"
JACOBSON = "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data"
HAKONE_GLB = "https://users.cg.tuwien.ac.at/~mschuetz/permanent/curast/hakone_1M.glb"

ARMADILLO_URL = JACOBSON + "/armadillo.obj"
DRAGON_TAR_URL = STANFORD + "/dragon/dragon_recon.tar.gz"
DRAGON_PLY_MEMBER = "dragon_recon/dragon_vrip.ply"

LADDER = [
    ("spot.obj (in-repo)", "~6k tris", "research/meshes/spot.obj"),
    ("teapot.obj (in-repo)", "~7k tris", "research/meshes/teapot.obj"),
    ("bunny.obj (in-repo)", "~16k tris", "research/meshes/bunny.obj"),
    ("dragon.obj res3 (in-repo)", "~45k tris", "research/meshes/dragon.obj"),
    ("armadillo.obj", "~100k tris / ~4.6 MB", ARMADILLO_URL),
    ("dragon_vrip.ply / dragon_full.obj", "~871k tris / Stanford tar ~34MB+", DRAGON_TAR_URL),
    ("hakone_1M.glb (optional)", "~1M tris, GLB not OBJ", HAKONE_GLB),
]


def fetch(url):
    print("fetch", url)
    req = urllib.request.Request(url, headers={"User-Agent": "meshoptimizer-research-fetch/1.0"})
    with urllib.request.urlopen(req) as r:
        return r.read()


def write_bytes(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    print("wrote", path, len(data), "bytes")


def strip_obj_to_vf(text):
    """Keep v/f only; fan-triangulate n-gons. Indices are 1-based in output."""
    verts = []
    faces = []
    for line in text.splitlines():
        if line.startswith("v "):
            t = line.split()
            verts.append((float(t[1]), float(t[2]), float(t[3])))
        elif line.startswith("f "):
            idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
            idx = [i - 1 if i > 0 else i for i in idx]
            for k in range(1, len(idx) - 1):
                faces.append((idx[0], idx[k], idx[k + 1]))
    return verts, faces


def write_obj(path, verts, faces, header):
    with open(path, "w") as f:
        for line in header:
            f.write("# %s\n" % line)
        for v in verts:
            f.write("v %.7g %.7g %.7g\n" % v)
        for t in faces:
            f.write("f %d %d %d\n" % (t[0] + 1, t[1] + 1, t[2] + 1))
    print("wrote", path, len(verts), "verts", len(faces), "tris")


def ply_to_obj_trimesh(ply_bytes, path, header):
    import trimesh

    mesh = trimesh.load(io.BytesIO(ply_bytes), file_type="ply", process=False)
    verts = [(float(v[0]), float(v[1]), float(v[2])) for v in mesh.vertices]
    faces = [(int(t[0]), int(t[1]), int(t[2])) for t in mesh.faces]
    write_obj(path, verts, faces, header)
    return True


def _ply_type_fmt(name, endian):
    table = {
        "char": "b",
        "int8": "b",
        "uchar": "B",
        "uint8": "B",
        "short": "h",
        "int16": "h",
        "ushort": "H",
        "uint16": "H",
        "int": "i",
        "int32": "i",
        "uint": "I",
        "uint32": "I",
        "float": "f",
        "float32": "f",
        "double": "d",
        "float64": "d",
    }
    if name not in table:
        raise ValueError("unsupported ply type %s" % name)
    return endian + table[name]


def ply_to_obj_builtin(ply_bytes, path, header):
    """Minimal PLY reader: float x/y/z vertices + list-valued triangle faces."""
    import struct

    if ply_bytes.startswith(b"\xef\xbb\xbf"):
        ply_bytes = ply_bytes[3:]
    header_end = ply_bytes.find(b"end_header")
    if header_end < 0:
        raise ValueError("PLY missing end_header")
    nl = ply_bytes.find(b"\n", header_end)
    raw_header = ply_bytes[:nl + 1]
    body = ply_bytes[nl + 1:]
    lines = raw_header.decode("ascii", "replace").splitlines()
    if not lines or lines[0].strip() != "ply":
        raise ValueError("not a PLY file")

    fmt = None
    endian = "<"
    elements = []  # (name, count, props) props: ("scalar", type, name) or ("list", count_type, value_type, name)
    current = None
    for line in lines[1:]:
        t = line.split()
        if not t or t[0] == "comment" or t[0] == "obj_info":
            continue
        if t[0] == "format":
            fmt = t[1]
            if fmt == "binary_little_endian":
                endian = "<"
            elif fmt == "binary_big_endian":
                endian = ">"
            elif fmt == "ascii":
                endian = None
            else:
                raise ValueError("unknown ply format %s" % fmt)
        elif t[0] == "element":
            current = [t[1], int(t[2]), []]
            elements.append(current)
        elif t[0] == "property" and current is not None:
            if t[1] == "list":
                current[2].append(("list", t[2], t[3], t[4]))
            else:
                current[2].append(("scalar", t[1], t[2]))
        elif t[0] == "end_header":
            break

    verts = []
    faces = []

    def read_ascii():
        tokens = body.decode("ascii", "replace").split()
        i = 0

        def take(n):
            nonlocal i
            sl = tokens[i:i + n]
            i += n
            return sl

        for name, count, props in elements:
            for _ in range(count):
                rec = {}
                for prop in props:
                    if prop[0] == "scalar":
                        rec[prop[2]] = float(take(1)[0]) if prop[1] in ("float", "float32", "double", "float64") else int(take(1)[0])
                    else:
                        n = int(take(1)[0])
                        rec[prop[3]] = [int(x) for x in take(n)]
                if name == "vertex":
                    verts.append((float(rec["x"]), float(rec["y"]), float(rec["z"])))
                elif name == "face":
                    idx = None
                    for prop in props:
                        if prop[0] == "list":
                            idx = rec[prop[3]]
                            break
                    if idx and len(idx) >= 3:
                        for k in range(1, len(idx) - 1):
                            faces.append((idx[0], idx[k], idx[k + 1]))

    def read_binary():
        off = 0

        def unpack(fmt_s):
            nonlocal off
            size = struct.calcsize(fmt_s)
            val = struct.unpack_from(fmt_s, body, off)
            off += size
            return val

        for name, count, props in elements:
            for _ in range(count):
                rec = {}
                for prop in props:
                    if prop[0] == "scalar":
                        rec[prop[2]] = unpack(_ply_type_fmt(prop[1], endian))[0]
                    else:
                        n = unpack(_ply_type_fmt(prop[1], endian))[0]
                        fmt_v = _ply_type_fmt(prop[2], endian)
                        rec[prop[3]] = [unpack(fmt_v)[0] for _i in range(int(n))]
                if name == "vertex":
                    verts.append((float(rec["x"]), float(rec["y"]), float(rec["z"])))
                elif name == "face":
                    idx = None
                    for prop in props:
                        if prop[0] == "list":
                            idx = rec[prop[3]]
                            break
                    if idx and len(idx) >= 3:
                        for k in range(1, len(idx) - 1):
                            faces.append((int(idx[0]), int(idx[k]), int(idx[k + 1])))

    if fmt == "ascii":
        read_ascii()
    else:
        read_binary()
    write_obj(path, verts, faces, header)


def fetch_armadillo(out_dir):
    text = fetch(ARMADILLO_URL).decode("utf-8", "replace")
    verts, faces = strip_obj_to_vf(text)
    write_obj(
        os.path.join(out_dir, "armadillo.obj"),
        verts,
        faces,
        [
            "Stanford Armadillo via alecjacobson/common-3d-test-models.",
            "Stanford 3D Scanning Repository terms (non-commercial research with credit).",
            "Source: " + ARMADILLO_URL,
        ],
    )


def fetch_dragon(out_dir):
    tar_bytes = fetch(DRAGON_TAR_URL)
    tar = tarfile.open(fileobj=io.BytesIO(tar_bytes))
    member = tar.extractfile(DRAGON_PLY_MEMBER)
    if member is None:
        raise RuntimeError("tar missing %s" % DRAGON_PLY_MEMBER)
    ply = member.read()
    ply_path = os.path.join(out_dir, "dragon_vrip.ply")
    write_bytes(ply_path, ply)
    header = [
        "Stanford Dragon (dragon_vrip.ply), (c) Stanford Computer Graphics Laboratory.",
        "Non-commercial research use with credit; see README.md.",
        "Source: " + DRAGON_TAR_URL,
    ]
    obj_path = os.path.join(out_dir, "dragon_full.obj")
    try:
        ply_to_obj_trimesh(ply, obj_path, header)
        return
    except ImportError:
        print("trimesh not installed; using built-in PLY reader")
    ply_to_obj_builtin(ply, obj_path, header)


def fetch_hakone(out_dir):
    data = fetch(HAKONE_GLB)
    write_bytes(os.path.join(out_dir, "hakone_1M.glb"), data)
    print(
        "note: hakone_1M.glb is glTF binary, not OBJ. "
        "clusterlod_hierarchy_search --obj expects OBJ. Convert with trimesh or Blender if needed."
    )


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=os.path.join(here, "large"), help="output directory (default: research/meshes/large)")
    parser.add_argument("--armadillo", action="store_true", help="download Armadillo ~100k OBJ")
    parser.add_argument("--dragon", action="store_true", help="download full Stanford dragon ~871k")
    parser.add_argument("--hakone", action="store_true", help="download Hakone 1M GLB (optional)")
    parser.add_argument("--all", action="store_true", help="armadillo + dragon + hakone")
    parser.add_argument("--dry-run", action="store_true", help="print URLs and ladder; do not download")
    parser.add_argument("--list", action="store_true", help="print the 10k-1M ladder and exit")
    args = parser.parse_args()

    if args.list or args.dry_run:
        print("10k-1M ladder")
        for name, size, loc in LADDER:
            print("  %-36s %-28s %s" % (name, size, loc))
        if args.list and not args.dry_run:
            return 0

    want_arm = args.armadillo or args.all or not (args.armadillo or args.dragon or args.hakone)
    want_dragon = args.dragon or args.all or not (args.armadillo or args.dragon or args.hakone)
    want_hakone = args.hakone or args.all

    if args.dry_run:
        if want_arm:
            print("would fetch armadillo", ARMADILLO_URL)
        if want_dragon:
            print("would fetch dragon", DRAGON_TAR_URL)
        if want_hakone:
            print("would fetch hakone", HAKONE_GLB)
        print("out-dir", args.out_dir)
        return 0

    os.makedirs(args.out_dir, exist_ok=True)
    if want_arm:
        fetch_armadillo(args.out_dir)
    if want_dragon:
        fetch_dragon(args.out_dir)
    if want_hakone:
        fetch_hakone(args.out_dir)
    print("done. meshes are gitignored under", args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
