#!/usr/bin/env python3
"""Soft-raster 1080p shaded+textured screenshots from clusterlod cut exports."""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image


def load_cut(cuts_dir: Path, cut_id: str):
    meta = json.loads((cuts_dir / f"{cut_id}.json").read_text())
    npos = meta["vertex_count"] * 3
    nidx = meta["triangle_count"] * 3
    pos = np.fromfile(cuts_dir / f"{cut_id}.pos.f32", dtype=np.float32, count=npos).reshape(-1, 3)
    idx = np.fromfile(cuts_dir / f"{cut_id}.idx.u32", dtype=np.uint32, count=nidx).reshape(-1, 3)
    return meta, pos, idx


def look_at(eye, center, up=np.array([0.0, 1.0, 0.0], dtype=np.float64)):
    eye = np.asarray(eye, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    f = center - eye
    f = f / (np.linalg.norm(f) + 1e-12)
    s = np.cross(f, up)
    sn = np.linalg.norm(s)
    if sn < 1e-8:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        s = np.cross(f, up)
        sn = np.linalg.norm(s)
    s = s / (sn + 1e-12)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float64)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def project(pos, view, fovy_deg, w, h, znear):
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    aspect = w / float(h)
    ones = np.ones((pos.shape[0], 1), dtype=np.float64)
    hp = np.concatenate([pos.astype(np.float64), ones], axis=1)
    cam = (view @ hp.T).T
    x, y, z = cam[:, 0], cam[:, 1], cam[:, 2]
    # OpenGL-ish: camera looks down -Z after lookAt
    zneg = -z
    zneg = np.maximum(zneg, znear * 0.5)
    sx = (f / aspect) * x / zneg
    sy = f * y / zneg
    px = (sx * 0.5 + 0.5) * (w - 1)
    py = (1.0 - (sy * 0.5 + 0.5)) * (h - 1)
    return np.stack([px, py, zneg], axis=1)


def make_checker(n=512, cells=16):
    img = np.zeros((n, n, 3), dtype=np.float32)
    cell = n // cells
    for y in range(n):
        for x in range(n):
            c = ((x // cell) + (y // cell)) & 1
            if c:
                img[y, x] = (0.92, 0.88, 0.78)
            else:
                img[y, x] = (0.22, 0.35, 0.55)
    # add subtle gradient stripes for LOD sensitivity
    yy = np.linspace(0, 1, n)[:, None]
    img *= 0.85 + 0.15 * yy
    return img


def sample_tex(tex, u, v):
    h, w = tex.shape[:2]
    x = (u - np.floor(u)) * (w - 1)
    y = (1.0 - (v - np.floor(v))) * (h - 1)
    x0 = np.clip(x.astype(np.int32), 0, w - 1)
    y0 = np.clip(y.astype(np.int32), 0, h - 1)
    return tex[y0, x0]


def rasterize(meta, pos, idx, albedo_path: Path | None, out_path: Path):
    w, h = meta.get("resolution") or [1920, 1080]
    w, h = int(w), int(h)
    eye = np.asarray(meta["eye"], dtype=np.float64)
    lookat = np.asarray(meta["lookat"], dtype=np.float64)
    fovy = float(meta["fovy_deg"])
    znear = float(meta["znear"])
    view = look_at(eye, lookat)
    scr = project(pos, view, fovy, w, h, znear)

    if albedo_path and albedo_path.exists():
        tex = np.asarray(Image.open(albedo_path).convert("RGB"), dtype=np.float32) / 255.0
    else:
        tex = make_checker()

    # planar UVs from object AABB if no per-vertex uv in cut (cuts are position-only)
    mins = pos.min(axis=0)
    maxs = pos.max(axis=0)
    extent = np.maximum(maxs - mins, 1e-6)
    uv = (pos - mins) / extent
    uv = uv[:, [0, 2]]  # XZ planar

    color = np.zeros((h, w, 3), dtype=np.float32)
    depth = np.full((h, w), np.inf, dtype=np.float32)

    light = np.array([0.35, 0.85, 0.4], dtype=np.float64)
    light = light / np.linalg.norm(light)
    ambient = 0.22

    # vectorized per-triangle CPU raster (bbox loops)
    for t in range(idx.shape[0]):
        i0, i1, i2 = idx[t]
        p0, p1, p2 = scr[i0], scr[i1], scr[i2]
        if p0[2] <= znear * 0.25 or p1[2] <= znear * 0.25 or p2[2] <= znear * 0.25:
            continue
        minx = int(max(0, math.floor(min(p0[0], p1[0], p2[0]))))
        maxx = int(min(w - 1, math.ceil(max(p0[0], p1[0], p2[0]))))
        miny = int(max(0, math.floor(min(p0[1], p1[1], p2[1]))))
        maxy = int(min(h - 1, math.ceil(max(p0[1], p1[1], p2[1]))))
        if minx > maxx or miny > maxy:
            continue
        area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])
        if abs(area) < 1e-8:
            continue
        # face normal in world for shading
        wp0, wp1, wp2 = pos[i0], pos[i1], pos[i2]
        n = np.cross(wp1 - wp0, wp2 - wp0)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n = n / nn
        ndl = float(max(0.0, np.dot(n, light)))
        shade = ambient + (1.0 - ambient) * ndl

        u0, v0 = uv[i0]
        u1, v1 = uv[i1]
        u2, v2 = uv[i2]

        for y in range(miny, maxy + 1):
            for x in range(minx, maxx + 1):
                w0 = (p1[0] - p0[0]) * (y - p0[1]) - (p1[1] - p0[1]) * (x - p0[0])
                w1 = (p2[0] - p1[0]) * (y - p1[1]) - (p2[1] - p1[1]) * (x - p1[0])
                w2 = (p0[0] - p2[0]) * (y - p2[1]) - (p0[1] - p2[1]) * (x - p2[0])
                if area < 0:
                    w0, w1, w2 = -w0, -w1, -w2
                    a = -area
                else:
                    a = area
                if w0 < 0 or w1 < 0 or w2 < 0:
                    continue
                b0, b1, b2 = w1 / a, w2 / a, w0 / a  # barycentric at pixel vs verts 0,1,2 carefully
                # recompute standard barycentrics
                b0 = ((p1[0] - x) * (p2[1] - y) - (p2[0] - x) * (p1[1] - y)) / area
                b1 = ((p2[0] - x) * (p0[1] - y) - (p0[0] - x) * (p2[1] - y)) / area
                b2 = 1.0 - b0 - b1
                if b0 < 0 or b1 < 0 or b2 < 0:
                    continue
                z = b0 * p0[2] + b1 * p1[2] + b2 * p2[2]
                if z >= depth[y, x]:
                    continue
                depth[y, x] = z
                uu = b0 * u0 + b1 * u1 + b2 * u2
                vv = b0 * v0 + b1 * v1 + b2 * v2
                # sample texture (nearest)
                th, tw = tex.shape[:2]
                tx = int((uu - math.floor(uu)) * (tw - 1))
                ty = int((1.0 - (vv - math.floor(vv))) * (th - 1))
                base = tex[ty, tx]
                color[y, x] = base * shade

    # background
    bg = np.array([0.08, 0.09, 0.11], dtype=np.float32)
    mask = np.isfinite(depth)
    img = np.tile(bg, (h, w, 1))
    img[mask] = np.clip(color[mask], 0, 1)
    Image.fromarray((img * 255).astype(np.uint8), "RGB").save(out_path, quality=92)
    return {"cut_id": meta.get("timing", {}).get("cut_id"), "triangles": int(idx.shape[0]), "path": str(out_path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuts-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--albedo-map", default=None, help="JSON map mesh->albedo path")
    ap.add_argument("--filter", default=None, help="substring filter on cut id")
    ap.add_argument("--max-tris", type=int, default=250000, help="skip denser cuts (close-ups)")
    args = ap.parse_args()
    cuts_dir = Path(args.cuts_dir) / "cuts" if (Path(args.cuts_dir) / "cuts").is_dir() else Path(args.cuts_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    albedo = {}
    if args.albedo_map:
        albedo = json.loads(Path(args.albedo_map).read_text())
    results = []
    for jp in sorted(cuts_dir.glob("*.json")):
        cut_id = jp.stem
        if args.filter and args.filter not in cut_id:
            continue
        meta = json.loads(jp.read_text())
        if int(meta.get("triangle_count") or 0) > args.max_tris:
            print("skip dense", cut_id, meta.get("triangle_count"))
            continue
        mesh = meta.get("mesh")
        alb = None
        if mesh and mesh in albedo and albedo[mesh]:
            alb = Path(albedo[mesh])
        elif mesh:
            cand = Path(f"/tmp/visual-validation/corpus/{mesh}_albedo.png")
            if cand.exists():
                alb = cand
        out = out_dir / f"{cut_id}.jpg"
        print("render", cut_id, "tris", meta.get("triangle_count"))
        _, pos, idx = load_cut(cuts_dir, cut_id)
        info = rasterize(meta, pos, idx, alb, out)
        results.append(info)
    (out_dir / "render_manifest.json").write_text(json.dumps(results, indent=2))
    print("rendered", len(results))


if __name__ == "__main__":
    main()
