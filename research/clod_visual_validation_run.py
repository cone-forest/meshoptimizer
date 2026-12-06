#!/usr/bin/env python3
"""Orchestrate visual+perf validation across stock / DiffSimp / Q0-converge arms.

Writes screenshots under media/visual-validation, machine JSON under
internal/autoresearch/visual-validation, and HTML under docs/autoresearch/visual-validation.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

STORE = Path("/cursor/stores/bc-cdce8564-238c-402b-9083-03016f331f2e")
DOCS = STORE / "docs" / "autoresearch" / "visual-validation"
MEDIA = STORE / "media" / "visual-validation"
INTERNAL = STORE / "internal" / "autoresearch" / "visual-validation"
MESHOPT = Path("/agent/repos/meshoptimizer")
BIN = MESHOPT / "build-visual" / "clusterlod_visual_validate"
CORPUS = Path("/tmp/visual-validation/corpus")
WORK = Path("/tmp/visual-validation/work")
ARMS = ("stock", "diffsimp", "converge")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def png_to_ppm(png: Path, ppm: Path) -> bool:
    try:
        from PIL import Image
        import numpy as np

        im = Image.open(png).convert("RGB")
        # Cap texture size for soft-raster
        im.thumbnail((1024, 1024))
        arr = np.asarray(im, dtype=np.uint8)
        h, w = arr.shape[:2]
        with ppm.open("wb") as f:
            f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
            f.write(arr.tobytes())
        return True
    except Exception as e:
        print("png_to_ppm fail", png, e)
        return False


def convert_ppms_to_jpg(ppm_dir: Path, jpg_dir: Path) -> int:
    from PIL import Image

    jpg_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for ppm in sorted(ppm_dir.glob("*.ppm")):
        out = jpg_dir / (ppm.stem + ".jpg")
        Image.open(ppm).convert("RGB").save(out, quality=90)
        n += 1
    return n


def run_arm(mesh: dict, arm: str) -> dict:
    mesh_id = mesh["id"]
    obj = Path(mesh["path"])
    out_dir = WORK / "cuts" / mesh_id / arm
    screens = WORK / "ppm" / mesh_id / arm
    if out_dir.exists():
        shutil.rmtree(out_dir)
    if screens.exists():
        shutil.rmtree(screens)
    out_dir.mkdir(parents=True)
    screens.mkdir(parents=True)

    albedo_ppm = None
    if mesh.get("albedo") and Path(mesh["albedo"]).exists():
        albedo_ppm = WORK / "albedo" / f"{mesh_id}.ppm"
        albedo_ppm.parent.mkdir(parents=True, exist_ok=True)
        if not albedo_ppm.exists():
            png_to_ppm(Path(mesh["albedo"]), albedo_ppm)

    cmd = [
        str(BIN),
        "--obj",
        str(obj),
        "--out-dir",
        str(out_dir),
        "--arm",
        arm,
        "--screens-dir",
        str(screens),
        "--max-diffsimp-tris",
        "150000",
        "--max-screen-tris",
        "350000",
    ]
    if albedo_ppm and albedo_ppm.exists():
        cmd += ["--albedo-ppm", str(albedo_ppm)]

    print("RUN", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    log = {"cmd": cmd, "returncode": p.returncode, "stdout": p.stdout[-4000:], "stderr": p.stderr[-4000:]}
    (INTERNAL / "logs").mkdir(parents=True, exist_ok=True)
    (INTERNAL / "logs" / f"{mesh_id}_{arm}.json").write_text(json.dumps(log, indent=2))
    print(p.stdout)
    if p.stderr:
        print(p.stderr, file=sys.stderr)
    return log


def merge_oracle_cuts(dest: Path) -> int:
    """Collect mid-distance (d04) cuts for Vast oracle timings."""
    if dest.exists():
        shutil.rmtree(dest)
    cuts = dest / "cuts"
    cuts.mkdir(parents=True)
    kept = []
    for mesh_dir in sorted((WORK / "cuts").glob("*")):
        for arm in ARMS:
            src = mesh_dir / arm / "cuts"
            if not src.is_dir():
                continue
            for jp in src.glob("*_d04.json"):
                stem = jp.stem
                for suf in (".json", ".pos.f32", ".idx.u32"):
                    sp = src / f"{stem}{suf}"
                    if sp.exists():
                        shutil.copy2(sp, cuts / f"{stem}{suf}")
                kept.append(stem)
    man = {
        "schema": "clusterlod_cut_export/v1",
        "created_at": utc_now(),
        "note": "Visual-validation mid-distance (d04) cuts for CuRast oracle; pipeline_impl=standalone_atomic_depth",
        "cuts": kept,
    }
    (dest / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    return len(kept)


def build_html(corpus: dict, timings: dict | None) -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    # Copy jpgs into media with relative paths used by HTML
    jpg_root = MEDIA / "frames"
    if (WORK / "jpg").exists():
        if jpg_root.exists():
            shutil.rmtree(jpg_root)
        shutil.copytree(WORK / "jpg", jpg_root)

    meshes = corpus["meshes"]
    arms = [
        ("stock", "Stock CLOD (defaults)"),
        ("diffsimp", "DiffSimp (master defaults)"),
        ("converge", "Q0 converge recipe (PR #10)"),
    ]
    # Discover available frames
    frames = {}
    for p in sorted(jpg_root.glob("*.jpg")) if jpg_root.exists() else []:
        # name_arm_dXX.jpg
        parts = p.stem.rsplit("_", 2)
        if len(parts) < 3:
            continue
        mesh, arm, d = parts[0], parts[1], parts[2]
        # mesh ids can contain underscores — parse from known arms
        for a, _ in arms:
            token = f"_{a}_"
            if token in p.stem:
                mesh = p.stem[: p.stem.rfind(token)]
                rest = p.stem[len(mesh) + 1 :]
                arm = a
                d = rest[len(a) + 1 :]
                frames.setdefault(mesh, {}).setdefault(arm, {})[d] = f"../../media/visual-validation/frames/{p.name}"
                break

    timing_rows = []
    if timings:
        for t in timings.get("timings") or []:
            timing_rows.append(t)

    html = []
    html.append("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>CLOD Visual + Perf Validation</title>
<style>
:root { --bg:#111418; --panel:#1a1f26; --text:#e8eaed; --muted:#9aa3ad; --accent:#7cb3ff; --line:#2a313a; }
* { box-sizing: border-box; }
body { margin:0; font: 15px/1.45 "IBM Plex Sans", "Segoe UI", sans-serif; background:linear-gradient(160deg,#0e1217,#1a222c 40%,#12161c); color:var(--text); }
header { padding:28px 32px 12px; border-bottom:1px solid var(--line); }
header h1 { margin:0 0 6px; font-size:28px; letter-spacing:-0.02em; }
header p { margin:0; color:var(--muted); max-width: dual; max-width: 70ch; }
.wrap { padding:20px 32px 64px; }
.controls { display:flex; flex-wrap:wrap; gap:16px; align-items:center; margin:18px 0 24px; padding:14px 16px; background:var(--panel); border:1px solid var(--line); border-radius:12px; }
.controls label { color:var(--muted); font-size:13px; }
select, input[type=range] { accent-color: var(--accent); }
.grid { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:12px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:12px; overflow:hidden; }
.card h3 { margin:0; padding:10px 12px; font-size:13px; color:var(--muted); border-bottom:1px solid var(--line); text-transform:uppercase; letter-spacing:0.04em; }
.card img { width:100%; aspect-ratio:16/9; object-fit:cover; background:#000; display:block; }
.meta { padding:10px 12px 12px; font-size:12px; color:var(--muted); }
table { width:100%; border-collapse:collapse; margin-top:10px; font-size:13px; }
th, td { border-bottom:1px solid var(--line); padding:8px 10px; text-align:left; }
th { color:var(--muted); font-weight:600; }
.note { margin-top:28px; padding:16px; background:var(--panel); border-radius:12px; border:1px solid var(--line); color:var(--muted); }
.pill { display:inline-block; padding:2px 8px; border-radius:999px; background:#243041; color:var(--accent); font-size:12px; }
@media (max-width: 980px) { .grid { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <h1>CLOD visual + performance validation</h1>
  <p>Three arms · 1080p soft-shaded textured frames · 10 camera distances (DAG cuts) · CuRast full-frame timings on Vast RTX 3060 (<span class="pill">pipeline_impl=standalone_atomic_depth</span>).</p>
</header>
<div class="wrap">
""")
    html.append("<div class='controls'>")
    html.append("<label>Mesh <select id='mesh'>")
    for m in meshes:
        html.append(f"<option value='{m['id']}'>{m['id']} ({m['tris']:,} tris)</option>")
    html.append("</select></label>")
    html.append("<label>Distance <input id='dist' type='range' min='0' max='9' value='4'/> <span id='distLabel'>d04</span></label>")
    html.append("<span id='status' class='pill'>ready</span>")
    html.append("</div>")

    html.append("<div class='grid' id='view'>")
    for arm, title in arms:
        html.append(f"<div class='card'><h3>{title}</h3><img id='img_{arm}' alt='{arm}'/><div class='meta' id='meta_{arm}'></div></div>")
    html.append("</div>")

    # licenses
    html.append("<div class='note'><strong>Corpus licenses</strong><ul>")
    for m in meshes:
        html.append(f"<li><code>{m['id']}</code> — {m['license']} — <a href='{m['url']}'>{m['url']}</a></li>")
    html.append("</ul>")
    html.append("<p><strong>Development arm (converge):</strong> max_triangles=128, cluster_spatial=true, cluster_fill_weight=0.3, cluster_split_factor=2, simplify_ratio=0.5, simplify_error_merge_previous=2.25, simplify_error_merge_additive=0.25, partition_size=16, partition_repair_passes=0 (converge-report pass-2 Q0 shipping recipe).</p>")
    html.append("<p>DiffSimp arm skipped for meshes above 150k tris (bake budget). Missing panels mean skip or dense-cut soft-raster cap.</p>")
    html.append("</div>")

    # timings table
    html.append("<div class='note'><strong>Vast RTX 3060 timings</strong> (mid-distance d04; full_frame = cut_assemble + atomic_depth raster)")
    html.append("<table><thead><tr><th>cut_id</th><th>assemble_ms</th><th>pipeline_ms</th><th>full_frame_ms</th><th>vis_tris</th></tr></thead><tbody>")
    if timing_rows:
        for t in sorted(timing_rows, key=lambda x: x.get("cut_id") or ""):
            html.append(
                "<tr><td>{cut}</td><td>{a}</td><td>{p}</td><td>{f}</td><td>{v}</td></tr>".format(
                    cut=t.get("cut_id"),
                    a=t.get("cut_assemble_ms"),
                    p=t.get("curast_visbuffer_pipeline_ms"),
                    f=t.get("full_frame_ms"),
                    v=t.get("num_visible_tris"),
                )
            )
    else:
        html.append("<tr><td colspan='5'>Timings pending / unavailable</td></tr>")
    html.append("</tbody></table></div>")

    # embed frame index
    html.append("<script>\n")
    html.append("const FRAMES = " + json.dumps(frames) + ";\n")
    html.append(
        """
const arms = ['stock','diffsimp','converge'];
function refresh(){
  const mesh = document.getElementById('mesh').value;
  const di = document.getElementById('dist').value.padStart(2,'0');
  document.getElementById('distLabel').textContent = 'd'+di;
  let found=0;
  for (const arm of arms){
    const img = document.getElementById('img_'+arm);
    const meta = document.getElementById('meta_'+arm);
    const path = (((FRAMES[mesh]||{})[arm]||{})['d'+di]);
    if(path){ img.src=path; meta.textContent=path.split('/').pop(); found++; }
    else { img.removeAttribute('src'); meta.textContent='(no frame)'; }
  }
  document.getElementById('status').textContent = found+'/3 frames';
}
document.getElementById('mesh').addEventListener('change', refresh);
document.getElementById('dist').addEventListener('input', refresh);
refresh();
"""
    )
    html.append("</script>\n</div></body></html>\n")
    (DOCS / "index.html").write_text("".join(html))
    print("wrote", DOCS / "index.html")


def main() -> int:
    if not BIN.exists():
        print("missing binary", BIN, file=sys.stderr)
        return 1
    corpus = json.loads((CORPUS / "corpus_manifest.json").read_text())
    INTERNAL.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)

    only = os.environ.get("VV_ONLY_MESHES")
    meshes = corpus["meshes"]
    if only:
        want = set(only.split(","))
        meshes = [m for m in meshes if m["id"] in want]

    summary = {"created_at": utc_now(), "arms": list(ARMS), "meshes": [], "recipe_converge": {
        "max_triangles": 128, "cluster_spatial": True, "cluster_fill_weight": 0.3,
        "cluster_split_factor": 2, "simplify_ratio": 0.5,
        "simplify_error_merge_previous": 2.25, "simplify_error_merge_additive": 0.25,
        "partition_size": 16, "partition_repair_passes": 0,
    }}

    for mesh in meshes:
        entry = {"id": mesh["id"], "tris": mesh["tris"], "arms": {}}
        for arm in ARMS:
            log = run_arm(mesh, arm)
            entry["arms"][arm] = {"returncode": log["returncode"]}
        summary["meshes"].append(entry)
        (INTERNAL / "run_summary_partial.json").write_text(json.dumps(summary, indent=2))

    # Convert screenshots
    ppm_root = WORK / "ppm"
    jpg_root = WORK / "jpg"
    jpg_root.mkdir(parents=True, exist_ok=True)
    njpg = 0
    if ppm_root.exists():
        from PIL import Image

        for ppm in ppm_root.rglob("*.ppm"):
            out = jpg_root / (ppm.stem + ".jpg")
            Image.open(ppm).convert("RGB").save(out, quality=90)
            njpg += 1
    print("jpgs", njpg)

    oracle_dir = INTERNAL / "cuts_mid_d04"
    ncuts = merge_oracle_cuts(oracle_dir)
    print("oracle cuts", ncuts)

    timings = None
    tp = INTERNAL / "curast_timings_visual_rtx3060.json"
    if tp.exists():
        timings = json.loads(tp.read_text())

    build_html(corpus, timings)
    summary["n_jpgs"] = njpg
    summary["n_oracle_cuts"] = ncuts
    summary["finished_at"] = utc_now()
    (INTERNAL / "run_summary.json").write_text(json.dumps(summary, indent=2))
    shutil.copy2(CORPUS / "corpus_manifest.json", INTERNAL / "corpus_manifest.json")
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
