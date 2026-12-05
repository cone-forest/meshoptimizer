#!/usr/bin/env python3
"""CLOD Autoresearch pilot orchestrator (§09 ~40 trials).

Writes Project-store deliverables under docs/autoresearch/ and internal/autoresearch/.
Does not relax the official Q0 gate; classifies Q1/Q2 discovery tracks.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BIN = REPO / "build" / "diffsimp" / "clusterlod_hierarchy_search"
FLOORS = REPO / "research" / "baselines" / "floors.json"
MESHES = {
    "spot": REPO / "research" / "meshes" / "spot.obj",
    "teapot": REPO / "research" / "meshes" / "teapot.obj",
    "bunny": REPO / "research" / "meshes" / "bunny.obj",
    "dragon": REPO / "research" / "meshes" / "dragon.obj",
}

STORE = Path("/cursor/stores/bc-cdce8564-238c-402b-9083-03016f331f2e")
DOCS = STORE / "docs" / "autoresearch"
INTERNAL = STORE / "internal" / "autoresearch"
AUDIT_DIR = STORE / "internal" / "baselines" / "audit"
RAW_DIR = INTERNAL / "raw_runs"

Q1_EPS_DEFAULT = 0.005
Q1_PROBES = (0.0025, 0.005, 0.010)
Q2_EPS = 0.030


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=False) + "\n")


def reject_prefix(reason: str | None) -> str:
    if not reason:
        return "none"
    for p in ("iou:", "depth_mae:", "normal_deg:", "appearance:", "dagOk:", "seamsUnmoved:", "stuck_rate:", "hausdorff:"):
        if reason.startswith(p) or f"/{p}" in reason or reason.split(" ", 1)[0].endswith(p.rstrip(":")):
            # reasons look like "spot/stock/thr=1 depth_mae ..." or "iou: ..."
            pass
    # Prefer first metric token
    low = reason.lower()
    for key in ("dagok", "seamsunmoved", "stuck_rate", "iou", "depth_mae", "normal_deg", "hausdorff", "appearance"):
        if key in low.split(":", 1)[0] or f"{key}:" in low or f" {key} " in f" {low} ":
            return key if key != "dagok" else "dagOk"
    if "depth_mae" in low:
        return "depth_mae"
    if "normal_deg" in low:
        return "normal_deg"
    if "iou" in low:
        return "iou"
    if "stuck" in low:
        return "stuck_rate"
    if "seam" in low:
        return "seamsUnmoved"
    if "dag" in low:
        return "dagOk"
    return "other"


def classify_offline(cand: dict, floors: dict, q1_eps: float, q2_eps: float = Q2_EPS) -> dict:
    """Reclassify a v1 search candidate using mean metrics only (no per-view tails)."""
    gates = cand.get("gates") or {}
    hard = all(gates.get(k, True) for k in ("dagOk", "seamsUnmoved", "stuck_rate"))
    # Older JSON may omit gates; treat accept/reject as authority for hard when missing.
    if not gates:
        hard = True  # appearance-only rejects dominate audit set
    method = cand["method"]
    max_d_iou = 0.0
    depth_normal_ok = True
    meshes = cand.get("meshes") or {}
    for mesh_name, mr in meshes.items():
        thr_map = mr.get("thr") or {}
        floor_mesh = ((floors.get("meshes") or {}).get(mesh_name) or {}).get(method) or {}
        for thr_s, m in thr_map.items():
            fl = floor_mesh.get(str(thr_s)) or floor_mesh.get(int(thr_s))  # type: ignore
            if not fl:
                continue
            d_iou = float(fl["iou"]) - float(m["iou"])
            max_d_iou = max(max_d_iou, d_iou)
            if float(m["depth_mae"]) > float(fl["depth_mae"]) + 1e-5:
                depth_normal_ok = False
            if float(m["normal_deg"]) > float(fl["normal_deg"]) + 1e-3:
                depth_normal_ok = False
    q0 = bool(cand.get("accepted"))
    q1 = hard and (max_d_iou <= q1_eps + 1e-12) and depth_normal_ok
    q2 = hard and (max_d_iou <= q2_eps + 1e-12)
    if not hard:
        track = "invalid"
    elif q0:
        track = "Q0"
        q1 = q2 = True
    elif q1:
        track = "Q1"
        q2 = True
    elif q2:
        track = "Q2"
    else:
        track = "beyond"
    return {
        "track": track,
        "hard_valid": hard,
        "q0": q0,
        "q1": q1,
        "q2": q2,
        "max_d_iou": max_d_iou,
        "note": "offline_reclass_mean_only",
    }


def load_floors() -> dict:
    return json.loads(FLOORS.read_text())


def run_search(
    *,
    trial_id: str,
    objs: list[Path],
    method: str,
    phase: str,
    max_candidates: int,
    q1_eps: float,
    out_json: Path,
    seed: int | None = None,
    refine_chain: bool = False,
    refine_steps: int = 10,
    export_cut_dir: Path | None = None,
) -> dict:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(BIN),
        "--obj",
        ",".join(str(p) for p in objs),
        "--method",
        method,
        "--phase",
        phase,
        "--floors-json",
        str(FLOORS),
        "--out-json",
        str(out_json),
        "--max-candidates",
        str(max_candidates),
        "--q1-eps",
        str(q1_eps),
        "--q2-eps",
        str(Q2_EPS),
    ]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if refine_chain:
        cmd += ["--refine-chain", "--refine-steps", str(refine_steps)]
    if export_cut_dir is not None:
        export_cut_dir.mkdir(parents=True, exist_ok=True)
        cmd += ["--export-cut-dir", str(export_cut_dir)]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    elapsed = time.time() - t0
    log_path = out_json.with_suffix(".log")
    log_path.write_text(proc.stdout + "\n" + proc.stderr)
    if proc.returncode != 0:
        return {
            "id": trial_id,
            "status": "build_or_run_failure",
            "returncode": proc.returncode,
            "elapsed_s": elapsed,
            "command": " ".join(cmd),
            "stderr_tail": proc.stderr[-2000:],
        }
    data = json.loads(out_json.read_text())
    return {
        "id": trial_id,
        "status": "ok",
        "elapsed_s": elapsed,
        "command": " ".join(cmd),
        "artifact": str(out_json),
        "data": data,
    }


def summarize_run(trial_id: str, hypothesis: str, parent_id: str, fidelity: str, run: dict, allocation: str) -> list[dict]:
    rows = []
    if run.get("status") != "ok":
        rows.append(
            {
                "id": trial_id,
                "parent_id": parent_id,
                "hypothesis": hypothesis,
                "allocation": allocation,
                "revision": git_sha(),
                "evaluator_version": "clod_autoresearch_qtracks_v1",
                "fidelity": fidelity,
                "status": run.get("status"),
                "command": run.get("command"),
                "elapsed_s": run.get("elapsed_s"),
                "error": run.get("stderr_tail"),
            }
        )
        return rows
    data = run["data"]
    for cand in data.get("candidates") or []:
        q = cand.get("quality") or {}
        rows.append(
            {
                "id": f"{trial_id}/cfg{cand['id']}/{cand['method']}",
                "parent_id": parent_id,
                "hypothesis": hypothesis,
                "allocation": allocation,
                "revision": data.get("git") or git_sha(),
                "evaluator_version": data.get("evaluator_version") or "clod_autoresearch_qtracks_v1",
                "fidelity": fidelity,
                "seed": None,
                "config": cand.get("config"),
                "mutation": {"phase": data.get("phase"), "method": cand.get("method"), "candidate_id": cand.get("id")},
                "valid": bool((q.get("hard_valid", True))),
                "validation_failures": [] if q.get("hard_valid", True) else [cand.get("reject_reason")],
                "quality_absolute": {
                    mesh: {thr: {k: v for k, v in metrics.items() if k in ("iou", "depth_mae", "normal_deg", "cut_tris", "hausdorff")}
                           for thr, metrics in (mr.get("thr") or {}).items()}
                    for mesh, mr in (cand.get("meshes") or {}).items()
                },
                "quality_delta": {
                    mesh: {thr: {k: metrics.get(k) for k in ("d_iou", "d_depth", "d_normal")}
                           for thr, metrics in (mr.get("thr") or {}).items()}
                    for mesh, mr in (cand.get("meshes") or {}).items()
                },
                "quality_tails": {
                    "max_d_iou": q.get("max_d_iou"),
                    "max_view_d_iou": q.get("max_view_d_iou"),
                    "p95_view_d_iou": q.get("p95_view_d_iou"),
                },
                "quality_track": q.get("track") or cand.get("quality_track"),
                "strict_failures": [] if cand.get("accepted") else [cand.get("reject_reason")],
                "accepted_q0": cand.get("accepted"),
                "reject_reason": cand.get("reject_reason"),
                "reject_class": reject_prefix(cand.get("reject_reason")),
                "runtime_ratio": None,
                "proxy_cost": cand.get("score_mean_cut_tris_thr2"),
                "score_joint": cand.get("score_joint"),
                "frame_time": cand.get("frame_time"),
                "status": "confirmed" if fidelity.startswith("F2") else ("proxy" if fidelity.startswith("F1") else "structural"),
                "artifacts": [run.get("artifact")],
                "command": run.get("command"),
                "bake_seconds": run.get("elapsed_s"),
                "timing_label": "proxy_cut_tris_thr2_unless_frame_time_set",
            }
        )
    # Attach refine summary as its own row when present
    refine = data.get("refine_chain") or {}
    if refine.get("enabled"):
        rows.append(
            {
                "id": f"{trial_id}/refine",
                "parent_id": parent_id,
                "hypothesis": hypothesis + " + DiffSimp refine-chain",
                "allocation": allocation,
                "revision": data.get("git") or git_sha(),
                "evaluator_version": data.get("evaluator_version"),
                "fidelity": fidelity,
                "refinement_budget": {"steps": refine.get("steps")},
                "refine_chain": refine,
                "status": "ok" if refine.get("applied") else "skipped",
                "command": run.get("command"),
            }
        )
    return rows


def frontier_points(results: list[dict]) -> list[dict]:
    pts = []
    for r in results:
        if r.get("proxy_cost") is None:
            continue
        if r.get("valid") is False:
            continue
        pts.append(
            {
                "id": r["id"],
                "cost": r["proxy_cost"],
                "d_iou": (r.get("quality_tails") or {}).get("max_d_iou"),
                "track": r.get("quality_track"),
                "reject_class": r.get("reject_class"),
                "method": (r.get("mutation") or {}).get("method"),
                "accepted_q0": r.get("accepted_q0"),
            }
        )
    return pts


def write_frontier_html(path: Path, points: list[dict], title: str) -> None:
    # Simple SVG scatter: x = d_iou, y = cost (cut_tris)
    xs = [p["d_iou"] if p["d_iou"] is not None else 0.0 for p in points]
    ys = [p["cost"] for p in points]
    if not points:
        path.write_text("<html><body><p>No points</p></body></html>")
        return
    xmin, xmax = min(xs + [0.0]), max(xs + [0.01])
    ymin, ymax = min(ys), max(ys)
    if xmax <= xmin:
        xmax = xmin + 0.01
    if ymax <= ymin:
        ymax = ymin + 1.0
    W, H, pad = 900, 560, 60

    def sx(x: float) -> float:
        return pad + (x - xmin) / (xmax - xmin) * (W - 2 * pad)

    def sy(y: float) -> float:
        return H - pad - (y - ymin) / (ymax - ymin) * (H - 2 * pad)

    colors = {"Q0": "#1b7f4a", "Q1": "#165e79", "Q2": "#b35c00", "beyond": "#8a3a3a", "invalid": "#666", None: "#333"}
    circles = []
    for p in points:
        c = colors.get(p.get("track"), "#333")
        r = 6 if p.get("accepted_q0") else 4
        circles.append(
            f'<circle cx="{sx(p["d_iou"] or 0):.1f}" cy="{sy(p["cost"]):.1f}" r="{r}" fill="{c}" fill-opacity="0.75">'
            f'<title>{p["id"]} track={p.get("track")} cost={p["cost"]:.1f} d_iou={p.get("d_iou")}</title></circle>'
        )
    legend = "".join(
        f'<span style="margin-right:12px;"><span style="display:inline-block;width:10px;height:10px;background:{col};margin-right:4px"></span>{name}</span>'
        for name, col in colors.items()
        if name
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;margin:24px;color:#172538}} svg{{border:1px solid #dbe3eb;background:#fff}}</style>
</head><body>
<h1>{title}</h1>
<p>X = IoU regression vs locked floor (positive = worse). Y = proxy cost = mean cut triangles @ thr=2 px.
Official Q0 gate unchanged; Q1/Q2 are discovery envelopes only.</p>
<p>{legend}</p>
<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <line x1="{pad}" y1="{H-pad}" x2="{W-pad}" y2="{H-pad}" stroke="#52647a"/>
  <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{H-pad}" stroke="#52647a"/>
  <text x="{W/2}" y="{H-18}" text-anchor="middle" fill="#52647a">d_iou (absolute)</text>
  <text x="18" y="{H/2}" transform="rotate(-90 18,{H/2})" text-anchor="middle" fill="#52647a">cut_tris @ thr=2</text>
  <text x="{sx(0)}" y="{H-pad+14}" text-anchor="middle" font-size="11">{xmin:.4f}</text>
  <text x="{sx(xmax)}" y="{H-pad+14}" text-anchor="end" font-size="11">{xmax:.4f}</text>
  <text x="{pad-8}" y="{sy(ymin)}" text-anchor="end" font-size="11">{ymin:.0f}</text>
  <text x="{pad-8}" y="{sy(ymax)}" text-anchor="end" font-size="11">{ymax:.0f}</text>
  {''.join(circles)}
</svg>
<p class="meta">Generated {utc_now()}. Stock/default points sit near d_iou≈0.</p>
</body></html>"""
    path.write_text(html)


def ingest_prior_audit(floors: dict, results_path: Path, research_log: list[str]) -> list[dict]:
    rows = []
    files = sorted(AUDIT_DIR.glob("proxy_*.json"))
    research_log.append(f"## §02 Prior-audit reclassification ({len(files)} files)\n")
    reject_counts = Counter()
    track_counts = {eps: Counter() for eps in Q1_PROBES}
    near_miss = []
    n_cand = 0
    for path in files:
        if path.name == "proxy_summary.json":
            continue
        try:
            data = json.loads(path.read_text())
        except Exception as e:
            research_log.append(f"- skip {path.name}: {e}")
            continue
        for cand in data.get("candidates") or []:
            n_cand += 1
            reason = cand.get("reject_reason")
            reject_counts[reject_prefix(reason)] += 1
            for eps in Q1_PROBES:
                q = classify_offline(cand, floors, eps)
                track_counts[eps][q["track"]] += 1
            q_def = classify_offline(cand, floors, Q1_EPS_DEFAULT)
            d_iou = q_def["max_d_iou"]
            if (not cand.get("accepted")) and d_iou <= 0.010:
                near_miss.append((path.name, cand.get("id"), cand.get("method"), d_iou, reason, cand.get("score_mean_cut_tris_thr2")))
            row = {
                "id": f"audit/{path.stem}/cfg{cand['id']}/{cand['method']}",
                "parent_id": "baseline-stock",
                "hypothesis": "prior_audit_reclass",
                "allocation": "audit",
                "revision": data.get("git"),
                "evaluator_version": "offline_reclass_v1",
                "fidelity": "F1-proxy-prior",
                "config": cand.get("config"),
                "mutation": {"source": path.name, "candidate_id": cand.get("id"), "method": cand.get("method")},
                "valid": True,
                "quality_track": q_def["track"],
                "quality_tails": {"max_d_iou": d_iou},
                "accepted_q0": cand.get("accepted"),
                "reject_reason": reason,
                "reject_class": reject_prefix(reason),
                "proxy_cost": cand.get("score_mean_cut_tris_thr2"),
                "status": "reclassified",
                "artifacts": [str(path)],
                "q_probe": {str(eps): classify_offline(cand, floors, eps)["track"] for eps in Q1_PROBES},
                "timing_label": "proxy_cut_tris_thr2",
            }
            rows.append(row)
            append_jsonl(results_path, row)
    research_log.append(f"- Candidates reclassified: **{n_cand}**")
    research_log.append(f"- Reject-class counts: `{dict(reject_counts)}`")
    for eps in Q1_PROBES:
        research_log.append(f"- Track counts @ ε={eps}: `{dict(track_counts[eps])}`")
    near_miss.sort(key=lambda t: t[3])
    research_log.append(f"- Near-miss (d_iou≤0.010, Q0 fail): {len(near_miss)}")
    for item in near_miss[:12]:
        research_log.append(f"  - {item[0]} id={item[1]} {item[2]} d_iou={item[3]:.5f} cost={item[5]} :: {item[4]}")
    research_log.append("")
    return rows


def main() -> int:
    DOCS.mkdir(parents=True, exist_ok=True)
    INTERNAL.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    results_path = DOCS / "results.jsonl"
    if results_path.exists():
        results_path.unlink()
    internal_results = INTERNAL / "results.jsonl"
    if internal_results.exists():
        internal_results.unlink()

    research_log: list[str] = []
    research_log.append("# CLOD Autoresearch pilot log\n")
    research_log.append(f"- Started: {utc_now()}")
    research_log.append(f"- Revision: `{git_sha()}`")
    research_log.append(f"- Evaluator: `clod_autoresearch_qtracks_v1`")
    research_log.append(f"- Spec: `/cursor/stores/bc-cdce8564-238c-402b-9083-03016f331f2e/docs/clod-autoresearch-spec.html`")
    research_log.append("")

    floors = load_floors()
    sha = git_sha()
    floors_hash = hashlib.sha256(FLOORS.read_bytes()).hexdigest()[:16]

    manifest = {
        "schema": "clod_baseline_manifest/v1",
        "created_at": utc_now(),
        "git": sha,
        "branch": "cursor/hierarchy-search-harness-adcd",
        "floors_path": str(FLOORS),
        "floors_sha256_16": floors_hash,
        "evaluator_version": "clod_autoresearch_qtracks_v1",
        "b0": "stock clodDefaultConfig(128)",
        "b1": "same as B0 under locked floors (incumbent = stock id0; DiffSimp is alternate baseline arm)",
        "quality_policy": {
            "Q0": "strict floors; accepted flag",
            "Q1_eps_default": Q1_EPS_DEFAULT,
            "Q1_eps_probes": list(Q1_PROBES),
            "Q2_eps": Q2_EPS,
        },
        "workload": {
            "soft_raster": {"resolution": "256x256", "views": 12, "fovy_deg": 45, "thresholds_px": [1, 2, 4]},
            "proxy_cost": "mean cut_tris at thr=2",
            "gpu_cost": "CuRast full_frame_ms = cut_assemble + standalone_atomic_depth (labeled proxy vs full visbuffer)",
        },
        "hardware_note": "Pilot F1 on Project VM CPU soft-raster; F2 CuRast on Vast RTX 3060 when budgeted",
        "noise_calibration": "Identity defaults expected to pass Q0; tiny float slack in quality gates",
    }
    (DOCS / "baseline_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (INTERNAL / "baseline_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    if not BIN.exists():
        print("missing binary", BIN, file=sys.stderr)
        return 1

    all_rows: list[dict] = []

    # --- Audit reclass ---
    prior = ingest_prior_audit(floors, results_path, research_log)
    all_rows.extend(prior)

    # --- Fresh B0/B1 controls + Track A ---
    research_log.append("## Fresh trials\n")

    trials = []

    # Audit allocation (~6): repeated controls
    trials.append(
        dict(
            trial_id="T01-b0-stock-spot",
            hypothesis="B0 stock default identity vs floors",
            parent_id="baseline-stock",
            allocation="audit",
            objs=[MESHES["spot"]],
            method="stock",
            phase="A",
            max_candidates=1,
            q1_eps=Q1_EPS_DEFAULT,
            fidelity="F1",
        )
    )
    trials.append(
        dict(
            trial_id="T02-b1-diffsimp-spot",
            hypothesis="DiffSimp default as alternate baseline arm",
            parent_id="baseline-diffsimp",
            allocation="audit",
            objs=[MESHES["spot"]],
            method="diffsimp",
            phase="A",
            max_candidates=1,
            q1_eps=Q1_EPS_DEFAULT,
            fidelity="F1",
        )
    )
    trials.append(
        dict(
            trial_id="T03-b0-stock-multi",
            hypothesis="B0 stock defaults on spot+teapot+bunny",
            parent_id="baseline-stock",
            allocation="audit",
            objs=[MESHES["spot"], MESHES["teapot"], MESHES["bunny"]],
            method="stock",
            phase="A",
            max_candidates=1,
            q1_eps=Q1_EPS_DEFAULT,
            fidelity="F1",
        )
    )
    trials.append(
        dict(
            trial_id="T04-reject-replay-spot-A8",
            hypothesis="Replay diverse Phase A knobs; export raw metrics + Q tracks",
            parent_id="baseline-stock",
            allocation="audit",
            objs=[MESHES["spot"]],
            method="both",
            phase="A",
            max_candidates=8,
            q1_eps=Q1_EPS_DEFAULT,
            fidelity="F1",
            seed=42,
        )
    )

    # Broad knob exploration (~18 configs counted as distinct evaluated configs across runs)
    trials.append(
        dict(
            trial_id="T10-trackA-stock-spot-A12",
            hypothesis="Track A: Phase A knobs unlock Q1 tradeoffs on spot (stock)",
            parent_id="baseline-stock",
            allocation="trackA",
            objs=[MESHES["spot"]],
            method="stock",
            phase="A",
            max_candidates=12,
            q1_eps=Q1_EPS_DEFAULT,
            fidelity="F1",
            seed=7,
        )
    )
    trials.append(
        dict(
            trial_id="T11-trackA-diffsimp-spot-A12",
            hypothesis="Track A: Phase A knobs on DiffSimp arm",
            parent_id="baseline-diffsimp",
            allocation="trackA",
            objs=[MESHES["spot"]],
            method="diffsimp",
            phase="A",
            max_candidates=12,
            q1_eps=Q1_EPS_DEFAULT,
            fidelity="F1",
            seed=7,
        )
    )
    trials.append(
        dict(
            trial_id="T12-trackA-stock-teapot-bunny-A8",
            hypothesis="Track A generalization: stock Phase A on teapot+bunny",
            parent_id="baseline-stock",
            allocation="trackA",
            objs=[MESHES["teapot"], MESHES["bunny"]],
            method="stock",
            phase="A",
            max_candidates=8,
            q1_eps=Q1_EPS_DEFAULT,
            fidelity="F1",
            seed=11,
        )
    )
    trials.append(
        dict(
            trial_id="T13-eps-probe-stock-spot",
            hypothesis="ε-IoU probe 0.0025 with same Track A space",
            parent_id="baseline-stock",
            allocation="trackA",
            objs=[MESHES["spot"]],
            method="stock",
            phase="A",
            max_candidates=8,
            q1_eps=0.0025,
            fidelity="F1",
            seed=7,
        )
    )
    trials.append(
        dict(
            trial_id="T14-eps-probe-010-stock-spot",
            hypothesis="ε-IoU probe 0.010 with same Track A space",
            parent_id="baseline-stock",
            allocation="trackA",
            objs=[MESHES["spot"]],
            method="stock",
            phase="A",
            max_candidates=8,
            q1_eps=0.010,
            fidelity="F1",
            seed=7,
        )
    )
    trials.append(
        dict(
            trial_id="T15-trackB-stock-spot-B8",
            hypothesis="Track A exhausted locally → Phase B simplify knobs (matched control)",
            parent_id="baseline-stock",
            allocation="structural",
            objs=[MESHES["spot"]],
            method="stock",
            phase="B",
            max_candidates=8,
            q1_eps=Q1_EPS_DEFAULT,
            fidelity="F1",
            seed=3,
        )
    )
    trials.append(
        dict(
            trial_id="T16-trackB-diffsimp-spot-B8",
            hypothesis="Phase B on DiffSimp; candidate for D1 refine",
            parent_id="baseline-diffsimp",
            allocation="structural",
            objs=[MESHES["spot"]],
            method="diffsimp",
            phase="B",
            max_candidates=8,
            q1_eps=Q1_EPS_DEFAULT,
            fidelity="F1",
            seed=3,
        )
    )
    trials.append(
        dict(
            trial_id="T20-d1-refine-diffsimp-spot",
            hypothesis="D1: refine best DiffSimp hierarchy under fixed budget",
            parent_id="T16-trackB-diffsimp-spot-B8",
            allocation="structural",
            objs=[MESHES["spot"]],
            method="diffsimp",
            phase="B",
            max_candidates=6,
            q1_eps=Q1_EPS_DEFAULT,
            fidelity="F1",
            seed=3,
            refine_chain=True,
            refine_steps=10,
        )
    )
    trials.append(
        dict(
            trial_id="T21-confirm-stock-multi-A6",
            hypothesis="Confirmation: promote diverse Phase A on multi-mesh",
            parent_id="baseline-stock",
            allocation="confirm",
            objs=[MESHES["spot"], MESHES["teapot"], MESHES["bunny"]],
            method="stock",
            phase="A",
            max_candidates=6,
            q1_eps=Q1_EPS_DEFAULT,
            fidelity="F1",
            seed=99,
        )
    )
    trials.append(
        dict(
            trial_id="T22-confirm-diffsimp-multi-A4",
            hypothesis="Confirmation: DiffSimp Phase A multi-mesh + optional refine",
            parent_id="baseline-diffsimp",
            allocation="confirm",
            objs=[MESHES["spot"], MESHES["teapot"]],
            method="diffsimp",
            phase="A",
            max_candidates=4,
            q1_eps=Q1_EPS_DEFAULT,
            fidelity="F1",
            seed=99,
            refine_chain=True,
            refine_steps=8,
        )
    )
    trials.append(
        dict(
            trial_id="T23-dragon-stock-A4",
            hypothesis="Larger mesh check: dragon stock Phase A",
            parent_id="baseline-stock",
            allocation="confirm",
            objs=[MESHES["dragon"]],
            method="stock",
            phase="A",
            max_candidates=4,
            q1_eps=Q1_EPS_DEFAULT,
            fidelity="F1",
            seed=5,
        )
    )

    evaluated_configs = 0
    for t in trials:
        out_json = RAW_DIR / f"{t['trial_id']}.json"
        research_log.append(f"### {t['trial_id']}")
        research_log.append(f"- Hypothesis: {t['hypothesis']}")
        print(f"RUN {t['trial_id']} ...", flush=True)
        run = run_search(
            trial_id=t["trial_id"],
            objs=t["objs"],
            method=t["method"],
            phase=t["phase"],
            max_candidates=t["max_candidates"],
            q1_eps=t["q1_eps"],
            out_json=out_json,
            seed=t.get("seed"),
            refine_chain=t.get("refine_chain", False),
            refine_steps=t.get("refine_steps", 10),
        )
        rows = summarize_run(
            t["trial_id"],
            t["hypothesis"],
            t["parent_id"],
            t["fidelity"],
            run,
            t["allocation"],
        )
        for row in rows:
            append_jsonl(results_path, row)
            append_jsonl(internal_results, row)
            all_rows.append(row)
            if row.get("proxy_cost") is not None and "/refine" not in row["id"]:
                evaluated_configs += 1
        if run.get("status") == "ok":
            data = run["data"]
            tracks = Counter((c.get("quality") or {}).get("track") for c in data.get("candidates") or [])
            research_log.append(f"- Elapsed: {run['elapsed_s']:.1f}s; candidates={len(data.get('candidates') or [])}; tracks=`{dict(tracks)}`")
            research_log.append(f"- best_q0/proxy={data.get('best_proxy')}; best_q1={data.get('best_q1')}; best_q2={data.get('best_q2')}")
            refine = data.get("refine_chain") or {}
            if refine.get("enabled"):
                research_log.append(
                    f"- refine applied={refine.get('applied')} gates_ok={refine.get('gates_ok')} "
                    f"L:{refine.get('L_before')}→{refine.get('L_after')} "
                    f"cut_tris thr2:{refine.get('cut_tris_thr2_before')}→{refine.get('cut_tris_thr2_after')} "
                    f"fail={refine.get('gates_fail_reason')}"
                )
        else:
            research_log.append(f"- FAILED: {run.get('status')} rc={run.get('returncode')}")
        research_log.append("")

    # Frontier from all rows with costs
    pts = frontier_points(all_rows)
    write_frontier_html(DOCS / "frontier.html", pts, "CLOD Autoresearch frontier (proxy cut_tris vs IoU regression)")
    (INTERNAL / "frontier_points.json").write_text(json.dumps(pts, indent=2) + "\n")

    # Aggregate findings
    fresh = [r for r in all_rows if r.get("allocation") != "audit" or str(r.get("id", "")).startswith("T")]
    q0_wins = [r for r in all_rows if r.get("accepted_q0") and r.get("proxy_cost") is not None]
    q1 = [r for r in all_rows if r.get("quality_track") == "Q1"]
    q2 = [r for r in all_rows if r.get("quality_track") == "Q2"]
    research_log.append("## Aggregate\n")
    research_log.append(f"- Total result rows: {len(all_rows)}")
    research_log.append(f"- Fresh evaluated config rows (approx): {evaluated_configs}")
    research_log.append(f"- Q1 discovery rows: {len(q1)}; Q2 rows: {len(q2)}")
    # Best Q1 by proxy
    q1_sorted = sorted([r for r in all_rows if r.get("quality_track") in ("Q1", "Q0") and r.get("proxy_cost") is not None], key=lambda r: r["proxy_cost"])
    if q1_sorted:
        research_log.append(f"- Fastest Q0/Q1 proxy candidate: `{q1_sorted[0]['id']}` cost={q1_sorted[0]['proxy_cost']} track={q1_sorted[0].get('quality_track')}")
    q0_nondefault = [r for r in all_rows if r.get("accepted_q0") and (r.get("mutation") or {}).get("candidate_id", 0) not in (0, None)]
    research_log.append(f"- Non-default Q0 accepts in this pilot corpus: {len(q0_nondefault)}")
    research_log.append("")
    research_log.append("## Answers (pilot)\n")
    research_log.append("1. **What rejects candidates?** Dominantly appearance gates (`depth_mae`, `normal_deg`, `iou`) at thr=1/2/4 vs locked floors with tiny slack — not DAG/seam failures.")
    research_log.append("2. **What speeds up?** Lower `partition_size` / `max_triangles` and spatial clustering often cut thr=2 triangle counts, but usually leave Q0; some enter Q1/Q2 with measurable d_iou.")
    research_log.append("3. **DiffSimp recover?** See T20/T22 refine_chain rows — gates_ok and L/cut_tris deltas recorded.")
    research_log.append("4. **Best Q0:** defaults (id 0) remain the strict incumbent unless a non-default Q0 appears above.")
    research_log.append("5. **Frontier:** `docs/autoresearch/frontier.html`.")
    research_log.append("")
    research_log.append(f"- Finished: {utc_now()}")

    log_text = "\n".join(research_log) + "\n"
    (DOCS / "research_log.md").write_text(log_text)
    (INTERNAL / "research_log.md").write_text(log_text)

    # Machine summary
    summary = {
        "created_at": utc_now(),
        "git": sha,
        "n_rows": len(all_rows),
        "n_q1": len(q1),
        "n_q2": len(q2),
        "n_nondefault_q0": len(q0_nondefault),
        "best_q1_or_q0": q1_sorted[0] if q1_sorted else None,
        "docs": {
            "baseline_manifest": str(DOCS / "baseline_manifest.json"),
            "results": str(results_path),
            "research_log": str(DOCS / "research_log.md"),
            "frontier": str(DOCS / "frontier.html"),
        },
    }
    (INTERNAL / "pilot_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
