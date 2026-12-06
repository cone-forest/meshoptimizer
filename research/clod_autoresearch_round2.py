#!/usr/bin/env python3
"""CLOD Autoresearch round two — depth/normal slack axes, Tracks C/D/G, F2 export.

Appends to Project-store docs/autoresearch/ (does not wipe pilot rows).
Official Q0 gate unchanged; Q1 discovery uses --q1-*-slack-mult ∈ {1,2,4}.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# Reuse pilot helpers where possible
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research"))
from clod_autoresearch_pilot import (  # noqa: E402
    BIN,
    DOCS,
    FLOORS,
    INTERNAL,
    MESHES,
    Q1_EPS_DEFAULT,
    Q2_EPS,
    RAW_DIR,
    STORE,
    append_jsonl,
    frontier_points,
    git_sha,
    load_floors,
    summarize_run,
    utc_now,
    write_frontier_html,
)

EVAL_V = "clod_autoresearch_qtracks_v2"
SLACK_MULTS = (1.0, 2.0, 4.0)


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
    refine_on: str = "q0",
    export_cut_dir: Path | None = None,
    q1_depth_slack_mult: float = 1.0,
    q1_normal_slack_mult: float = 1.0,
    timings_json: Path | None = None,
    knobs_json: Path | None = None,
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
        "--q1-depth-slack-mult",
        str(q1_depth_slack_mult),
        "--q1-normal-slack-mult",
        str(q1_normal_slack_mult),
    ]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if refine_chain:
        cmd += ["--refine-chain", "--refine-steps", str(refine_steps), "--refine-on", refine_on]
    if export_cut_dir is not None:
        export_cut_dir.mkdir(parents=True, exist_ok=True)
        cmd += ["--export-cut-dir", str(export_cut_dir)]
    if timings_json is not None:
        cmd += ["--timings-json", str(timings_json), "--alpha", "1.0", "--beta", "0.0"]
    if knobs_json is not None:
        cmd += ["--knobs-json", str(knobs_json)]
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
            "stderr_tail": (proc.stderr or "")[-2000:],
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


def enrich_rows(rows: list[dict], trial: dict) -> list[dict]:
    for row in rows:
        row["round"] = 2
        row["evaluator_version"] = EVAL_V
        row["q1_depth_slack_mult"] = trial.get("q1_depth_slack_mult", 1.0)
        row["q1_normal_slack_mult"] = trial.get("q1_normal_slack_mult", 1.0)
        row["structural_track"] = trial.get("phase")
    return rows


def calibrate_slack_from_run(data: dict) -> dict:
    """For IoU-ok Q1ε candidates, summarize depth/normal mults needed."""
    need_d, need_n = [], []
    q1_counts = {"1x": 0, "2x": 0, "4x": 0, "iou_ok": 0, "total": 0}
    for cand in data.get("candidates") or []:
        q = cand.get("quality") or {}
        if not q.get("hard_valid", True):
            continue
        q1_counts["total"] += 1
        if q.get("max_d_iou", 1.0) <= Q1_EPS_DEFAULT + 1e-12:
            q1_counts["iou_ok"] += 1
            need_d.append(float(q.get("max_depth_slack_mult_needed") or 0.0))
            need_n.append(float(q.get("max_normal_slack_mult_needed") or 0.0))
            if q.get("q1_at_1x"):
                q1_counts["1x"] += 1
            if q.get("q1_at_2x"):
                q1_counts["2x"] += 1
            if q.get("q1_at_4x"):
                q1_counts["4x"] += 1
    def pct(xs, p):
        if not xs:
            return None
        xs = sorted(xs)
        if len(xs) == 1:
            return xs[0]
        idx = p * (len(xs) - 1)
        lo = int(idx)
        hi = min(lo + 1, len(xs) - 1)
        frac = idx - lo
        return xs[lo] * (1 - frac) + xs[hi] * frac

    proposal = None
    # Floor-relative mult: if 4× still empty among IoU-ok non-defaults, propose evidence-based next axis.
    if q1_counts["iou_ok"] > 1 and q1_counts["4x"] <= 1:  # only default / empty band
        import math

        d95 = pct(need_d, 0.95) or 0.0
        n95 = pct(need_n, 0.95) or 0.0

        def next_axis(x: float) -> float:
            if x <= 1.0:
                return 1.0
            if x <= 2.0:
                return 2.0
            if x <= 4.0:
                return 4.0
            return float(2 ** math.ceil(math.log2(max(x, 1.0))))

        proposal = {
            "reason": "4× floor-relative slack still leaves Q1 empty for IoU-ok non-defaults",
            "depth_p95_floor_mult_needed": d95,
            "normal_p95_floor_mult_needed": n95,
            "suggested_depth_mult": next_axis(d95),
            "suggested_normal_mult": next_axis(n95),
            "note": "Proposal only; Q0 unchanged. Do not silently raise production floors.",
        }
    return {
        "q1_band_counts": q1_counts,
        "depth_mult_needed": {"p50": pct(need_d, 0.5), "p95": pct(need_d, 0.95), "max": max(need_d) if need_d else None},
        "normal_mult_needed": {"p50": pct(need_n, 0.5), "p95": pct(need_n, 0.95), "max": max(need_n) if need_n else None},
        "calibration_proposal": proposal,
    }


def main() -> int:
    DOCS.mkdir(parents=True, exist_ok=True)
    INTERNAL.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    results_path = DOCS / "results.jsonl"
    internal_results = INTERNAL / "results.jsonl"
    research_log_path = DOCS / "research_log.md"

    if not BIN.exists():
        print("missing binary", BIN, file=sys.stderr)
        return 1

    log_lines: list[str] = []
    log_lines.append("\n---\n")
    log_lines.append("# Round two\n")
    log_lines.append(f"- Started: {utc_now()}")
    log_lines.append(f"- Revision: `{git_sha()}`")
    log_lines.append(f"- Evaluator: `{EVAL_V}`")
    log_lines.append("- Agenda: depth/normal slack 1×/2×/4×; Tracks C/D/G; F2 multi-mesh export prep")
    log_lines.append("")

    floors = load_floors()
    all_rows: list[dict] = []
    # Keep prior rows for frontier rebuild
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                all_rows.append(json.loads(line))

    trials: list[dict] = []

    # --- 1) Slack-axis probe on Track A space (spot stock+diffsimp) ---
    for mult in SLACK_MULTS:
        mtag = str(int(mult)) if mult == int(mult) else str(mult)
        trials.append(
            dict(
                trial_id=f"R2-T30-slack{mtag}x-stock-spot-A10",
                hypothesis=f"Depth/normal slack {mtag}× creates a real Q1 parent set (stock Track A)",
                parent_id="baseline-stock",
                allocation="slack_axis",
                objs=[MESHES["spot"]],
                method="stock",
                phase="A",
                max_candidates=10,
                q1_eps=Q1_EPS_DEFAULT,
                q1_depth_slack_mult=mult,
                q1_normal_slack_mult=mult,
                fidelity="F1",
                seed=7,
            )
        )
        trials.append(
            dict(
                trial_id=f"R2-T31-slack{mtag}x-diffsimp-spot-A8",
                hypothesis=f"Depth/normal slack {mtag}× on DiffSimp Track A (Q1 parents for D1)",
                parent_id="baseline-diffsimp",
                allocation="slack_axis",
                objs=[MESHES["spot"]],
                method="diffsimp",
                phase="A",
                max_candidates=8,
                q1_eps=Q1_EPS_DEFAULT,
                q1_depth_slack_mult=mult,
                q1_normal_slack_mult=mult,
                fidelity="F1",
                seed=7,
            )
        )

    # Multi-mesh confirmation at 4× (expected densest Q1 band)
    trials.append(
        dict(
            trial_id="R2-T32-slack4x-stock-multi-A6",
            hypothesis="Q1 parents at 4× slack generalize across spot+teapot+bunny",
            parent_id="baseline-stock",
            allocation="slack_axis",
            objs=[MESHES["spot"], MESHES["teapot"], MESHES["bunny"]],
            method="stock",
            phase="A",
            max_candidates=6,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=4.0,
            q1_normal_slack_mult=4.0,
            fidelity="F1",
            seed=99,
        )
    )

    # --- 2) Structural Tracks C / D / G (matched controls vs stock knobs) ---
    # Prefer operating at 4× so Q1 parents exist for ranking; also record q1_at_1x/2x/4x.
    for phase, tid, hyp, method, n, seed in [
        ("C", "R2-T40-trackC-stock-spot", "Track C: alt clustering vs stock partition defaults", "stock", 12, 21),
        ("C", "R2-T41-trackC-diffsimp-spot", "Track C DiffSimp arm (matched clustering control)", "diffsimp", 10, 21),
        ("D", "R2-T42-trackD-stock-spot", "Track D: group partitioning vs stock cluster defaults", "stock", 12, 22),
        ("D", "R2-T43-trackD-diffsimp-spot", "Track D DiffSimp partitioning", "diffsimp", 10, 22),
        ("G", "R2-T44-trackG-stock-spot", "Track G: local one-knob hierarchy repair around defaults", "stock", 16, 23),
        ("G", "R2-T45-trackG-diffsimp-spot", "Track G DiffSimp local repair parents for D1", "diffsimp", 14, 23),
    ]:
        trials.append(
            dict(
                trial_id=tid,
                hypothesis=hyp,
                parent_id="baseline-diffsimp" if method == "diffsimp" else "baseline-stock",
                allocation=f"track{phase}",
                objs=[MESHES["spot"]],
                method=method,
                phase=phase,
                max_candidates=n,
                q1_eps=Q1_EPS_DEFAULT,
                q1_depth_slack_mult=4.0,
                q1_normal_slack_mult=4.0,
                fidelity="F1",
                seed=seed,
            )
        )

    # Matched Track A control at same slack so C/D/G are comparable
    trials.append(
        dict(
            trial_id="R2-T46-controlA-stock-spot-slack4x",
            hypothesis="Matched Track A control at 4× slack (budget-matched vs C/D/G)",
            parent_id="baseline-stock",
            allocation="trackA_control",
            objs=[MESHES["spot"]],
            method="stock",
            phase="A",
            max_candidates=12,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=4.0,
            q1_normal_slack_mult=4.0,
            fidelity="F1",
            seed=21,
        )
    )

    # D1: alternating discrete–continuous — refine on best Q1 (then Q2 fallback) DiffSimp parents
    trials.append(
        dict(
            trial_id="R2-T50-d1-refine-q1-trackG-diffsimp",
            hypothesis="D1: DiffSimp refine on best Q1 parent from Track G (4× slack)",
            parent_id="R2-T45-trackG-diffsimp-spot",
            allocation="d1_refine",
            objs=[MESHES["spot"]],
            method="diffsimp",
            phase="G",
            max_candidates=10,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=4.0,
            q1_normal_slack_mult=4.0,
            fidelity="F1",
            seed=23,
            refine_chain=True,
            refine_steps=10,
            refine_on="q1",
        )
    )
    trials.append(
        dict(
            trial_id="R2-T51-d1-refine-q2-trackC-diffsimp",
            hypothesis="D1: DiffSimp refine on best Q2 parent from Track C (speed frontier)",
            parent_id="R2-T41-trackC-diffsimp-spot",
            allocation="d1_refine",
            objs=[MESHES["spot"]],
            method="diffsimp",
            phase="C",
            max_candidates=8,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=4.0,
            q1_normal_slack_mult=4.0,
            fidelity="F1",
            seed=21,
            refine_chain=True,
            refine_steps=10,
            refine_on="q2",
        )
    )
    trials.append(
        dict(
            trial_id="R2-T52-d1-refine-q1-trackD-diffsimp",
            hypothesis="D1: DiffSimp refine on best Q1 Track D partitioning parent",
            parent_id="R2-T43-trackD-diffsimp-spot",
            allocation="d1_refine",
            objs=[MESHES["spot"]],
            method="diffsimp",
            phase="D",
            max_candidates=8,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=4.0,
            q1_normal_slack_mult=4.0,
            fidelity="F1",
            seed=22,
            refine_chain=True,
            refine_steps=10,
            refine_on="q1",
        )
    )

    # Confirmation / multi-mesh structural
    trials.append(
        dict(
            trial_id="R2-T55-trackD-stock-multi",
            hypothesis="Track D partitioning on spot+teapot (generalization)",
            parent_id="baseline-stock",
            allocation="confirm",
            objs=[MESHES["spot"], MESHES["teapot"]],
            method="stock",
            phase="D",
            max_candidates=6,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=4.0,
            q1_normal_slack_mult=4.0,
            fidelity="F1",
            seed=31,
        )
    )

    # F2 export: stock+diffsimp defaults + diverse frontier parents across 3 meshes
    export_dir = INTERNAL / "cuts_r2_f2_multi"
    trials.append(
        dict(
            trial_id="R2-T60-export-f2-multi-stock",
            hypothesis="F2 cut export: stock Phase A multi-mesh for CuRast oracle",
            parent_id="baseline-stock",
            allocation="f2_export",
            objs=[MESHES["spot"], MESHES["teapot"], MESHES["bunny"]],
            method="stock",
            phase="A",
            max_candidates=4,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=4.0,
            q1_normal_slack_mult=4.0,
            fidelity="F1-export",
            seed=5,
            export_cut_dir=export_dir / "stock",
        )
    )
    trials.append(
        dict(
            trial_id="R2-T61-export-f2-multi-diffsimp",
            hypothesis="F2 cut export: DiffSimp Phase A/C parents multi-mesh",
            parent_id="baseline-diffsimp",
            allocation="f2_export",
            objs=[MESHES["spot"], MESHES["teapot"], MESHES["bunny"]],
            method="diffsimp",
            phase="C",
            max_candidates=4,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=4.0,
            q1_normal_slack_mult=4.0,
            fidelity="F1-export",
            seed=5,
            export_cut_dir=export_dir / "diffsimp",
        )
    )

    log_lines.append("## Fresh round-two trials\n")
    calibrations = []
    new_rows: list[dict] = []

    for t in trials:
        out_json = RAW_DIR / f"{t['trial_id']}.json"
        log_lines.append(f"### {t['trial_id']}")
        log_lines.append(f"- Hypothesis: {t['hypothesis']}")
        log_lines.append(
            f"- phase={t['phase']} method={t['method']} slack_depth×={t['q1_depth_slack_mult']} "
            f"slack_normal×={t['q1_normal_slack_mult']}"
        )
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
            refine_on=t.get("refine_on", "q0"),
            export_cut_dir=t.get("export_cut_dir"),
            q1_depth_slack_mult=t["q1_depth_slack_mult"],
            q1_normal_slack_mult=t["q1_normal_slack_mult"],
        )
        rows = enrich_rows(
            summarize_run(t["trial_id"], t["hypothesis"], t["parent_id"], t["fidelity"], run, t["allocation"]),
            t,
        )
        for row in rows:
            append_jsonl(results_path, row)
            append_jsonl(internal_results, row)
            all_rows.append(row)
            new_rows.append(row)
        if run.get("status") == "ok":
            data = run["data"]
            tracks = Counter((c.get("quality") or {}).get("track") for c in data.get("candidates") or [])
            q1_1 = sum(1 for c in data.get("candidates") or [] if (c.get("quality") or {}).get("q1_at_1x"))
            q1_2 = sum(1 for c in data.get("candidates") or [] if (c.get("quality") or {}).get("q1_at_2x"))
            q1_4 = sum(1 for c in data.get("candidates") or [] if (c.get("quality") or {}).get("q1_at_4x"))
            log_lines.append(
                f"- Elapsed: {run['elapsed_s']:.1f}s; candidates={len(data.get('candidates') or [])}; "
                f"tracks=`{dict(tracks)}`; q1_at_1x/2x/4x={q1_1}/{q1_2}/{q1_4}"
            )
            log_lines.append(
                f"- best_q0/proxy={data.get('best_proxy')}; best_q1={data.get('best_q1')}; best_q2={data.get('best_q2')}"
            )
            cal = calibrate_slack_from_run(data)
            calibrations.append({"trial": t["trial_id"], **cal})
            if cal.get("calibration_proposal"):
                log_lines.append(f"- Calibration proposal: `{cal['calibration_proposal']}`")
            refine = data.get("refine_chain") or {}
            if refine.get("enabled"):
                log_lines.append(
                    f"- refine applied={refine.get('applied')} gates_ok={refine.get('gates_ok')} "
                    f"L:{refine.get('L_before')}→{refine.get('L_after')} "
                    f"cut_tris thr2:{refine.get('cut_tris_thr2_before')}→{refine.get('cut_tris_thr2_after')} "
                    f"fail={refine.get('gates_fail_reason')}"
                )
        else:
            log_lines.append(f"- FAILED: {run.get('status')} rc={run.get('returncode')} {run.get('stderr_tail','')[:400]}")
        log_lines.append("")

    # Frontier rebuild (all rows including pilot)
    pts = frontier_points(all_rows)
    write_frontier_html(DOCS / "frontier.html", pts, "CLOD Autoresearch frontier (pilot + round two)")
    (INTERNAL / "frontier_points.json").write_text(json.dumps(pts, indent=2) + "\n")
    (INTERNAL / "round2_calibrations.json").write_text(json.dumps(calibrations, indent=2) + "\n")

    r2 = [r for r in new_rows if r.get("proxy_cost") is not None and "/refine" not in str(r.get("id"))]
    q1 = [r for r in new_rows if r.get("quality_track") == "Q1"]
    q2 = [r for r in new_rows if r.get("quality_track") == "Q2"]
    q0_nd = [
        r
        for r in new_rows
        if r.get("accepted_q0") and (r.get("mutation") or {}).get("candidate_id", 0) not in (0, None)
    ]

    log_lines.append("## Round-two aggregate\n")
    log_lines.append(f"- New result rows: {len(new_rows)} (configs with proxy≈{len(r2)})")
    log_lines.append(f"- New Q1 discovery rows: {len(q1)}; Q2 rows: {len(q2)}")
    log_lines.append(f"- Non-default Q0 accepts this round: {len(q0_nd)}")
    if q1:
        best = min(q1, key=lambda r: r["proxy_cost"])
        log_lines.append(f"- Fastest new Q1 proxy: `{best['id']}` cost={best['proxy_cost']}")
    log_lines.append(f"- F2 export dir: `{export_dir}`")
    log_lines.append(f"- Finished CPU phase: {utc_now()}")
    log_lines.append("")

    # Append research log (preserve pilot content)
    prev = research_log_path.read_text() if research_log_path.exists() else ""
    # Strip trailing finished marker duplication by appending after
    addition = "\n".join(log_lines) + "\n"
    research_log_path.write_text(prev.rstrip() + "\n" + addition)
    (INTERNAL / "research_log.md").write_text(research_log_path.read_text())

    summary = {
        "created_at": utc_now(),
        "git": git_sha(),
        "evaluator_version": EVAL_V,
        "n_new_rows": len(new_rows),
        "n_q1": len(q1),
        "n_q2": len(q2),
        "n_nondefault_q0": len(q0_nd),
        "export_dir": str(export_dir),
        "calibrations": calibrations,
    }
    (INTERNAL / "round2_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k != "calibrations"}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
