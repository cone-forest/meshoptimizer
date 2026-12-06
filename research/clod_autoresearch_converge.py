#!/usr/bin/env python3
"""CLOD Autoresearch converge round — recover Q0 from fast Q1/Q2 Track C parents.

Lowers intermediate discovery slack as needed, but only promotes candidates that
pass hard Q0 and beat stock full-frame (proxy first; F2 CuRast when available).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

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
    append_jsonl,
    frontier_points,
    git_sha,
    summarize_run,
    utc_now,
    write_frontier_html,
)
from clod_autoresearch_round2 import enrich_rows, run_search  # noqa: E402

EVAL_V = "clod_autoresearch_qtracks_v3_converge"


def append_log(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def pick_q0_faster(rows: list[dict], stock_cost: float) -> list[dict]:
    out = []
    for r in rows:
        if not r.get("accepted_q0"):
            continue
        cost = r.get("proxy_cost")
        if cost is None:
            continue
        # Non-default: either cheaper than stock arm default, or marked non-id0
        cid = (r.get("mutation") or {}).get("candidate_id")
        if cid == 0:
            continue
        if cost < stock_cost - 0.5:
            out.append(r)
    out.sort(key=lambda x: x.get("proxy_cost") or 1e18)
    return out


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

    log: list[str] = [
        "",
        "---",
        "",
        "# Converge round (Q0 recovery)",
        f"- Started: {utc_now()}",
        f"- Revision: `{git_sha()}`",
        f"- Evaluator: `{EVAL_V}`",
        "- Agenda: recover hard Q0 from fastest Track C / Q1–Q2 parents via error recalibration,",
        "  simplify schedules, local repair neighborhood, multi-pass/gentler DiffSimp refine;",
        "  accept only Q0 + faster-than-stock proxy (then F2).",
        "",
        "## Fresh converge trials",
        "",
    ]

    all_rows: list[dict] = []
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                all_rows.append(json.loads(line))

    # Intermediate discovery slack can be high; shipping gate remains Q0.
    disc_slack = 8.0

    trials: list[dict] = [
        # 1) Track F: error recalibration on fixed Track C / near-miss parents
        dict(
            trial_id="CV-T80-trackF-stock-spot",
            hypothesis="Track F: conservative error merge on Track C / near-miss stock parents recovers Q0 without blowing cut_tris",
            parent_id="R2-T40-trackC-stock-spot",
            allocation="recover_F",
            objs=[MESHES["spot"]],
            method="stock",
            phase="F",
            max_candidates=24,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=disc_slack,
            q1_normal_slack_mult=disc_slack,
            fidelity="F1",
            seed=80,
        ),
        dict(
            trial_id="CV-T81-trackF-diffsimp-spot",
            hypothesis="Track F DiffSimp: error recalibration on Track C Q1/Q2 parents",
            parent_id="R2-T41-trackC-diffsimp-spot",
            allocation="recover_F",
            objs=[MESHES["spot"]],
            method="diffsimp",
            phase="F",
            max_candidates=20,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=disc_slack,
            q1_normal_slack_mult=disc_slack,
            fidelity="F1",
            seed=81,
        ),
        # 2) Track R: recovery neighborhood (structure + simplify/error + mild partition)
        dict(
            trial_id="CV-T82-trackR-stock-spot",
            hypothesis="Track R: recovery neighborhood around stock Track C / near-miss parents",
            parent_id="R2-T40-trackC-stock-spot",
            allocation="recover_R",
            objs=[MESHES["spot"]],
            method="stock",
            phase="R",
            max_candidates=28,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=disc_slack,
            q1_normal_slack_mult=disc_slack,
            fidelity="F1",
            seed=82,
        ),
        dict(
            trial_id="CV-T83-trackR-diffsimp-spot",
            hypothesis="Track R DiffSimp: recovery neighborhood around Track C speed parents",
            parent_id="R2-T41-trackC-diffsimp-spot",
            allocation="recover_R",
            objs=[MESHES["spot"]],
            method="diffsimp",
            phase="R",
            max_candidates=24,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=disc_slack,
            q1_normal_slack_mult=disc_slack,
            fidelity="F1",
            seed=83,
        ),
        # 3) Track CB: clustering × simplify/error (matched-budget axis via simplify_ratio)
        dict(
            trial_id="CV-T84-trackCB-stock-spot",
            hypothesis="Track CB: clustering parents × simplify/error schedules for Q0 recovery",
            parent_id="R2-T40-trackC-stock-spot",
            allocation="recover_CB",
            objs=[MESHES["spot"]],
            method="stock",
            phase="CB",
            max_candidates=28,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=disc_slack,
            q1_normal_slack_mult=disc_slack,
            fidelity="F1",
            seed=84,
        ),
        dict(
            trial_id="CV-T85-trackCB-diffsimp-spot",
            hypothesis="Track CB DiffSimp: clustering × simplify recovery",
            parent_id="R2-T41-trackC-diffsimp-spot",
            allocation="recover_CB",
            objs=[MESHES["spot"]],
            method="diffsimp",
            phase="CB",
            max_candidates=20,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=disc_slack,
            q1_normal_slack_mult=disc_slack,
            fidelity="F1",
            seed=85,
        ),
    ]

    # 4) DiffSimp refine schedule variants on Track C / R parents (do not stop at one DiffSimp fail)
    for steps, passes, lr, tid, hyp in [
        (3, 1, 0.35, "CV-T90-refine-gentle-q1-trackC", "Gentler DiffSimp refine (3 steps, lr×0.35) on Track C Q1 parent"),
        (5, 2, 0.5, "CV-T91-refine-multipass-q1-trackC", "Multi-pass DiffSimp refine (5×2, lr×0.5) on Track C Q1"),
        (8, 1, 0.25, "CV-T92-refine-tiny-lr-q2-trackC", "Tiny-LR DiffSimp refine on Track C Q2 speed frontier"),
        (4, 3, 0.4, "CV-T93-refine-alt-schedule-q1-trackR", "Alternating-budget refine schedule on Track R/C Q1 (4×3, lr×0.4)"),
    ]:
        trials.append(
            dict(
                trial_id=tid,
                hypothesis=hyp,
                parent_id="R2-T41-trackC-diffsimp-spot",
                allocation="recover_refine",
                objs=[MESHES["spot"]],
                method="diffsimp",
                phase="C",
                max_candidates=8,
                q1_eps=Q1_EPS_DEFAULT,
                q1_depth_slack_mult=disc_slack,
                q1_normal_slack_mult=disc_slack,
                fidelity="F1",
                seed=21,
                refine_chain=True,
                refine_steps=steps,
                refine_passes=passes,
                refine_lr_scale=lr,
                refine_on="q1" if "q1" in tid else "q2",
            )
        )

    # 5) Multi-mesh confirmation if we find promising recovery configs — always run a stock F/R multi check
    trials.append(
        dict(
            trial_id="CV-T95-trackF-stock-multi",
            hypothesis="Track F stock error-recalib generalization on spot+teapot",
            parent_id="CV-T80-trackF-stock-spot",
            allocation="recover_confirm",
            objs=[MESHES["spot"], MESHES["teapot"]],
            method="stock",
            phase="F",
            max_candidates=12,
            q1_eps=Q1_EPS_DEFAULT,
            q1_depth_slack_mult=disc_slack,
            q1_normal_slack_mult=disc_slack,
            fidelity="F1",
            seed=95,
        )
    )

    summary_trials = []
    new_rows: list[dict] = []

    for t in trials:
        out_json = RAW_DIR / f"{t['trial_id']}.json"
        print(f"== {t['trial_id']}", flush=True)
        if t.get("refine_chain"):
            cmd = [
                str(BIN),
                "--obj",
                ",".join(str(p) for p in t["objs"]),
                "--method",
                t["method"],
                "--phase",
                t["phase"],
                "--floors-json",
                str(FLOORS),
                "--out-json",
                str(out_json),
                "--max-candidates",
                str(t["max_candidates"]),
                "--q1-eps",
                str(t["q1_eps"]),
                "--q2-eps",
                str(Q2_EPS),
                "--q1-depth-slack-mult",
                str(t.get("q1_depth_slack_mult", 1.0)),
                "--q1-normal-slack-mult",
                str(t.get("q1_normal_slack_mult", 1.0)),
                "--seed",
                str(t.get("seed", 0)),
                "--refine-chain",
                "--refine-steps",
                str(t.get("refine_steps", 10)),
                "--refine-passes",
                str(t.get("refine_passes", 1)),
                "--refine-lr-scale",
                str(t.get("refine_lr_scale", 1.0)),
                "--refine-on",
                t.get("refine_on", "q1"),
            ]
            out_json.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
            elapsed = time.time() - t0
            out_json.with_suffix(".log").write_text(proc.stdout + "\n" + proc.stderr)
            if proc.returncode == 0:
                run = {
                    "id": t["trial_id"],
                    "status": "ok",
                    "elapsed_s": elapsed,
                    "command": " ".join(cmd),
                    "artifact": str(out_json),
                    "data": json.loads(out_json.read_text()),
                }
            else:
                run = {
                    "id": t["trial_id"],
                    "status": "build_or_run_failure",
                    "returncode": proc.returncode,
                    "elapsed_s": elapsed,
                    "command": " ".join(cmd),
                    "stderr_tail": (proc.stderr or "")[-2000:],
                }
        else:
            run = run_search(
                trial_id=t["trial_id"],
                objs=t["objs"],
                method=t["method"],
                phase=t["phase"],
                max_candidates=t["max_candidates"],
                q1_eps=t["q1_eps"],
                out_json=out_json,
                seed=t.get("seed"),
                refine_chain=False,
                q1_depth_slack_mult=t.get("q1_depth_slack_mult", 1.0),
                q1_normal_slack_mult=t.get("q1_normal_slack_mult", 1.0),
            )

        rows = summarize_run(
            t["trial_id"],
            t["hypothesis"],
            t["parent_id"],
            t["fidelity"],
            run,
            t["allocation"],
        )
        enrich_rows(rows, {**t, "phase": t["phase"]})
        for row in rows:
            row["round"] = 3
            row["evaluator_version"] = EVAL_V
            if t.get("refine_passes"):
                row["refine_passes"] = t["refine_passes"]
            if t.get("refine_lr_scale"):
                row["refine_lr_scale"] = t["refine_lr_scale"]
            append_jsonl(results_path, row)
            append_jsonl(internal_results, row)
            new_rows.append(row)
            all_rows.append(row)

        s = {
            "id": t["trial_id"],
            "status": run.get("status"),
            "elapsed_s": run.get("elapsed_s"),
            "hypothesis": t["hypothesis"],
        }
        if run.get("status") == "ok":
            data = run["data"]
            tracks = Counter(c.get("quality", {}).get("track") for c in data.get("candidates") or [])
            s["tracks"] = dict(tracks)
            s["best_q0"] = data.get("best_proxy") or data.get("best_q0")
            s["best_q1"] = data.get("best_q1")
            s["best_q2"] = data.get("best_q2")
            rc = data.get("refine_chain") or {}
            if rc.get("enabled"):
                s["refine"] = {
                    "applied": rc.get("applied"),
                    "gates_ok": rc.get("gates_ok"),
                    "L": [rc.get("L_before"), rc.get("L_after")],
                    "cut_tris_thr2": [rc.get("cut_tris_thr2_before"), rc.get("cut_tris_thr2_after")],
                    "fail": rc.get("gates_fail_reason"),
                    "steps": rc.get("steps"),
                    "passes": rc.get("passes"),
                    "lr_scale": rc.get("lr_scale"),
                }
            log.append(f"### {t['trial_id']}")
            log.append(f"- Hypothesis: {t['hypothesis']}")
            log.append(
                f"- phase={t['phase']} method={t['method']} slack_depth×={t.get('q1_depth_slack_mult')} "
                f"slack_normal×={t.get('q1_normal_slack_mult')}"
            )
            log.append(
                f"- Elapsed: {run.get('elapsed_s', 0):.1f}s; candidates={len(data.get('candidates') or [])}; "
                f"tracks=`{dict(tracks)}`"
            )
            log.append(f"- best_q0/proxy={s.get('best_q0')}; best_q1={s.get('best_q1')}; best_q2={s.get('best_q2')}")
            if "refine" in s:
                r = s["refine"]
                log.append(
                    f"- refine applied={r['applied']} gates_ok={r['gates_ok']} "
                    f"L:{r['L'][0]}→{r['L'][1]} cut_tris thr2:{r['cut_tris_thr2'][0]}→{r['cut_tris_thr2'][1]} "
                    f"fail={r['fail']} steps={r['steps']} passes={r['passes']} lr={r['lr_scale']}"
                )
            log.append("")
        else:
            log.append(f"### {t['trial_id']}")
            log.append(f"- FAILED status={run.get('status')} rc={run.get('returncode')}")
            log.append(f"- stderr: {(run.get('stderr_tail') or '')[:500]}")
            log.append("")
        summary_trials.append(s)

    # Analyze new rows for Q0 wins vs stock/diffsimp defaults
    stock_default = 5152.0
    diff_default = 4256.0
    q0_stock = pick_q0_faster([r for r in new_rows if "/stock" in r.get("id", "")], stock_default)
    q0_diff = pick_q0_faster([r for r in new_rows if "/diffsimp" in r.get("id", "")], diff_default)

    log.append("## Converge aggregate")
    log.append("")
    log.append(f"- New result rows: {len(new_rows)}")
    log.append(f"- Q0 non-default faster than stock default (spot proxy): {len(q0_stock)}")
    for r in q0_stock[:8]:
        log.append(f"  - `{r['id']}` cost={r.get('proxy_cost')} cfg={r.get('config')}")
    log.append(f"- Q0 non-default faster than DiffSimp default (spot proxy): {len(q0_diff)}")
    for r in q0_diff[:8]:
        log.append(f"  - `{r['id']}` cost={r.get('proxy_cost')} cfg={r.get('config')}")
    log.append(f"- Finished CPU phase: {utc_now()}")
    log.append("")

    append_log(research_log_path, log)
    append_log(INTERNAL / "research_log.md", log)

    pts = frontier_points(all_rows)
    (INTERNAL / "frontier_points.json").write_text(json.dumps(pts, indent=2) + "\n")
    write_frontier_html(
        DOCS / "frontier.html",
        pts,
        "CLOD Autoresearch frontier (converge: Q0 recovery + speed)",
    )

    summary = {
        "started": summary_trials[0]["id"] if summary_trials else None,
        "evaluator": EVAL_V,
        "revision": git_sha(),
        "trials": summary_trials,
        "q0_faster_stock": [
            {"id": r["id"], "proxy_cost": r.get("proxy_cost"), "config": r.get("config")} for r in q0_stock[:20]
        ],
        "q0_faster_diffsimp": [
            {"id": r["id"], "proxy_cost": r.get("proxy_cost"), "config": r.get("config")} for r in q0_diff[:20]
        ],
        "finished": utc_now(),
    }
    (INTERNAL / "converge_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"q0_stock": len(q0_stock), "q0_diff": len(q0_diff), "trials": len(summary_trials)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
