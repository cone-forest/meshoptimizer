# SPDX-License-Identifier: MIT
"""End-to-end nvdiffrast optimization benchmarks for DiffSimp and clusterlod CLOD."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diffsimp_torch as dst
import nvdiffrast_loss as nvl


def build_ref_and_cams(
    glctx: dr.RasterizeCudaContext,
    pos_np: np.ndarray,
    tri_np: np.ndarray,
    n_train_views: int = 20,
    res: int = 256,
    device: torch.device = torch.device("cuda"),
):
    center, radius = nvl.mesh_bounds(pos_np)
    train_dirs = nvl.fibonacci_sphere_dirs(n_train_views)
    eval_dirs = nvl.icosahedron_dirs()

    _, mvp_tr, vm_tr, _, _ = nvl.build_cameras(train_dirs, center, radius, device=device)
    eyes_ev, mvp_ev, vm_ev, near_ev, _ = nvl.build_cameras(eval_dirs, center, radius, device=device)
    proj_px = 1080.0 / (2.0 * math.tan(0.5 * math.radians(45.0)))

    pos_t = torch.tensor(pos_np, dtype=torch.float32, device=device)
    tri_t = torch.tensor(tri_np, dtype=torch.long, device=device)

    with torch.no_grad():
        ref_tr = nvl.render_views(glctx, pos_t, tri_t, mvp_tr, vm_tr, radius, res=res, antialias=True)
        ref_ev = nvl.render_views(glctx, pos_t, tri_t, mvp_ev, vm_ev, radius, res=res, antialias=False)

    return {
        "center": center,
        "radius": radius,
        "mvp_tr": mvp_tr,
        "vm_tr": vm_tr,
        "ref_tr": ref_tr,
        "eyes_ev": eyes_ev,
        "mvp_ev": mvp_ev,
        "vm_ev": vm_ev,
        "near_ev": near_ev,
        "proj_px": proj_px,
        "ref_ev": ref_ev,
    }


@torch.no_grad()
def eval_mesh(
    glctx: dr.RasterizeCudaContext,
    pos_t: torch.Tensor,
    tri_t: torch.Tensor,
    orig_pos_t: torch.Tensor,
    orig_tri_t: torch.Tensor,
    cams: dict,
    res: int = 256,
    compute_hausdorff: bool = True,
) -> Dict[str, float]:
    pred_ev = nvl.render_views(
        glctx, pos_t, tri_t, cams["mvp_ev"], cams["vm_ev"], cams["radius"], res=res, antialias=False
    )
    metrics = nvl.evaluate_renders(pred_ev, cams["ref_ev"])
    metrics["tris"] = int(tri_t.shape[0])
    if compute_hausdorff:
        if pos_t.shape == orig_pos_t.shape and tri_t.shape == orig_tri_t.shape and torch.equal(pos_t, orig_pos_t) and torch.equal(tri_t, orig_tri_t):
            metrics["hausdorff"] = 0.0
        else:
            metrics["hausdorff"] = dst.simplify_error(orig_pos_t, orig_tri_t, pos_t, tri_t)
    else:
        metrics["hausdorff"] = float("nan")
    return metrics


@torch.no_grad()
def eval_clod_bake(
    glctx: dr.RasterizeCudaContext,
    bake: dst.ClodBake,
    orig_pos_t: torch.Tensor,
    orig_tri_t: torch.Tensor,
    cams: dict,
    max_eval_depth: int = 4,
    thresholds: Tuple[float, ...] = (1.0, 2.0, 4.0),
    res: int = 256,
    compute_hausdorff: bool = True,
) -> Dict[str, object]:
    device = orig_pos_t.device
    depth_rows = []
    for d in range(min(max_eval_depth, bake.max_depth) + 1):
        cut_p, cut_f = bake.assemble_depth_cut(d, device)
        if cut_f.shape[0] == 0:
            continue
        m = eval_mesh(glctx, cut_p, cut_f, orig_pos_t, orig_tri_t, cams, res=res, compute_hausdorff=compute_hausdorff)
        m["depth"] = d
        depth_rows.append(m)

    runtime_rows = []
    for thr in thresholds:
        iou_sum = 0.0
        dmae_sum = 0.0
        ndeg_sum = 0.0
        tris_sum = 0
        n_views = cams["eyes_ev"].shape[0]
        for vi in range(n_views):
            cut_p, cut_f = bake.assemble_runtime_cut(
                cams["eyes_ev"][vi], cams["proj_px"], cams["near_ev"], thr, device
            )
            mvp_v = cams["mvp_ev"][vi : vi + 1]
            vm_v = cams["vm_ev"][vi : vi + 1]
            pred_v = nvl.render_views(glctx, cut_p, cut_f, mvp_v, vm_v, cams["radius"], res=res, antialias=False)
            ref_v = {k: v[vi : vi + 1] for k, v in cams["ref_ev"].items()}
            mv = nvl.evaluate_renders(pred_v, ref_v)
            iou_sum += mv["iou"]
            dmae_sum += mv["depth_mae"]
            ndeg_sum += mv["normal_deg"]
            tris_sum += int(cut_f.shape[0])
        runtime_rows.append(
            {
                "thr": thr,
                "iou": iou_sum / n_views,
                "depth_mae": dmae_sum / n_views,
                "normal_deg": ndeg_sum / n_views,
                "avg_tris": tris_sum / n_views,
            }
        )
    return {"depths": depth_rows, "runtime": runtime_rows}


def optimize_clod_chain(
    glctx: dr.RasterizeCudaContext,
    bake: dst.ClodBake,
    init_pos_np: np.ndarray,
    tri_np: np.ndarray,
    cams: dict,
    steps: int = 120,
    lr: float = 1.0e-3,
    train_depths: Optional[List[int]] = None,
    w_d0: float = 0.25,
    w_anchor: float = 0.02,
    w_lap: float = 0.25,
    res: int = 256,
) -> Tuple[np.ndarray, List[float], float]:
    device = torch.device("cuda")
    init_pos_t = torch.tensor(init_pos_np, dtype=torch.float32, device=device)
    tri_t = torch.tensor(tri_np, dtype=torch.long, device=device)
    edge_u, edge_v = nvl.build_edge_pairs(tri_t)

    if train_depths is None:
        train_depths = [d for d in range(2, min(4, bake.max_depth) + 1)]
        if not train_depths and bake.max_depth >= 1:
            train_depths = [1]

    # Prebuild cut specs for depth 0 and coarse train_depths
    spec0 = bake.depth_cut_spec(0, device)
    coarse_specs = [(d, bake.depth_cut_spec(d, device)) for d in train_depths]
    coarse_specs = [(d, s) for d, s in coarse_specs if s[0].size > 0]

    # Single replay of all active groups across selected depths for efficiency
    all_needed_groups = sorted(
        set(spec0[0].tolist()) | set(g for _, s in coarse_specs for g in s[0].tolist())
    )
    g_to_local = {g: i for i, g in enumerate(all_needed_groups)}

    def remap_spec(s):
        active_ids, v_slots, v_ids, tris = s
        remap = torch.tensor([g_to_local[int(g)] for g in active_ids], dtype=torch.long, device=device)
        return remap[v_slots], v_ids, tris

    r_spec0 = remap_spec(spec0)
    r_coarse = [(d, remap_spec(s)) for d, s in coarse_specs]

    base_pos = torch.tensor(init_pos_np, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([base_pos], lr=lr)
    warmup = max(1, min(15, steps // 10))
    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(steps - warmup, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    loss_curve: List[float] = []
    best_loss = float("inf")
    best_pos = init_pos_np.copy()

    t0 = time.time()
    for step in range(steps):
        opt.zero_grad()
        snaps = bake.replay(base_pos, all_needed_groups)

        # Coarse cuts rendering loss
        l_coarse = torch.zeros((), dtype=torch.float32, device=device)
        for _d, (vs, vi, tris) in r_coarse:
            cut_pos = snaps[vs, vi]
            pred = nvl.render_views(
                glctx, cut_pos, tris, cams["mvp_tr"], cams["vm_tr"], cams["radius"], res=res, antialias=True
            )
            ld, _ = nvl.compute_rendering_loss(pred, cams["ref_tr"], w_sil=1.0, w_depth=1.0, w_normal=0.5)
            l_coarse = l_coarse + ld
        l_coarse = l_coarse / max(len(r_coarse), 1)

        # Finest level (depth 0) rendering loss
        vs0, vi0, tris0 = r_spec0
        pred0 = nvl.render_views(
            glctx, snaps[vs0, vi0], tris0, cams["mvp_tr"], cams["vm_tr"], cams["radius"], res=res, antialias=True
        )
        l_d0, _ = nvl.compute_rendering_loss(pred0, cams["ref_tr"], w_sil=1.0, w_depth=1.0, w_normal=0.5)

        l_anch = F.mse_loss(base_pos, init_pos_t)
        l_lap = nvl.displacement_laplacian_loss(base_pos, init_pos_t, edge_u, edge_v)
        loss = l_coarse + w_d0 * l_d0 + w_anchor * l_anch + w_lap * l_lap

        lv = float(loss.detach())
        loss_curve.append(lv)
        if lv < best_loss:
            best_loss = lv
            best_pos = base_pos.detach().cpu().numpy().copy()

        loss.backward()
        torch.nn.utils.clip_grad_norm_([base_pos], max_norm=0.5)
        opt.step()
        sched.step()

        if step == 0 or (step + 1) % 40 == 0 or step == steps - 1:
            print(
                f"    [CLOD step {step+1:3d}/{steps}] total={lv:.5f} coarse={float(l_coarse.detach()):.5f} "
                f"d0={float(l_d0.detach()):.5f} disp_rms={float(torch.sqrt(l_anch.detach())):.5f}"
            )

    elapsed = time.time() - t0
    return best_pos, loss_curve, elapsed


def optimize_standalone(
    glctx: dr.RasterizeCudaContext,
    init_pos_np: np.ndarray,
    tri_np: np.ndarray,
    cams: dict,
    target_ratio: float = 0.15,
    steps: int = 120,
    lr: float = 1.0e-3,
    mode: str = "inloop",  # "frozen" or "inloop"
    w_base_render: float = 0.25,
    w_anchor: float = 0.02,
    w_lap: float = 0.25,
    res: int = 256,
) -> Dict[str, object]:
    device = torch.device("cuda")
    V = init_pos_np.shape[0]
    target_k = max(12, int(round(target_ratio * V)))

    init_pos_t = torch.tensor(init_pos_np, dtype=torch.float32, device=device)
    tri_t = torch.tensor(tri_np, dtype=torch.long, device=device)
    edge_u, edge_v = nvl.build_edge_pairs(tri_t)

    frozen_hist = None
    if mode == "frozen":
        with torch.no_grad():
            _, _, frozen_hist = dst.diffsimp_simplify(
                init_pos_t, tri_t, target_vertex_count=target_k, use_cuda=True, return_history=True
            )

    base_pos = torch.tensor(init_pos_np, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([base_pos], lr=lr)
    warmup = max(1, min(15, steps // 10))
    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(steps - warmup, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    t_w = int(round(0.20 * steps))
    t_r = int(round(0.45 * steps))

    loss_curve: List[float] = []
    best_final_loss = float("inf")
    best_base = init_pos_np.copy()

    t0 = time.time()
    for step in range(steps):
        opt.zero_grad()
        if mode == "frozen":
            k_t = target_k
            out_pos, out_tri = dst.diffsimp_replay(base_pos, frozen_hist, use_cuda=True)
        else:
            if step < t_w:
                s_t = 0.0
            elif step >= t_r:
                s_t = 1.0
            else:
                s_t = float(step - t_w) / float(max(t_r - t_w, 1))
            k_t = max(target_k, int(round((V ** (1.0 - s_t)) * (target_k ** s_t))))
            out_pos, out_tri = dst.diffsimp_simplify(
                base_pos, tri_t, target_vertex_count=k_t, use_cuda=True
            )

        pred_s = nvl.render_views(
            glctx, out_pos, out_tri, cams["mvp_tr"], cams["vm_tr"], cams["radius"], res=res, antialias=True
        )
        l_simp, _ = nvl.compute_rendering_loss(pred_s, cams["ref_tr"], w_sil=1.0, w_depth=1.0, w_normal=0.5)

        pred_b = nvl.render_views(
            glctx, base_pos, tri_t, cams["mvp_tr"], cams["vm_tr"], cams["radius"], res=res, antialias=True
        )
        l_base, _ = nvl.compute_rendering_loss(pred_b, cams["ref_tr"], w_sil=1.0, w_depth=1.0, w_normal=0.5)

        l_anch = F.mse_loss(base_pos, init_pos_t)
        l_lap = nvl.displacement_laplacian_loss(base_pos, init_pos_t, edge_u, edge_v)
        loss = l_simp + w_base_render * l_base + w_anchor * l_anch + w_lap * l_lap

        lv = float(loss.detach())
        loss_curve.append(lv)
        if k_t == target_k and lv < best_final_loss:
            best_final_loss = lv
            best_base = base_pos.detach().cpu().numpy().copy()

        loss.backward()
        torch.nn.utils.clip_grad_norm_([base_pos], max_norm=0.5)
        opt.step()
        sched.step()

        if step == 0 or (step + 1) % 40 == 0 or step == steps - 1:
            print(
                f"    [{mode:6s} step {step+1:3d}/{steps} K={k_t:4d}] total={lv:.5f} simp={float(l_simp.detach()):.5f} "
                f"base={float(l_base.detach()):.5f} disp_rms={float(torch.sqrt(l_anch.detach())):.5f}"
            )

    elapsed = time.time() - t0
    best_t = torch.tensor(best_base, dtype=torch.float32, device=device)
    with torch.no_grad():
        if mode == "frozen":
            final_pos, final_tri = dst.diffsimp_replay(best_t, frozen_hist, use_cuda=True)
        else:
            final_pos, final_tri = dst.diffsimp_simplify(best_t, tri_t, target_vertex_count=target_k, use_cuda=True)

    return {
        "best_base": best_base,
        "final_pos": final_pos,
        "final_tri": final_tri,
        "loss_curve": loss_curve,
        "elapsed_s": elapsed,
        "target_k": target_k,
    }


def run_mesh_benchmark(
    glctx: dr.RasterizeCudaContext,
    name: str,
    steps: int = 120,
    res: int = 256,
    run_standalone: bool = True,
    standalone_ratio: float = 0.15,
    compute_hausdorff: bool = True,
) -> Dict[str, object]:
    print(f"\n==================== {name.upper()} ====================")
    pos_np, tri_np = nvl.load_obj(f"/workspace/meshes/{name}.obj")
    pos_np = nvl.normalize_to_paper_box(pos_np)
    cams = build_ref_and_cams(glctx, pos_np, tri_np, n_train_views=16, res=res)

    orig_pos_t = torch.tensor(pos_np, dtype=torch.float32, device="cuda")
    orig_tri_t = torch.tensor(tri_np, dtype=torch.long, device="cuda")

    # 1. Stock CLOD vs Plain DiffSimp CLOD
    t0 = time.time()
    stock_bake = dst.ClodBake(orig_pos_t.cpu(), orig_tri_t.cpu(), mode="stock", max_triangles=128)
    t_stock = time.time() - t0
    t0 = time.time()
    ds_bake = dst.ClodBake(orig_pos_t.cpu(), orig_tri_t.cpu(), mode="diffsimp", max_triangles=128)
    t_ds = time.time() - t0
    print(f"  CLOD bakes: stock={t_stock:.2f}s (G={stock_bake.group_count}, D={stock_bake.max_depth}), diffsimp={t_ds:.2f}s (G={ds_bake.group_count}, D={ds_bake.max_depth})")

    stock_eval = eval_clod_bake(glctx, stock_bake, orig_pos_t, orig_tri_t, cams, res=res, compute_hausdorff=compute_hausdorff)
    ds_eval = eval_clod_bake(glctx, ds_bake, orig_pos_t, orig_tri_t, cams, res=res, compute_hausdorff=compute_hausdorff)

    # 2. DiffSimp CLOD + nvdiffrast Chain-VJP optimization
    print(f"  Running CLOD Chain-VJP + nvdiffrast ({steps} steps)...")
    best_base_clod, clod_curve, clod_opt_s = optimize_clod_chain(
        glctx, ds_bake, pos_np, tri_np, cams, steps=steps, res=res
    )
    ds_bake.update_snapshots_and_errors(torch.from_numpy(best_base_clod))
    vjp_eval = eval_clod_bake(glctx, ds_bake, orig_pos_t, orig_tri_t, cams, res=res, compute_hausdorff=compute_hausdorff)
    base_disp_rms = float(np.sqrt(np.mean((best_base_clod - pos_np) ** 2)))
    base_disp_max = float(np.linalg.norm(best_base_clod - pos_np, axis=1).max())

    out = {
        "mesh": name,
        "V": int(pos_np.shape[0]),
        "F": int(tri_np.shape[0]),
        "bake_stock_s": t_stock,
        "bake_diffsimp_s": t_ds,
        "clod_opt_s": clod_opt_s,
        "clod_loss_init": clod_curve[0],
        "clod_loss_final": clod_curve[-1],
        "clod_loss_curve": clod_curve,
        "clod_base_disp_rms": base_disp_rms,
        "clod_base_disp_max": base_disp_max,
        "clod_stock": stock_eval,
        "clod_diffsimp": ds_eval,
        "clod_chain_vjp": vjp_eval,
    }

    # 3. Standalone comparison: plain DiffSimp vs frozen-history vs in-loop re-simplification
    if run_standalone:
        target_k = max(12, int(round(standalone_ratio * pos_np.shape[0])))
        print(f"  Running Standalone comparison (K={target_k}, {standalone_ratio*100:.0f}% verts)...")
        with torch.no_grad():
            plain_p, plain_f = dst.diffsimp_simplify(orig_pos_t, orig_tri_t, target_vertex_count=target_k, use_cuda=True)
        plain_m = eval_mesh(glctx, plain_p, plain_f, orig_pos_t, orig_tri_t, cams, res=res, compute_hausdorff=compute_hausdorff)

        frz = optimize_standalone(
            glctx, pos_np, tri_np, cams, target_ratio=standalone_ratio, steps=steps, mode="frozen", res=res
        )
        frz_m = eval_mesh(glctx, frz["final_pos"], frz["final_tri"], orig_pos_t, orig_tri_t, cams, res=res, compute_hausdorff=compute_hausdorff)
        frz_base_m = eval_mesh(
            glctx, torch.tensor(frz["best_base"], device="cuda"), orig_tri_t, orig_pos_t, orig_tri_t, cams, res=res, compute_hausdorff=compute_hausdorff
        )

        inl = optimize_standalone(
            glctx, pos_np, tri_np, cams, target_ratio=standalone_ratio, steps=steps, mode="inloop", res=res
        )
        inl_m = eval_mesh(glctx, inl["final_pos"], inl["final_tri"], orig_pos_t, orig_tri_t, cams, res=res, compute_hausdorff=compute_hausdorff)
        inl_base_m = eval_mesh(
            glctx, torch.tensor(inl["best_base"], device="cuda"), orig_tri_t, orig_pos_t, orig_tri_t, cams, res=res, compute_hausdorff=compute_hausdorff
        )

        out["standalone"] = {
            "target_k": target_k,
            "plain": plain_m,
            "frozen": {"simplified": frz_m, "base": frz_base_m, "opt_s": frz["elapsed_s"], "loss_curve": [frz["loss_curve"][0], frz["loss_curve"][-1]]},
            "inloop": {"simplified": inl_m, "base": inl_base_m, "opt_s": inl["elapsed_s"], "loss_curve": [inl["loss_curve"][0], inl["loss_curve"][-1]]},
        }

    return out


def print_summary(res: Dict[str, object]):
    name = res["mesh"]
    print(f"\n--- {name} CLOD Depth Cuts (12 held-out views, 256x256) ---")
    print(f"{'method':10s} {'depth':>5s} {'tris':>6s} {'iou':>8s} {'depth_mae':>10s} {'normal_deg':>11s} {'hausdorff':>10s}")
    for mname, key in [("stock", "clod_stock"), ("diffsimp", "clod_diffsimp"), ("chain_vjp", "clod_chain_vjp")]:
        for row in res[key]["depths"]:
            print(
                f"{mname:10s} {row['depth']:5d} {row['tris']:6d} {row['iou']:8.5f} "
                f"{row['depth_mae']:10.6f} {row['normal_deg']:11.4f} {row['hausdorff']:10.5f}"
            )
    print(f"--- {name} CLOD Runtime Cuts (thr = 1, 2, 4 px) ---")
    print(f"{'method':10s} {'thr':>5s} {'avg_tris':>8s} {'iou':>8s} {'depth_mae':>10s} {'normal_deg':>11s}")
    for mname, key in [("stock", "clod_stock"), ("diffsimp", "clod_diffsimp"), ("chain_vjp", "clod_chain_vjp")]:
        for row in res[key]["runtime"]:
            print(
                f"{mname:10s} {row['thr']:5.1f} {row['avg_tris']:8.1f} {row['iou']:8.5f} "
                f"{row['depth_mae']:10.6f} {row['normal_deg']:11.4f}"
            )
    if "standalone" in res:
        st = res["standalone"]
        print(f"--- {name} Standalone (K={st['target_k']}) ---")
        print(f"{'method':12s} {'tris':>6s} {'iou':>8s} {'depth_mae':>10s} {'normal_deg':>11s} {'hausdorff':>10s} {'time_s':>7s}")
        p = st["plain"]
        print(f"{'plain':12s} {p['tris']:6d} {p['iou']:8.5f} {p['depth_mae']:10.6f} {p['normal_deg']:11.4f} {p['hausdorff']:10.5f} {'-':>7s}")
        for m in ["frozen", "inloop"]:
            s = st[m]["simplified"]
            b = st[m]["base"]
            print(f"{m+'_simp':12s} {s['tris']:6d} {s['iou']:8.5f} {s['depth_mae']:10.6f} {s['normal_deg']:11.4f} {s['hausdorff']:10.5f} {st[m]['opt_s']:7.2f}")
            print(f"{m+'_base':12s} {b['tris']:6d} {b['iou']:8.5f} {b['depth_mae']:10.6f} {b['normal_deg']:11.4f} {b['hausdorff']:10.5f} {'-':>7s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", nargs="+", default=["spot", "teapot", "bunny"])
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--standalone-ratio", type=float, default=0.15)
    ap.add_argument("--no-standalone", action="store_true")
    ap.add_argument("--no-bunny-standalone", action="store_true", default=True)
    ap.add_argument("--no-hausdorff", action="store_true")
    ap.add_argument("--out-json", type=str, default="/tmp/nvdiffrast_bench.json")
    args = ap.parse_args()

    glctx = dr.RasterizeCudaContext()
    all_results = []
    for name in args.meshes:
        do_standalone = (not args.no_standalone) and not (args.no_bunny_standalone and name == "bunny")
        do_hd = not args.no_hausdorff
        res = run_mesh_benchmark(
            glctx,
            name,
            steps=args.steps,
            res=args.res,
            run_standalone=do_standalone,
            standalone_ratio=args.standalone_ratio,
            compute_hausdorff=do_hd,
        )
        print_summary(res)
        all_results.append(res)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved JSON results to {args.out_json}")


if __name__ == "__main__":
    main()
