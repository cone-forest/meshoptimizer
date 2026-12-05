# SPDX-License-Identifier: MIT
"""Finite-difference gradcheck and nvdiffrast integration tests for diffsimp_torch."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import nvdiffrast.torch as dr
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diffsimp_torch as dst
import nvdiffrast_loss as nvl


def make_bumpy_icosphere(subdiv: int = 2, amp: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Build a welded watertight bumpy icosphere normalized in [-0.9, 0.9]^3."""
    t = 0.5 * (1.0 + math.sqrt(5.0))
    raw_verts = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]
    verts = [np.array(v, dtype=np.float64) / np.linalg.norm(v) for v in raw_verts]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]

    for _ in range(subdiv):
        mid_cache: dict[tuple[int, int], int] = {}
        new_faces = []

        def midpoint(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key in mid_cache:
                return mid_cache[key]
            m = 0.5 * (verts[a] + verts[b])
            m = m / np.linalg.norm(m)
            idx = len(verts)
            verts.append(m)
            mid_cache[key] = idx
            return idx

        for a, b, c in faces:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces

    v = np.asarray(verts, dtype=np.float64)
    disp = 1.0 + amp * (np.sin(5.0 * v[:, 0]) * np.cos(4.0 * v[:, 1]) + 0.5 * np.sin(6.0 * v[:, 2]))
    v = v * disp[:, None] * 0.85
    return v.astype(np.float32), np.asarray(faces, dtype=np.int64)


def test_standalone_gradcheck():
    print("[1/4] Testing standalone DiffSimpFunction (CPU vs CUDA + full FD)...")
    assert dst.cuda_available(), "Expected CUDA DiffSimp support on Vast RTX 5060 Ti"

    pos_np, tri_np = make_bumpy_icosphere(subdiv=2, amp=0.07)
    V = pos_np.shape[0]
    target_v = V // 2

    pos_cpu = torch.tensor(pos_np, dtype=torch.float32, requires_grad=True)
    tri_t = torch.tensor(tri_np, dtype=torch.long)

    # Random smooth output probe weights
    rng = np.random.default_rng(42)
    w_np = rng.normal(size=(V, 3)).astype(np.float32)
    w_t = torch.tensor(w_np)

    out_cpu, out_tri_cpu, hist = dst.diffsimp_simplify(
        pos_cpu, tri_t, target_vertex_count=target_v, use_cuda=False, return_history=True
    )
    loss_cpu = (out_cpu * w_t).sum()
    loss_cpu.backward()
    g_cpu = pos_cpu.grad.detach().numpy().copy()

    pos_gpu = torch.tensor(pos_np, dtype=torch.float32, device="cuda", requires_grad=True)
    tri_gpu = tri_t.to("cuda")
    w_gpu = w_t.to("cuda")
    out_gpu, out_tri_gpu = dst.diffsimp_simplify(
        pos_gpu, tri_gpu, target_vertex_count=target_v, use_cuda=True
    )
    assert torch.equal(out_tri_cpu, out_tri_gpu.cpu()), "CPU/CUDA output triangles differ"
    fwd_diff = float((out_cpu.detach() - out_gpu.detach().cpu()).abs().max())
    assert fwd_diff < 1e-5, f"CPU/CUDA forward mismatch: {fwd_diff}"

    loss_gpu = (out_gpu * w_gpu).sum()
    loss_gpu.backward()
    g_gpu = pos_gpu.grad.detach().cpu().numpy().copy()

    bwd_diff = float(np.abs(g_cpu - g_gpu).max())
    bwd_rel = float(np.linalg.norm(g_cpu - g_gpu) / max(np.linalg.norm(g_cpu), 1e-8))
    print(f"  CPU/CUDA parity: fwd_max={fwd_diff:.2e}, bwd_max={bwd_diff:.2e}, bwd_relL2={bwd_rel:.2e}")
    assert bwd_rel < 1e-4, f"CPU/CUDA backward mismatch: {bwd_rel}"

    # Full coordinate-wise finite difference via fixed-history replay (tests exact smooth VJP)
    eps = 1e-3
    g_fd = np.zeros_like(pos_np)
    with torch.no_grad():
        for vi in range(V):
            for c in range(3):
                p_plus = pos_np.copy()
                p_minus = pos_np.copy()
                p_plus[vi, c] += eps
                p_minus[vi, c] -= eps
                op, _ = dst.diffsimp_replay(torch.from_numpy(p_plus), hist, use_cuda=False)
                om, _ = dst.diffsimp_replay(torch.from_numpy(p_minus), hist, use_cuda=False)
                lp = float((op * w_t).sum())
                lm = float((om * w_t).sum())
                g_fd[vi, c] = (lp - lm) / (2.0 * eps)

    fd_rel = float(np.linalg.norm(g_gpu - g_fd) / max(np.linalg.norm(g_fd), 1e-8))
    fd_max = float(np.abs(g_gpu - g_fd).max())
    print(f"  Standalone full-FD ({V}x3={V*3} coords, collapses={hist.collapse_count}): relL2={fd_rel:.3e}, max={fd_max:.3e}")
    assert fd_rel < 5e-3, f"Standalone FD check failed: relL2={fd_rel}"

    # Also test fresh re-simplification directional FD on an asymmetric mesh where discrete selection stays fixed
    pos_asym = pos_np + rng.normal(scale=0.02, size=pos_np.shape).astype(np.float32)
    pos_ag = torch.tensor(pos_asym, dtype=torch.float32, device="cuda", requires_grad=True)
    out_ag, out_tri_ag = dst.diffsimp_simplify(pos_ag, tri_gpu, target_vertex_count=target_v, use_cuda=True)
    (out_ag * w_gpu).sum().backward()
    g_ag = pos_ag.grad.detach().cpu().numpy()
    rng_dir = rng.normal(size=pos_np.shape).astype(np.float32)
    rng_dir /= np.linalg.norm(rng_dir)
    d_eps = 1e-4
    op, tp = dst.diffsimp_simplify(torch.from_numpy(pos_asym + d_eps * rng_dir), tri_t, target_vertex_count=target_v, use_cuda=True)
    om, tm = dst.diffsimp_simplify(torch.from_numpy(pos_asym - d_eps * rng_dir), tri_t, target_vertex_count=target_v, use_cuda=True)
    assert torch.equal(tp, tm) and torch.equal(tp, out_tri_ag.cpu()), "Unexpected discrete topology flip"
    fd_dir = (float((op * w_t).sum()) - float((om * w_t).sum())) / (2.0 * d_eps)
    ad_dir = float(np.sum(g_ag * rng_dir))
    dir_rel = abs(ad_dir - fd_dir) / max(abs(fd_dir), 1e-6)
    print(f"  Standalone fresh-simplify directional FD: ad={ad_dir:.6f}, fd={fd_dir:.6f}, rel={dir_rel:.3e}")
    assert dir_rel < 3e-2, f"Standalone directional FD failed: {dir_rel}"


def test_clod_chain_gradcheck():
    print("[2/4] Testing ClodChainReplayFunction (snapshot parity + multi-depth FD)...")
    pos_np, tri_np = make_bumpy_icosphere(subdiv=3, amp=0.08)
    V = pos_np.shape[0]
    pos_t = torch.tensor(pos_np, dtype=torch.float32, device="cuda", requires_grad=True)
    tri_t = torch.tensor(tri_np, dtype=torch.long)

    bake = dst.ClodBake(pos_t.detach().cpu(), tri_t, mode="diffsimp", max_triangles=64)
    print(f"  Built CLOD bake: V={bake.vertex_count}, G={bake.group_count}, max_depth={bake.max_depth}")
    assert bake.max_depth >= 1

    # Verify replay matches stored bake snapshots
    all_groups = list(range(bake.group_count))
    with torch.no_grad():
        replayed = bake.replay(pos_t, all_groups).cpu().numpy()
    max_snap_err = 0.0
    for g in range(bake.group_count):
        if bake.has_snapshot[g]:
            ref_s = bake.get_snapshot_np(g)
            max_snap_err = max(max_snap_err, float(np.abs(replayed[g] - ref_s).max()))
    print(f"  Snapshot replay parity max_err={max_snap_err:.2e}")
    assert max_snap_err < 1e-5, f"Snapshot parity mismatch: {max_snap_err}"

    # Multi-depth cut loss (depths 0..max_depth simultaneously)
    specs = [bake.depth_cut_spec(d, torch.device("cuda")) for d in range(bake.max_depth + 1)]
    rng = np.random.default_rng(123)
    cut_weights = [
        torch.tensor(rng.normal(size=(int(s[1].shape[0]), 3)).astype(np.float32), device="cuda")
        for s in specs
    ]

    def eval_multi_depth_loss(base_t: torch.Tensor) -> torch.Tensor:
        total = torch.zeros((), dtype=torch.float32, device=base_t.device)
        for (active_ids, v_slots, v_ids, _tris), w in zip(specs, cut_weights):
            if active_ids.size == 0:
                continue
            snaps = bake.replay(base_t, active_ids)
            cut_pos = snaps[v_slots, v_ids]
            total = total + (cut_pos * w).sum()
        return total

    loss = eval_multi_depth_loss(pos_t)
    loss.backward()
    g_ad = pos_t.grad.detach().cpu().numpy().copy()

    # Check 40 random coordinates + 3 random directions via FD (eps=1e-3 for float32 5-level QEM chain)
    eps = 1e-3
    coord_ad = []
    coord_fd = []
    chosen_verts = rng.choice(V, size=min(40, V), replace=False)
    with torch.no_grad():
        for vi in chosen_verts:
            c = int(rng.integers(0, 3))
            p_plus = pos_np.copy()
            p_minus = pos_np.copy()
            p_plus[vi, c] += eps
            p_minus[vi, c] -= eps
            lp = float(eval_multi_depth_loss(torch.from_numpy(p_plus).cuda()))
            lm = float(eval_multi_depth_loss(torch.from_numpy(p_minus).cuda()))
            coord_ad.append(float(g_ad[vi, c]))
            coord_fd.append((lp - lm) / (2.0 * eps))
    coord_ad_a = np.asarray(coord_ad)
    coord_fd_a = np.asarray(coord_fd)
    rel_coord = float(np.linalg.norm(coord_ad_a - coord_fd_a) / max(np.linalg.norm(coord_fd_a), 1e-8))
    print(f"  Multi-depth coordinate FD (40 coords): relL2={rel_coord:.3e}")
    assert rel_coord < 2e-2, f"CLOD chain coordinate FD failed: {rel_coord}"

    ad_dirs = []
    fd_dirs = []
    for k in range(6):
        d = rng.normal(size=pos_np.shape).astype(np.float32)
        d /= np.linalg.norm(d)
        with torch.no_grad():
            lp = float(eval_multi_depth_loss(torch.from_numpy(pos_np + eps * d).cuda()))
            lm = float(eval_multi_depth_loss(torch.from_numpy(pos_np - eps * d).cuda()))
        fd_d = (lp - lm) / (2.0 * eps)
        ad_d = float(np.sum(g_ad * d))
        ad_dirs.append(ad_d)
        fd_dirs.append(fd_d)
        print(f"  Multi-depth directional FD #{k}: ad={ad_d:.6f}, fd={fd_d:.6f}")
    ad_v = np.asarray(ad_dirs)
    fd_v = np.asarray(fd_dirs)
    dir_rel = float(np.linalg.norm(ad_v - fd_v) / max(np.linalg.norm(fd_v), 1e-8))
    dir_cos = float(np.dot(ad_v, fd_v) / max(np.linalg.norm(ad_v) * np.linalg.norm(fd_v), 1e-12))
    print(f"  Multi-depth directional FD summary (6 dirs): relL2={dir_rel:.3e}, cos={dir_cos:.6f}")
    assert dir_rel < 2.5e-2 and dir_cos > 0.999, f"CLOD chain directional FD failed: rel={dir_rel}, cos={dir_cos}"


def test_nvdiffrast_chain_gradient():
    print("[3/4] Testing end-to-end nvdiffrast + ClodChainReplay gradient on spot.obj...")
    spot_path = "/workspace/meshes/spot.obj"
    pos_np, tri_np = nvl.load_obj(spot_path)
    pos_np = nvl.normalize_to_paper_box(pos_np)
    center, radius = nvl.mesh_bounds(pos_np)

    glctx = dr.RasterizeCudaContext()
    dirs = nvl.fibonacci_sphere_dirs(12)
    _, mvp, view_mats, _, _ = nvl.build_cameras(dirs, center, radius, device="cuda")

    pos_ref = torch.tensor(pos_np, dtype=torch.float32, device="cuda")
    tri_t = torch.tensor(tri_np, dtype=torch.long, device="cuda")
    with torch.no_grad():
        ref_renders = nvl.render_views(glctx, pos_ref, tri_t, mvp, view_mats, radius, res=128, antialias=True)

    bake = dst.ClodBake(pos_ref.cpu(), tri_t.cpu(), mode="diffsimp", max_triangles=128)
    spec_d2 = bake.depth_cut_spec(min(2, bake.max_depth), torch.device("cuda"))
    active_ids, v_slots, v_ids, cut_tris = spec_d2

    # Perturb base positions slightly so loss is non-zero and test gradient descent step
    rng = np.random.default_rng(7)
    delta0 = rng.normal(scale=0.01, size=pos_np.shape).astype(np.float32)
    base_pos = torch.tensor(pos_np + delta0, dtype=torch.float32, device="cuda", requires_grad=True)

    snaps = bake.replay(base_pos, active_ids)
    cut_pos = snaps[v_slots, v_ids]
    pred = nvl.render_views(glctx, cut_pos, cut_tris, mvp, view_mats, radius, res=128, antialias=True)
    loss, parts = nvl.compute_rendering_loss(pred, ref_renders)
    loss.backward()

    grad = base_pos.grad.detach()
    assert torch.isfinite(grad).all(), "Non-finite gradient from nvdiffrast + ClodChainReplay"
    gnorm = float(grad.norm())
    nonzero = int((grad.abs().sum(dim=-1) > 0).sum())
    print(f"  spot depth={min(2, bake.max_depth)}: loss={float(loss.detach()):.5f} {parts}, grad_norm={gnorm:.5f}, nonzero_verts={nonzero}/{pos_np.shape[0]}")
    assert gnorm > 1e-4, f"Vanishing gradient: {gnorm}"

    # Verify a small gradient descent step strictly decreases the nvdiffrast loss
    step_lr = 5e-3
    with torch.no_grad():
        next_pos = base_pos.detach() - step_lr * (grad / max(gnorm, 1e-8))
        next_pred = nvl.render_views(
            glctx, bake.replay(next_pos, active_ids)[v_slots, v_ids], cut_tris, mvp, view_mats, radius, res=128, antialias=True
        )
        next_loss, next_parts = nvl.compute_rendering_loss(next_pred, ref_renders)
    print(f"  1-step descent check: {float(loss.detach()):.5f} -> {float(next_loss):.5f}")
    assert float(next_loss) < float(loss.detach()), "Gradient step failed to reduce nvdiffrast loss"


def test_spot_and_teapot_sanity():
    print("[4/4] Checking Hausdorff error on normalized spot & teapot...")
    for name in ["spot", "teapot", "bunny"]:
        pos_np, tri_np = nvl.load_obj(f"/workspace/meshes/{name}.obj")
        pos_np = nvl.normalize_to_paper_box(pos_np)
        pos_t = torch.from_numpy(pos_np)
        tri_t = torch.from_numpy(tri_np)
        out_p, out_f = dst.diffsimp_simplify(pos_t, tri_t, target_vertex_count=pos_np.shape[0] // 2, use_cuda=True)
        err = dst.simplify_error(pos_t, tri_t, out_p, out_f)
        print(f"  {name}: V={pos_np.shape[0]} F={tri_np.shape[0]} -> 50% F={out_f.shape[0]}, hausdorff={err:.5f}")
        assert err < 0.05


if __name__ == "__main__":
    test_standalone_gradcheck()
    test_clod_chain_gradcheck()
    test_nvdiffrast_chain_gradient()
    test_spot_and_teapot_sanity()
    print("ALL TESTS PASSED!")
