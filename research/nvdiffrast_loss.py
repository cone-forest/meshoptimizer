# SPDX-License-Identifier: MIT
"""Multi-view differentiable rendering losses and metrics using nvdiffrast."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F


def load_obj(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load positions (V, 3) float32 and triangle indices (F, 3) int64 from an .obj file."""
    verts = []
    faces = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                if len(parts) < 3:
                    continue
                vi = []
                for tok in parts:
                    idx_str = tok.split("/")[0]
                    idx = int(idx_str)
                    if idx < 0:
                        idx = len(verts) + idx
                    else:
                        idx = idx - 1
                    vi.append(idx)
                for k in range(1, len(vi) - 1):
                    faces.append((vi[0], vi[k], vi[k + 1]))
    pos = np.asarray(verts, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int64)
    return pos, tri


def normalize_to_paper_box(positions: np.ndarray, half_extent: float = 0.9) -> np.ndarray:
    """Center mesh at origin and scale uniformly to [-half_extent, half_extent]^3."""
    pmin = positions.min(axis=0)
    pmax = positions.max(axis=0)
    center = 0.5 * (pmin + pmax)
    max_ext = float((pmax - pmin).max())
    scale = (2.0 * half_extent) / max(max_ext, 1e-12)
    return np.ascontiguousarray((positions - center) * scale, dtype=np.float32)


def mesh_bounds(positions: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return (center, radius) where radius is half the bounding-box diagonal."""
    pmin = positions.min(axis=0)
    pmax = positions.max(axis=0)
    center = 0.5 * (pmin + pmax)
    radius = 0.5 * float(np.linalg.norm(pmax - pmin))
    return center.astype(np.float32), max(radius, 1e-6)


def icosahedron_dirs() -> np.ndarray:
    """12 normalized icosahedron vertex directions (matches clusterlod_eval.cpp)."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    raw = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float32,
    )
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


def fibonacci_sphere_dirs(n_views: int = 20) -> np.ndarray:
    """Uniformly distributed directions on the unit sphere."""
    golden = math.pi * (3.0 - math.sqrt(5.0))
    dirs = []
    for i in range(n_views):
        y = 1.0 - (2.0 * (i + 0.5)) / n_views
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        dirs.append((math.cos(theta) * r, y, math.sin(theta) * r))
    arr = np.asarray(dirs, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def build_cameras(
    dirs: np.ndarray,
    center: np.ndarray,
    radius: float,
    cam_dist_mult: float = 2.5,
    fovy_deg: float = 45.0,
    device: torch.device | str = "cuda",
) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor, float, float]:
    """Build (eyes_np, mvp (B,4,4), view_mats (B,4,4), near, far)."""
    dist = cam_dist_mult * radius
    near = max(1e-4, dist - 1.5 * radius)
    far = dist + 1.5 * radius
    cot_half = 1.0 / math.tan(0.5 * math.radians(fovy_deg))

    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = cot_half
    P[1, 1] = cot_half
    P[2, 2] = -(far + near) / (far - near)
    P[2, 3] = -(2.0 * far * near) / (far - near)
    P[3, 2] = -1.0

    eyes = []
    view_list = []
    mvp_list = []
    for d in dirs:
        eye = center + d * dist
        f = center - eye
        f = f / np.linalg.norm(f)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(f, up))) > 0.99:
            up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        s = np.cross(f, up)
        s = s / np.linalg.norm(s)
        u = np.cross(s, f)

        V = np.eye(4, dtype=np.float32)
        V[0, :3] = s
        V[0, 3] = -float(np.dot(s, eye))
        V[1, :3] = u
        V[1, 3] = -float(np.dot(u, eye))
        V[2, :3] = -f
        V[2, 3] = float(np.dot(f, eye))

        eyes.append(eye)
        view_list.append(V)
        mvp_list.append(P @ V)

    eyes_np = np.asarray(eyes, dtype=np.float32)
    view_t = torch.from_numpy(np.asarray(view_list, dtype=np.float32)).to(device=device)
    mvp_t = torch.from_numpy(np.asarray(mvp_list, dtype=np.float32)).to(device=device)
    return eyes_np, mvp_t, view_t, float(near), float(far)


def render_views(
    glctx: dr.RasterizeCudaContext,
    pos_world: torch.Tensor,
    tri: torch.Tensor,
    mvp: torch.Tensor,
    view_mats: torch.Tensor,
    radius: float,
    res: int = 256,
    antialias: bool = True,
) -> Dict[str, torch.Tensor]:
    """Render batched multi-view anti-aliased silhouette, depth, and flat face normals."""
    if tri.numel() == 0 or pos_world.numel() == 0:
        B = mvp.shape[0]
        dev = mvp.device
        return {
            "sil": torch.zeros((B, res, res, 1), dtype=torch.float32, device=dev),
            "depth": torch.zeros((B, res, res, 1), dtype=torch.float32, device=dev),
            "normal": torch.zeros((B, res, res, 3), dtype=torch.float32, device=dev),
            "mask": torch.zeros((B, res, res, 1), dtype=torch.bool, device=dev),
        }

    tri_i32 = tri.to(dtype=torch.int32).contiguous()
    pos_f32 = pos_world.to(dtype=torch.float32)
    V = pos_f32.shape[0]
    ones = torch.ones((V, 1), dtype=torch.float32, device=pos_f32.device)
    pos_hom = torch.cat([pos_f32, ones], dim=-1)  # (V, 4)

    # Batched clip and view-space vertex positions: (B, V, 4)
    pos_clip = torch.einsum("bij,vj->bvi", mvp, pos_hom).contiguous()
    pos_cam = torch.einsum("bij,vj->bvi", view_mats, pos_hom)
    z_vert = (-pos_cam[..., 2:3] / max(radius, 1e-6)).contiguous()

    rast, _ = dr.rasterize(glctx, pos_clip, tri_i32, resolution=[res, res])
    mask = rast[..., 3] > 0  # (B, H, W)
    tri_id = (rast[..., 3].to(torch.long) - 1).clamp(min=0)

    # Differentiable world-space flat face normals (F, 3)
    v0 = pos_f32[tri[:, 0]]
    v1 = pos_f32[tri[:, 1]]
    v2 = pos_f32[tri[:, 2]]
    face_normals = F.normalize(torch.cross(v1 - v0, v2 - v0, dim=-1), dim=-1, eps=1e-8)

    sil_raw = mask.to(torch.float32).unsqueeze(-1)
    depth_interp, _ = dr.interpolate(z_vert, rast, tri_i32)
    depth_raw = torch.where(mask.unsqueeze(-1), depth_interp, torch.zeros_like(depth_interp))
    normal_raw = torch.where(
        mask.unsqueeze(-1),
        face_normals[tri_id],
        torch.zeros((*mask.shape, 3), dtype=torch.float32, device=pos_f32.device),
    )

    if antialias:
        packed = torch.cat([sil_raw, depth_raw, normal_raw], dim=-1).contiguous()
        aa = dr.antialias(packed, rast, pos_clip, tri_i32)
        sil = aa[..., 0:1]
        depth = aa[..., 1:2]
        normal = aa[..., 2:5]
    else:
        sil = sil_raw
        depth = depth_raw
        normal = normal_raw

    return {
        "sil": sil,
        "depth": depth,
        "normal": normal,
        "mask": mask.unsqueeze(-1),
    }


def compute_rendering_loss(
    pred: Dict[str, torch.Tensor],
    ref: Dict[str, torch.Tensor],
    w_sil: float = 1.0,
    w_depth: float = 1.0,
    w_normal: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Multi-view silhouette + depth + normal L1 loss."""
    l_sil = F.l1_loss(pred["sil"], ref["sil"])
    l_depth = F.l1_loss(pred["depth"], ref["depth"])
    l_normal = F.l1_loss(pred["normal"], ref["normal"])
    total = w_sil * l_sil + w_depth * l_depth + w_normal * l_normal
    stats = {
        "sil": float(l_sil.detach()),
        "depth": float(l_depth.detach()),
        "normal": float(l_normal.detach()),
    }
    return total, stats


@torch.no_grad()
def evaluate_renders(pred: Dict[str, torch.Tensor], ref: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Compute IoU, union-mask depth MAE (in radius units), and intersection-mask normal angle (deg)."""
    pm = pred["mask"]
    rm = ref["mask"]
    inter = pm & rm
    union = pm | rm

    inter_cnt = int(inter.sum().item())
    union_cnt = int(union.sum().item())
    iou = float(inter_cnt) / float(union_cnt) if union_cnt > 0 else 1.0

    if union_cnt > 0:
        depth_mae = float((pred["depth"] - ref["depth"]).abs()[union].mean().item())
    else:
        depth_mae = 0.0

    if inter_cnt > 0:
        pn = F.normalize(pred["normal"], dim=-1, eps=1e-8)
        rn = F.normalize(ref["normal"], dim=-1, eps=1e-8)
        dots = (pn * rn).sum(dim=-1).clamp(-1.0, 1.0)
        angles_deg = torch.acos(dots[inter.squeeze(-1)]) * (180.0 / math.pi)
        normal_deg = float(angles_deg.mean().item())
    else:
        normal_deg = 0.0

    return {
        "iou": iou,
        "depth_mae": depth_mae,
        "normal_deg": normal_deg,
    }


def build_edge_pairs(tri: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build unique undirected edge endpoints (u, v) for displacement-Laplacian smoothness."""
    edges = torch.cat([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], dim=0)
    edges_sorted = torch.sort(edges, dim=-1).values
    uniq = torch.unique(edges_sorted, dim=0)
    return uniq[:, 0], uniq[:, 1]


def displacement_laplacian_loss(
    pos: torch.Tensor,
    init_pos: torch.Tensor,
    edge_u: torch.Tensor,
    edge_v: torch.Tensor,
) -> torch.Tensor:
    """Mean squared displacement difference along mesh edges (0 when pos == init_pos)."""
    disp = pos - init_pos
    diff = disp[edge_u] - disp[edge_v]
    return (diff * diff).mean()
