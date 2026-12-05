# SPDX-License-Identifier: MIT
"""PyTorch autograd bindings for DiffSimp and clusterlod frozen-history chains."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch


def _find_library() -> str:
    env = os.environ.get("DIFFSIMP_PY_LIB")
    if env and os.path.exists(env):
        return env

    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "build-cuda-nofma-rel" / "libdiffsimp_py.so",
        repo_root / "build-cuda-rel" / "libdiffsimp_py.so",
        repo_root / "build-cpu-rel" / "libdiffsimp_py.so",
        repo_root / "build" / "libdiffsimp_py.so",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    raise FileNotFoundError(
        "Could not locate libdiffsimp_py.so. Build with -DMESHOPT_BUILD_DIFFSIMP=ON "
        "or set DIFFSIMP_PY_LIB=/path/to/libdiffsimp_py.so"
    )


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(_find_library())

    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_uint_p = ctypes.POINTER(ctypes.c_uint)
    c_uchar_p = ctypes.POINTER(ctypes.c_ubyte)
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_size_p = ctypes.POINTER(ctypes.c_size_t)
    c_void_p = ctypes.c_void_p

    lib.ds_cuda_available.argtypes = []
    lib.ds_cuda_available.restype = ctypes.c_int

    lib.ds_position_remap.argtypes = [c_float_p, ctypes.c_size_t, c_uint_p]
    lib.ds_position_remap.restype = None

    lib.ds_simplify_error.argtypes = [
        c_float_p, ctypes.c_size_t, c_uint_p, ctypes.c_size_t,
        c_float_p, ctypes.c_size_t, c_uint_p, ctypes.c_size_t,
    ]
    lib.ds_simplify_error.restype = ctypes.c_float

    lib.ds_simplify.argtypes = [
        c_float_p, ctypes.c_size_t, c_uint_p, ctypes.c_size_t, c_uchar_p,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
        c_float_p, c_uint_p, c_size_p,
    ]
    lib.ds_simplify.restype = c_void_p

    lib.ds_replay_forward.argtypes = [
        c_void_p, c_float_p, ctypes.c_size_t,
        c_float_p, c_uint_p, c_size_p,
    ]
    lib.ds_replay_forward.restype = ctypes.c_int

    lib.ds_backward.argtypes = [
        c_void_p, c_float_p, ctypes.c_size_t,
        c_float_p, c_float_p, ctypes.c_int,
    ]
    lib.ds_backward.restype = None

    lib.ds_history_destroy.argtypes = [c_void_p]
    lib.ds_history_destroy.restype = None

    lib.ds_history_pass_count.argtypes = [c_void_p]
    lib.ds_history_pass_count.restype = ctypes.c_size_t

    lib.ds_history_collapse_count.argtypes = [c_void_p]
    lib.ds_history_collapse_count.restype = ctypes.c_size_t

    lib.ds_clod_bake_create.argtypes = [
        c_float_p, ctypes.c_size_t, c_uint_p, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_size_t,
    ]
    lib.ds_clod_bake_create.restype = c_void_p

    lib.ds_clod_bake_destroy.argtypes = [c_void_p]
    lib.ds_clod_bake_destroy.restype = None

    lib.ds_clod_bake_vertex_count.argtypes = [c_void_p]
    lib.ds_clod_bake_vertex_count.restype = ctypes.c_size_t

    lib.ds_clod_bake_group_count.argtypes = [c_void_p]
    lib.ds_clod_bake_group_count.restype = ctypes.c_size_t

    lib.ds_clod_bake_group_meta.argtypes = [
        c_void_p, c_int_p, c_float_p, c_float_p, c_float_p,
        c_int_p, c_int_p, c_size_p,
    ]
    lib.ds_clod_bake_group_meta.restype = None

    lib.ds_clod_bake_group_total_indices.argtypes = [c_void_p, ctypes.c_size_t]
    lib.ds_clod_bake_group_total_indices.restype = ctypes.c_size_t

    lib.ds_clod_bake_group_clusters.argtypes = [
        c_void_p, ctypes.c_size_t, c_int_p, c_size_p, c_uint_p,
    ]
    lib.ds_clod_bake_group_clusters.restype = None

    lib.ds_clod_bake_get_snapshot.argtypes = [c_void_p, ctypes.c_size_t, c_float_p]
    lib.ds_clod_bake_get_snapshot.restype = ctypes.c_int

    lib.ds_clod_bake_chain_replay.argtypes = [c_void_p, c_float_p, c_float_p, c_float_p]
    lib.ds_clod_bake_chain_replay.restype = None

    lib.ds_clod_bake_chain_backward.argtypes = [
        c_void_p, c_float_p, c_float_p, c_size_p, c_float_p,
        ctypes.c_size_t, c_float_p, c_float_p,
    ]
    lib.ds_clod_bake_chain_backward.restype = None

    lib.ds_clod_bake_update_snapshots_and_errors.argtypes = [c_void_p, c_float_p]
    lib.ds_clod_bake_update_snapshots_and_errors.restype = None

    return lib


_LIB: Optional[ctypes.CDLL] = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def cuda_available() -> bool:
    return bool(get_lib().ds_cuda_available())


def _as_cpu_f32(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().to(device="cpu", dtype=torch.float32).numpy())


def _as_cpu_u32(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().to(device="cpu", dtype=torch.int64).numpy().astype(np.uint32))


def _f32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _u32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint))


def position_remap(positions: torch.Tensor) -> torch.Tensor:
    arr = _as_cpu_f32(positions)
    vcount = arr.shape[0]
    out = np.empty(vcount, dtype=np.uint32)
    get_lib().ds_position_remap(_f32_ptr(arr), vcount, _u32_ptr(out))
    return torch.from_numpy(out.astype(np.int64)).to(device=positions.device)


def simplify_error(
    pos_a: torch.Tensor,
    tri_a: torch.Tensor,
    pos_b: torch.Tensor,
    tri_b: torch.Tensor,
) -> float:
    pa = _as_cpu_f32(pos_a)
    pb = _as_cpu_f32(pos_b)
    ia = _as_cpu_u32(tri_a.reshape(-1))
    ib = _as_cpu_u32(tri_b.reshape(-1))
    return float(
        get_lib().ds_simplify_error(
            _f32_ptr(pa), pa.shape[0], _u32_ptr(ia), ia.size,
            _f32_ptr(pb), pb.shape[0], _u32_ptr(ib), ib.size,
        )
    )


class DiffSimpHistory:
    """RAII owner for an opaque diffsimp_History* handle."""

    def __init__(self, ptr: int):
        self.ptr = ptr
        self._lib = get_lib()

    @property
    def pass_count(self) -> int:
        return int(self._lib.ds_history_pass_count(self.ptr)) if self.ptr else 0

    @property
    def collapse_count(self) -> int:
        return int(self._lib.ds_history_collapse_count(self.ptr)) if self.ptr else 0

    def __del__(self):
        ptr = getattr(self, "ptr", 0)
        if ptr:
            self._lib.ds_history_destroy(ptr)
            self.ptr = 0


class _DiffSimpFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        positions: torch.Tensor,
        indices: torch.Tensor,
        target_vertex_count: int,
        target_index_count: int,
        vertex_lock: Optional[torch.Tensor],
        snap_to_survivor: int,
        use_cuda: bool,
        history_holder: Optional[List[DiffSimpHistory]],
    ):
        lib = get_lib()
        pos_np = _as_cpu_f32(positions)
        idx_np = _as_cpu_u32(indices.reshape(-1))
        vcount = pos_np.shape[0]
        icount = idx_np.size

        lock_np = None
        lock_ptr = ctypes.POINTER(ctypes.c_ubyte)()
        if vertex_lock is not None:
            lock_np = np.ascontiguousarray(vertex_lock.detach().cpu().numpy().astype(np.uint8))
            lock_ptr = lock_np.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))

        out_pos_np = np.empty_like(pos_np)
        out_idx_np = np.empty(icount, dtype=np.uint32)
        out_icount = ctypes.c_size_t(0)

        hptr = lib.ds_simplify(
            _f32_ptr(pos_np),
            vcount,
            _u32_ptr(idx_np),
            icount,
            lock_ptr,
            int(target_vertex_count),
            int(target_index_count),
            int(snap_to_survivor),
            1 if use_cuda else 0,
            _f32_ptr(out_pos_np),
            _u32_ptr(out_idx_np),
            ctypes.byref(out_icount),
        )
        history = DiffSimpHistory(hptr)
        if history_holder is not None:
            history_holder.append(history)

        n_out = int(out_icount.value)
        out_pos = torch.from_numpy(out_pos_np).to(device=positions.device, dtype=positions.dtype)
        out_tri = torch.from_numpy(out_idx_np[:n_out].reshape(-1, 3).astype(np.int64)).to(
            device=positions.device
        )

        ctx.history = history
        ctx.pos_np = pos_np
        ctx.vcount = vcount
        ctx.use_cuda = bool(use_cuda)
        ctx.in_device = positions.device
        ctx.in_dtype = positions.dtype
        ctx.mark_non_differentiable(out_tri)
        return out_pos, out_tri

    @staticmethod
    def backward(ctx, g_out_pos: torch.Tensor, g_out_tri: Optional[torch.Tensor]):
        if g_out_pos is None:
            return (None,) * 8
        g_out_np = _as_cpu_f32(g_out_pos)
        g_in_np = np.empty_like(ctx.pos_np)
        get_lib().ds_backward(
            ctx.history.ptr,
            _f32_ptr(ctx.pos_np),
            ctx.vcount,
            _f32_ptr(g_out_np),
            _f32_ptr(g_in_np),
            1 if ctx.use_cuda else 0,
        )
        g_in = torch.from_numpy(g_in_np).to(device=ctx.in_device, dtype=ctx.in_dtype)
        return g_in, None, None, None, None, None, None, None


class _DiffSimpReplayFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions: torch.Tensor, history: DiffSimpHistory, use_cuda: bool):
        pos_np = _as_cpu_f32(positions)
        vcount = pos_np.shape[0]
        # Allocate generous index buffer
        max_icount = max(3, len(pos_np) * 24)
        out_pos_np = np.empty_like(pos_np)
        out_idx_np = np.empty(max_icount, dtype=np.uint32)
        out_icount = ctypes.c_size_t(max_icount)

        ok = get_lib().ds_replay_forward(
            history.ptr,
            _f32_ptr(pos_np),
            vcount,
            _f32_ptr(out_pos_np),
            _u32_ptr(out_idx_np),
            ctypes.byref(out_icount),
        )
        if not ok:
            raise RuntimeError("ds_replay_forward failed")
        n_out = int(out_icount.value)
        out_pos = torch.from_numpy(out_pos_np).to(device=positions.device, dtype=positions.dtype)
        out_tri = torch.from_numpy(out_idx_np[:n_out].reshape(-1, 3).astype(np.int64)).to(
            device=positions.device
        )
        ctx.history = history
        ctx.pos_np = pos_np
        ctx.vcount = vcount
        ctx.use_cuda = bool(use_cuda)
        ctx.in_device = positions.device
        ctx.in_dtype = positions.dtype
        ctx.mark_non_differentiable(out_tri)
        return out_pos, out_tri

    @staticmethod
    def backward(ctx, g_out_pos: torch.Tensor, g_out_tri: Optional[torch.Tensor]):
        if g_out_pos is None:
            return None, None, None
        g_out_np = _as_cpu_f32(g_out_pos)
        g_in_np = np.empty_like(ctx.pos_np)
        get_lib().ds_backward(
            ctx.history.ptr,
            _f32_ptr(ctx.pos_np),
            ctx.vcount,
            _f32_ptr(g_out_np),
            _f32_ptr(g_in_np),
            1 if ctx.use_cuda else 0,
        )
        g_in = torch.from_numpy(g_in_np).to(device=ctx.in_device, dtype=ctx.in_dtype)
        return g_in, None, None


def diffsimp_simplify(
    positions: torch.Tensor,
    indices: torch.Tensor,
    target_vertex_count: int,
    target_index_count: int = 0,
    vertex_lock: Optional[torch.Tensor] = None,
    snap_to_survivor: int = 0,
    use_cuda: bool = True,
    return_history: bool = False,
):
    holder: List[DiffSimpHistory] = []
    out_pos, out_tri = _DiffSimpFunction.apply(
        positions,
        indices,
        target_vertex_count,
        target_index_count,
        vertex_lock,
        snap_to_survivor,
        use_cuda,
        holder,
    )
    if return_history:
        return out_pos, out_tri, holder[0]
    return out_pos, out_tri


def diffsimp_replay(
    positions: torch.Tensor,
    history: DiffSimpHistory,
    use_cuda: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _DiffSimpReplayFunction.apply(positions, history, use_cuda)


class _ClodChainReplayFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        base_positions: torch.Tensor,
        bake: "ClodBake",
        active_group_ids: np.ndarray,
    ) -> torch.Tensor:
        lib = get_lib()
        base_np = _as_cpu_f32(base_positions)
        G = bake.group_count
        V = bake.vertex_count

        all_snaps_np = np.empty((G, V, 3), dtype=np.float32)
        lib.ds_clod_bake_chain_replay(
            bake.ptr,
            _f32_ptr(base_np),
            _f32_ptr(all_snaps_np),
            ctypes.POINTER(ctypes.c_float)(),
        )

        active_ids_np = np.ascontiguousarray(active_group_ids, dtype=np.uintp)
        active_snaps_np = np.ascontiguousarray(all_snaps_np[active_ids_np])

        ctx.bake = bake
        ctx.base_np = base_np
        ctx.all_snaps_np = all_snaps_np
        ctx.active_ids_np = active_ids_np
        ctx.in_device = base_positions.device
        ctx.in_dtype = base_positions.dtype
        return torch.from_numpy(active_snaps_np).to(device=base_positions.device, dtype=base_positions.dtype)

    @staticmethod
    def backward(ctx, g_active_snaps: torch.Tensor):
        if g_active_snaps is None:
            return None, None, None
        g_active_np = _as_cpu_f32(g_active_snaps)
        g_base_np = np.empty_like(ctx.base_np)
        get_lib().ds_clod_bake_chain_backward(
            ctx.bake.ptr,
            _f32_ptr(ctx.base_np),
            _f32_ptr(ctx.all_snaps_np),
            ctx.active_ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
            _f32_ptr(g_active_np),
            ctx.active_ids_np.size,
            ctypes.POINTER(ctypes.c_float)(),
            _f32_ptr(g_base_np),
        )
        g_base = torch.from_numpy(g_base_np).to(device=ctx.in_device, dtype=ctx.in_dtype)
        return g_base, None, None


class ClodBake:
    """Baked clusterlod DAG + DiffSimp histories with differentiable chain replay."""

    def __init__(
        self,
        positions: torch.Tensor,
        indices: torch.Tensor,
        mode: str = "diffsimp",
        max_triangles: int = 128,
    ):
        mode_map = {"stock": 0, "diffsimp": 1, "snap": 2}
        if mode not in mode_map:
            raise ValueError(f"Unknown CLOD bake mode: {mode}")

        self._lib = get_lib()
        self.mode = mode
        pos_np = _as_cpu_f32(positions)
        idx_np = _as_cpu_u32(indices.reshape(-1))
        self.orig_positions_np = pos_np
        self.orig_indices_np = idx_np.reshape(-1, 3)

        self.ptr = self._lib.ds_clod_bake_create(
            _f32_ptr(pos_np),
            pos_np.shape[0],
            _u32_ptr(idx_np),
            idx_np.size,
            mode_map[mode],
            int(max_triangles),
        )
        if not self.ptr:
            raise RuntimeError("ds_clod_bake_create failed")

        self.vertex_count = int(self._lib.ds_clod_bake_vertex_count(self.ptr))
        self.group_count = int(self._lib.ds_clod_bake_group_count(self.ptr))
        self._load_meta_and_clusters()

    def __del__(self):
        ptr = getattr(self, "ptr", 0)
        if ptr:
            self._lib.ds_clod_bake_destroy(ptr)
            self.ptr = 0

    def _load_meta_and_clusters(self):
        G = self.group_count
        self.depths = np.empty(G, dtype=np.int32)
        self.errors = np.empty(G, dtype=np.float32)
        self.radii = np.empty(G, dtype=np.float32)
        self.centers = np.empty((G, 3), dtype=np.float32)
        self.has_snapshot = np.empty(G, dtype=np.int32)
        self.has_history = np.empty(G, dtype=np.int32)
        cluster_counts = np.empty(G, dtype=np.uintp)

        self._lib.ds_clod_bake_group_meta(
            self.ptr,
            self.depths.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            _f32_ptr(self.errors),
            _f32_ptr(self.radii),
            _f32_ptr(self.centers),
            self.has_snapshot.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            self.has_history.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            cluster_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
        )
        self.max_depth = int(self.depths.max()) if G > 0 else 0

        if not hasattr(self, "groups_clusters"):
            self.groups_clusters = []
            for g in range(G):
                c_count = int(cluster_counts[g])
                total_idx = int(self._lib.ds_clod_bake_group_total_indices(self.ptr, g))
                refined = np.empty(c_count, dtype=np.int32)
                counts = np.empty(c_count, dtype=np.uintp)
                flat = np.empty(total_idx, dtype=np.uint32)
                self._lib.ds_clod_bake_group_clusters(
                    self.ptr,
                    g,
                    refined.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    counts.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
                    _u32_ptr(flat),
                )
                clusters = []
                off = 0
                for ci in range(c_count):
                    cnt = int(counts[ci])
                    clusters.append((int(refined[ci]), flat[off : off + cnt].reshape(-1, 3).astype(np.int64)))
                    off += cnt
                self.groups_clusters.append(clusters)

    def update_snapshots_and_errors(self, base_positions: torch.Tensor):
        base_np = _as_cpu_f32(base_positions)
        self._lib.ds_clod_bake_update_snapshots_and_errors(self.ptr, _f32_ptr(base_np))
        self._load_meta_and_clusters()

    def get_snapshot_np(self, group_id: int) -> np.ndarray:
        out = np.empty((self.vertex_count, 3), dtype=np.float32)
        self._lib.ds_clod_bake_get_snapshot(self.ptr, int(group_id), _f32_ptr(out))
        return out

    def replay(self, base_positions: torch.Tensor, active_group_ids: Sequence[int]) -> torch.Tensor:
        ids_np = np.asarray(active_group_ids, dtype=np.uintp)
        return _ClodChainReplayFunction.apply(base_positions, self, ids_np)

    def depth_cut_spec(
        self,
        depth: int,
        device: torch.device,
    ) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build differentiable cut spec for a matched LOD depth.

        Returns:
            active_group_ids: (K,) group ids present at `depth`
            vert_slots: (V_cut,) long index into `0..K-1`
            vert_ids: (V_cut,) long index into `0..V-1`
            tris: (F_cut, 3) long triangle indices into `0..V_cut-1`
        So `cut_pos = active_snapshots[vert_slots, vert_ids]` is differentiable.
        """
        active_groups: List[int] = []
        vert_slots_list: List[np.ndarray] = []
        vert_ids_list: List[np.ndarray] = []
        tris_list: List[np.ndarray] = []
        vert_offset = 0

        for g in range(self.group_count):
            if int(self.depths[g]) != int(depth):
                continue
            g_tris = [tri for _, tri in self.groups_clusters[g] if tri.size > 0]
            if not g_tris:
                continue
            tri_cat = np.concatenate(g_tris, axis=0)
            uniq_v, inv = np.unique(tri_cat.reshape(-1), return_inverse=True)
            slot = len(active_groups)
            active_groups.append(g)
            vert_slots_list.append(np.full(uniq_v.shape[0], slot, dtype=np.int64))
            vert_ids_list.append(uniq_v.astype(np.int64))
            tris_list.append(inv.reshape(-1, 3).astype(np.int64) + vert_offset)
            vert_offset += uniq_v.shape[0]

        if not active_groups:
            return (
                np.empty((0,), dtype=np.uintp),
                torch.empty((0,), dtype=torch.long, device=device),
                torch.empty((0,), dtype=torch.long, device=device),
                torch.empty((0, 3), dtype=torch.long, device=device),
            )

        return (
            np.asarray(active_groups, dtype=np.uintp),
            torch.from_numpy(np.concatenate(vert_slots_list)).to(device=device),
            torch.from_numpy(np.concatenate(vert_ids_list)).to(device=device),
            torch.from_numpy(np.concatenate(tris_list, axis=0)).to(device=device),
        )

    def assemble_depth_cut(self, depth: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Non-differentiable assembly using stored bake snapshots (works for stock too)."""
        pos_list = []
        tri_list = []
        offset = 0
        for g in range(self.group_count):
            if int(self.depths[g]) != int(depth):
                continue
            g_tris = [tri for _, tri in self.groups_clusters[g] if tri.size > 0]
            if not g_tris:
                continue
            tri_cat = np.concatenate(g_tris, axis=0)
            uniq_v, inv = np.unique(tri_cat.reshape(-1), return_inverse=True)
            snap = self.get_snapshot_np(g)
            pos_list.append(snap[uniq_v])
            tri_list.append(inv.reshape(-1, 3).astype(np.int64) + offset)
            offset += uniq_v.shape[0]
        if not pos_list:
            return (
                torch.empty((0, 3), dtype=torch.float32, device=device),
                torch.empty((0, 3), dtype=torch.long, device=device),
            )
        pos = torch.from_numpy(np.concatenate(pos_list, axis=0)).to(device=device)
        tris = torch.from_numpy(np.concatenate(tri_list, axis=0)).to(device=device)
        return pos, tris

    def assemble_runtime_cut(
        self,
        eye: np.ndarray,
        proj: float,
        znear: float,
        threshold: float,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Assemble runtime screen-space threshold cut from stored bake snapshots."""
        diff = self.centers - eye[None, :]
        dist = np.linalg.norm(diff, axis=1) - self.radii
        denom = np.maximum(dist, znear)
        finite = self.errors < 1e20
        safe_err = np.where(finite, self.errors, np.float32(0.0))
        proj_errs = np.where(finite, safe_err / denom * (proj * 0.5), np.float32(1e30))

        pos_list = []
        tri_list = []
        offset = 0
        for g in range(self.group_count):
            if not (proj_errs[g] > threshold):
                continue
            selected = []
            for refined, tri in self.groups_clusters[g]:
                if tri.size == 0:
                    continue
                if refined < 0 or proj_errs[refined] <= threshold:
                    selected.append(tri)
            if not selected:
                continue
            tri_cat = np.concatenate(selected, axis=0)
            uniq_v, inv = np.unique(tri_cat.reshape(-1), return_inverse=True)
            snap = self.get_snapshot_np(g)
            pos_list.append(snap[uniq_v])
            tri_list.append(inv.reshape(-1, 3).astype(np.int64) + offset)
            offset += uniq_v.shape[0]

        if not pos_list:
            return (
                torch.empty((0, 3), dtype=torch.float32, device=device),
                torch.empty((0, 3), dtype=torch.long, device=device),
            )
        pos = torch.from_numpy(np.concatenate(pos_list, axis=0)).to(device=device)
        tris = torch.from_numpy(np.concatenate(tri_list, axis=0)).to(device=device)
        return pos, tris
