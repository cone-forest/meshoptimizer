#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Appendix C.2.3 PyTorch autograd replay of a fixed simplification history."""

from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError as exc:
    print(f"PyTorch is required for replay: {exc}", file=sys.stderr)
    sys.exit(1)

HISTORY_MAGIC = b"DSHIST01"
HISTORY_VERSION = 2
ETA = 1e-6

PLACEMENT_REGULARIZED = 0
PLACEMENT_EDGE_SEGMENT = 1
PLACEMENT_MIDPOINT = 2

CLAMP_NONE = 0
CLAMP_INTERIOR = 1
CLAMP_START = 2
CLAMP_END = 3


@dataclass
class Collapse:
    i: int
    j: int
    survivor: int
    removed: int
    placement: int
    clamp: int
    k_e: int


@dataclass
class Round:
    collapses: list[Collapse]


@dataclass
class Pass:
    indices: np.ndarray
    input_positions: np.ndarray
    mean_area: float
    rounds: list[Round]


@dataclass
class HistoryDump:
    vertex_count: int
    positions0: np.ndarray
    indices0: np.ndarray
    locks: np.ndarray
    passes: list[Pass]
    eta: float = ETA


def _read_exact(f, nbytes: int) -> bytes:
    data = f.read(nbytes)
    if len(data) != nbytes:
        raise ValueError("unexpected EOF while reading history")
    return data


def load_history(path: Path) -> HistoryDump:
    with path.open("rb") as f:
        magic = _read_exact(f, 8)
        if magic != HISTORY_MAGIC:
            raise ValueError(f"bad history magic {magic!r}")
        (version,) = struct.unpack("<I", _read_exact(f, 4))
        if version not in (1, HISTORY_VERSION):
            raise ValueError(f"unsupported history version {version}")
        vertex_count, index_count0, pass_count = struct.unpack("<III", _read_exact(f, 12))
        if version >= 2:
            (eta,) = struct.unpack("<f", _read_exact(f, 4))
        else:
            eta = ETA
        positions0 = np.frombuffer(_read_exact(f, vertex_count * 3 * 4), dtype="<f4").reshape(
            vertex_count, 3
        )
        indices0 = np.frombuffer(_read_exact(f, index_count0 * 4), dtype="<u4")
        locks = np.frombuffer(_read_exact(f, vertex_count), dtype=np.uint8)

        passes: list[Pass] = []
        for _ in range(pass_count):
            (pass_index_count,) = struct.unpack("<I", _read_exact(f, 4))
            pass_positions = np.frombuffer(_read_exact(f, vertex_count * 3 * 4), dtype="<f4").reshape(
                vertex_count, 3
            )
            pass_indices = np.frombuffer(_read_exact(f, pass_index_count * 4), dtype="<u4")
            (mean_area,) = struct.unpack("<f", _read_exact(f, 4))
            (round_count,) = struct.unpack("<I", _read_exact(f, 4))
            rounds: list[Round] = []
            for _ in range(round_count):
                (collapse_count,) = struct.unpack("<I", _read_exact(f, 4))
                collapses: list[Collapse] = []
                for _ in range(collapse_count):
                    i, j, survivor, removed = struct.unpack("<IIII", _read_exact(f, 16))
                    placement, clamp, k_e, _pad = struct.unpack("BBBB", _read_exact(f, 4))
                    collapses.append(
                        Collapse(
                            int(i),
                            int(j),
                            int(survivor),
                            int(removed),
                            int(placement),
                            int(clamp),
                            int(k_e),
                        )
                    )
                rounds.append(Round(collapses))
            passes.append(
                Pass(
                    indices=pass_indices,
                    input_positions=pass_positions,
                    mean_area=float(mean_area),
                    rounds=rounds,
                )
            )

    return HistoryDump(
        vertex_count=int(vertex_count),
        positions0=positions0,
        indices0=indices0,
        locks=locks,
        passes=passes,
        eta=float(eta),
    )


@dataclass
class Quadric:
  # Symmetric 3x3 + linear + scalar, all torch scalars in one tensor or separate
    parts: torch.Tensor  # shape (10,): a00,a01,a02,a11,a12,a22,b0,b1,b2,c

    @staticmethod
    def zeros(dtype: torch.dtype, device) -> "Quadric":
        return Quadric(torch.zeros(10, dtype=dtype, device=device))

    def clone(self) -> "Quadric":
        return Quadric(self.parts.clone())


def quadric_add(a: Quadric, b: Quadric) -> Quadric:
    return Quadric(a.parts + b.parts)


def quadric_blocks(q: Quadric) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p = q.parts
    A = torch.stack(
        [
            torch.stack([p[0], p[1], p[2]]),
            torch.stack([p[1], p[3], p[4]]),
            torch.stack([p[2], p[4], p[5]]),
        ]
    )
    b = torch.stack([p[6], p[7], p[8]])
    c = p[9]
    return A, b, c


def face_quadric(vi: torch.Tensor, vj: torch.Tensor, vk: torch.Tensor, mean_area: float) -> Quadric | None:
    ej = vj - vi
    ek = vk - vi
    s = torch.linalg.cross(ej, ek)
    slen = torch.linalg.norm(s)
    if slen.item() == 0.0:
        return None
    n = s / slen
    d = -torch.dot(n, vi)
    w = slen / (2.0 * mean_area)
    a00 = w * n[0] * n[0]
    a01 = w * n[0] * n[1]
    a02 = w * n[0] * n[2]
    a11 = w * n[1] * n[1]
    a12 = w * n[1] * n[2]
    a22 = w * n[2] * n[2]
    b0 = w * d * n[0]
    b1 = w * d * n[1]
    b2 = w * d * n[2]
    c = w * d * d
    return Quadric(torch.stack([a00, a01, a02, a11, a12, a22, b0, b1, b2, c]))


def accumulate_quadrics(
    V: torch.Tensor,
    indices: np.ndarray,
    vertex_count: int,
    mean_area: float,
) -> list[Quadric]:
    dtype = V.dtype
    device = V.device
    qs = [Quadric.zeros(dtype, device) for _ in range(vertex_count)]
    for t in range(0, len(indices), 3):
        i, j, k = int(indices[t]), int(indices[t + 1]), int(indices[t + 2])
        kf = face_quadric(V[i], V[j], V[k], mean_area)
        if kf is None:
            continue
        qs[i] = quadric_add(qs[i], kf)
        qs[j] = quadric_add(qs[j], kf)
        qs[k] = quadric_add(qs[k], kf)
    return qs


def place_edge_apply(
    vi: torch.Tensor,
    vj: torch.Tensor,
    Qi: Quadric,
    Qj: Quadric,
    placement: int,
    clamp: int,
    k_e: int,
    eta: float = ETA,
) -> torch.Tensor:
    Qe = quadric_add(Qi, Qj)
    A, b, _c = quadric_blocks(Qe)

    if placement == PLACEMENT_REGULARIZED:
        ke = min(int(k_e), 2)
        lam = eta * torch.abs(A[ke, ke])
        M = A.clone()
        M[0, 0] = M[0, 0] + lam
        M[1, 1] = M[1, 1] + lam
        M[2, 2] = M[2, 2] + lam
        rhs = -b
        return torch.linalg.solve(M, rhs.unsqueeze(-1)).squeeze(-1)

    if placement == PLACEMENT_EDGE_SEGMENT:
        if clamp == CLAMP_START:
            return vi
        if clamp == CLAMP_END:
            return vj
        delta = vj - vi
        Ad = A @ delta
        rho = torch.dot(delta, Ad)
        Avi = A @ vi
        Avib = Avi + b
        alpha = -torch.dot(delta, Avib) / rho
        return vi + alpha * delta

    return 0.5 * (vi + vj)


def replay_autograd(history: HistoryDump, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.device("cpu")
    V0 = torch.tensor(history.positions0, dtype=dtype, device=device, requires_grad=True)
    V = V0

    for pass_data in history.passes:
        quadrics = accumulate_quadrics(V, pass_data.indices, history.vertex_count, pass_data.mean_area)
        for round_data in pass_data.rounds:
            Q_snap = [q.clone() for q in quadrics]
            updates: list[tuple[int, torch.Tensor, Collapse]] = []
            for col in round_data.collapses:
                vi = V[col.i]
                vj = V[col.j]
                ve = place_edge_apply(
                    vi,
                    vj,
                    Q_snap[col.i],
                    Q_snap[col.j],
                    col.placement,
                    col.clamp,
                    col.k_e,
                    history.eta,
                )
                updates.append((col.survivor, ve, col))

            if updates:
                new_V = V.clone()
                for survivor, ve, _ in updates:
                    idx = torch.tensor([survivor], dtype=torch.long, device=V.device)
                    new_V = new_V.index_copy(0, idx, ve.unsqueeze(0))
                V = new_V

            for _survivor, _ve, col in updates:
                quadrics[col.survivor] = quadric_add(Q_snap[col.i], Q_snap[col.j])
                quadrics[col.removed] = Quadric.zeros(dtype, device)

    return V, V0


def main() -> int:
    parser = argparse.ArgumentParser(description="DiffSimp PyTorch history replay")
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--gout", type=Path, required=True)
    parser.add_argument("--gin", type=Path, required=True)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    args = parser.parse_args()

    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    hist = load_history(args.history)

    g_raw = args.gout.read_bytes()
    elem = 8 if args.dtype == "float64" else 4
    expected = hist.vertex_count * 3 * elem
    if len(g_raw) != expected:
        # gout from tests is always float32; promote when using float64 replay.
        if args.dtype == "float64" and len(g_raw) == hist.vertex_count * 3 * 4:
            g_np = np.frombuffer(g_raw, dtype="<f4").astype(np.float64)
        else:
            raise ValueError(f"gout size {len(g_raw)} != {expected}")
    else:
        g_np = np.frombuffer(g_raw, dtype="<f8" if elem == 8 else "<f4")

    V_out, V0 = replay_autograd(hist, dtype)
    g_out = torch.tensor(g_np, dtype=dtype).reshape(hist.vertex_count, 3)
    loss = (g_out * V_out).sum()
    loss.backward()

    grad = V0.grad
    if grad is None:
        raise RuntimeError("no gradient computed")

    gin_np = grad.detach().cpu().numpy().astype(np.float32 if elem == 4 else np.float64)
    args.gin.write_bytes(gin_np.tobytes())
    return 0


if __name__ == "__main__":
    sys.exit(main())