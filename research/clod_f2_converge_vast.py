#!/usr/bin/env python3
"""F2 CuRast timings for converge Q0 candidates on Vast RTX 3060."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

STORE = Path("/cursor/stores/bc-cdce8564-238c-402b-9083-03016f331f2e")
DOCS = STORE / "docs" / "autoresearch"
INTERNAL = STORE / "internal" / "autoresearch"
CURAST = Path("/agent/repos/CuRast")
SSH_KEY = Path.home() / ".ssh" / "id_ed25519_vast"
VASTAI = Path.home() / ".local" / "bin" / "vastai"

# Keep only thr=2 stock cfg0 (baseline) + cfg1 (Q0 recovery winner from CV-T97)
KEEP_PREFIXES = (
    "spot_stock_cfg0_thr2",
    "teapot_stock_cfg0_thr2",
    "bunny_stock_cfg0_thr2",
    "spot_stock_cfg1_thr2",
    "teapot_stock_cfg1_thr2",
    "bunny_stock_cfg1_thr2",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def vast(*args: str) -> str:
    key = os.environ.get("VAST_API_KEY")
    if not key:
        raise SystemExit("VAST_API_KEY missing")
    cmd = [str(VASTAI), "--api-key", key, *args]
    return subprocess.check_output(cmd, text=True)


def build_focused_cuts(src: Path, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    cuts = dest / "cuts"
    if cuts.exists():
        shutil.rmtree(cuts)
    cuts.mkdir(parents=True)
    src_cuts = src / "cuts" if (src / "cuts").is_dir() else src
    kept = []
    for pref in KEEP_PREFIXES:
        ok = True
        for suffix in (".json", ".pos.f32", ".idx.u32"):
            p = src_cuts / f"{pref}{suffix}"
            if not p.exists():
                print(f"missing {p}", file=sys.stderr)
                ok = False
                break
            shutil.copy2(p, cuts / p.name)
        if ok:
            kept.append(pref)
    man = {
        "schema": "clusterlod_cut_export/v1",
        "created_at": utc_now(),
        "note": "Converge F2: stock cfg0 baseline vs Q0 recovery cfg1 (ratio=0.505 spatial+error)",
        "cuts": kept,
        "winner_config": {
            "max_triangles": 128,
            "cluster_spatial": True,
            "cluster_fill_weight": 0.5,
            "cluster_split_factor": 4,
            "simplify_ratio": 0.505,
            "simplify_error_merge_previous": 2.5,
            "simplify_error_merge_additive": 0.3,
        },
    }
    (dest / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    print(f"focused cuts: {len(kept)} -> {dest}")
    return len(kept)


def pick_offer() -> int:
    out = vast(
        "search",
        "offers",
        "gpu_name=RTX_3060 num_gpus=1 cuda_max_good>=12.0 inet_down>=100 reliability>0.95 rentable=True",
        "-o",
        "dph_total",
        "--raw",
    )
    offers = json.loads(out)
    if not offers:
        raise SystemExit("no RTX 3060 offers")
    offer = offers[0]
    oid = int(offer.get("id") or offer.get("ask_contract_id"))
    print(f"picked offer {oid} dph={offer.get('dph_total')} gpu={offer.get('gpu_name')}")
    return oid


def ssh_base(inst: dict) -> list[str]:
    return [
        "ssh",
        "-i",
        str(SSH_KEY),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "UserKnownHostsFile=" + str(Path.home() / ".ssh" / "known_hosts_vast"),
        "-o",
        "ConnectTimeout=20",
        "-o",
        "ServerAliveInterval=15",
        "-p",
        str(inst["ssh_port"]),
        f"root@{inst['ssh_host']}",
    ]


def wait_running() -> tuple[int, dict]:
    create_out = vast(
        "create",
        "instance",
        str(pick_offer()),
        "--image",
        "nvidia/cuda:12.4.1-devel-ubuntu22.04",
        "--disk",
        "32",
        "--ssh",
        "--direct",
    )
    print("create:", "ok" if "success" in create_out else create_out[:200])
    time.sleep(3)
    iid = None
    for _ in range(90):
        insts = json.loads(vast("show", "instances", "--raw"))
        if not insts:
            time.sleep(5)
            continue
        inst = sorted(insts, key=lambda x: x.get("id", 0))[-1]
        iid = int(inst["id"])
        status = str(inst.get("actual_status") or "")
        print(f"instance {iid} status={status} ssh={inst.get('ssh_host')}:{inst.get('ssh_port')}")
        if status == "running" and inst.get("ssh_host"):
            return iid, inst
        time.sleep(5)
    raise SystemExit("instance not running")


def wait_ssh(inst: dict, attempts: int = 40) -> None:
    for i in range(attempts):
        try:
            subprocess.check_call(ssh_base(inst) + ["true"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            print(f"ssh ready after {i+1} attempt(s)")
            return
        except subprocess.CalledProcessError:
            print(f"ssh not ready ({i+1}/{attempts}); sleep 8s")
            time.sleep(8)
    raise SystemExit("ssh never ready")


def scp_to(inst: dict, local: Path, remote: str) -> None:
    subprocess.check_call(
        [
            "scp",
            "-i",
            str(SSH_KEY),
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "UserKnownHostsFile=" + str(Path.home() / ".ssh" / "known_hosts_vast"),
            "-P",
            str(inst["ssh_port"]),
            "-r",
            str(local),
            f"root@{inst['ssh_host']}:{remote}",
        ]
    )


def scp_from(inst: dict, remote: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        [
            "scp",
            "-i",
            str(SSH_KEY),
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "UserKnownHostsFile=" + str(Path.home() / ".ssh" / "known_hosts_vast"),
            "-P",
            str(inst["ssh_port"]),
            f"root@{inst['ssh_host']}:{remote}",
            str(local),
        ]
    )


def main() -> int:
    if not os.environ.get("VAST_API_KEY"):
        return 2
    if not SSH_KEY.exists():
        print("missing", SSH_KEY, file=sys.stderr)
        return 2

    src = INTERNAL / "cuts_cv_q0_f2" / "stock"
    focused = INTERNAL / "cuts_cv_f2_focused"
    n = build_focused_cuts(src, focused)
    if n < 6:
        print("expected 6 focused cuts", file=sys.stderr)
        return 1

    iid, inst = wait_running()
    log_path = INTERNAL / "vast_cv_f2_run.log"
    try:
        wait_ssh(inst)
        subprocess.check_call(
            ssh_base(inst)
            + [
                "mkdir -p /workspace/CuRast/tools /workspace && "
                "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake g++ >/tmp/apt.log 2>&1 || true"
            ]
        )
        tar_oracle = INTERNAL / "clusterlod_oracle_bundle.tgz"
        if not tar_oracle.exists():
            subprocess.check_call(["tar", "-C", str(CURAST / "tools"), "-czf", str(tar_oracle), "clusterlod_oracle"])
        cuts_tar = INTERNAL / "cuts_cv_f2_focused.tgz"
        subprocess.check_call(["tar", "-C", str(focused.parent), "-czf", str(cuts_tar), focused.name])
        scp_to(inst, tar_oracle, "/workspace/clusterlod_oracle_bundle.tgz")
        scp_to(inst, cuts_tar, "/workspace/cuts.tgz")
        run_remote = (
            "set -euo pipefail; "
            "tar -C /workspace/CuRast/tools -xzf /workspace/clusterlod_oracle_bundle.tgz; "
            "tar -C /workspace -xzf /workspace/cuts.tgz; "
            "CUTS=/workspace/cuts_cv_f2_focused; "
            "cd /workspace/CuRast; "
            "cmake -S tools/clusterlod_oracle -B build/clusterlod_oracle "
            "  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86; "
            "cmake --build build/clusterlod_oracle --target clusterlod_oracle -j$(nproc); "
            "./build/clusterlod_oracle/clusterlod_oracle --cuts-dir \"$CUTS\" "
            "  --out-json /workspace/curast_timings_cv.json --repeats 40 --warmup 8 --filter-thr 2; "
            "echo ORACLE_DONE"
        )
        with log_path.open("w") as logf:
            subprocess.check_call(ssh_base(inst) + [run_remote], stdout=logf, stderr=subprocess.STDOUT)
        out_json = DOCS / "curast_timings_f2_cv_rtx3060.json"
        scp_from(inst, "/workspace/curast_timings_cv.json", out_json)
        data = json.loads(out_json.read_text())
        data["round"] = 3
        data["pipeline_impl"] = data.get("pipeline_impl") or "standalone_atomic_depth"
        data["visbuffer_parity_note"] = (
            "Timings are standalone_atomic_depth (small-triangle Nanite-like proxy), "
            "NOT full 3-stage CuRast visbuffer."
        )
        data["fetched_at"] = utc_now()
        data["instance_id"] = iid
        data["n_cuts"] = len(data.get("timings") or [])
        data["q0_candidate"] = "stock_cfg1"
        data["q0_note"] = "cfg1 = spatial clustering + simplify_ratio 0.505 + error merge (2.5, 0.3); hard Q0 on multi-mesh"
        out_json.write_text(json.dumps(data, indent=2) + "\n")
        shutil.copy2(out_json, INTERNAL / out_json.name)
        print(f"wrote {out_json} n={data['n_cuts']}")
        # summarize ratios
        by = {t["cut_id"]: t for t in data.get("timings") or []}
        for mesh in ("spot", "teapot", "bunny"):
            b = by.get(f"{mesh}_stock_cfg0_thr2")
            c = by.get(f"{mesh}_stock_cfg1_thr2")
            if b and c:
                print(
                    f"{mesh}: cfg0={b.get('full_frame_ms'):.4f} cfg1={c.get('full_frame_ms'):.4f} "
                    f"ratio={c.get('full_frame_ms')/b.get('full_frame_ms'):.4f}"
                )
        return 0
    finally:
        try:
            subprocess.check_call(
                [str(VASTAI), "--api-key", os.environ["VAST_API_KEY"], "destroy", "instance", str(iid), "-y"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
            )
            print(f"destroyed instance {iid}")
        except Exception as e:
            print(f"destroy failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
