#!/usr/bin/env python3
"""Rent Vast RTX 3060, run CuRast clusterlod_oracle on exported cuts, destroy instance.

Requires VAST_API_KEY. Labels timings as pipeline_impl=standalone_atomic_depth.
Optionally notes full 3-stage visbuffer parity gap.
"""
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
MESHOPT = Path("/agent/repos/meshoptimizer")
SSH_KEY = Path.home() / ".ssh" / "id_ed25519_vast"
VASTAI = Path.home() / ".local" / "bin" / "vastai"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def vast(*args: str) -> str:
    key = os.environ.get("VAST_API_KEY")
    if not key:
        raise SystemExit("VAST_API_KEY missing")
    cmd = [str(VASTAI), "--api-key", key, *args]
    return subprocess.check_output(cmd, text=True)


def merge_cut_exports(src_dirs: list[Path], dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    cuts = dest / "cuts"
    cuts.mkdir(exist_ok=True)
    manifests = []
    n = 0
    for src in src_dirs:
        man = src / "manifest.json"
        if not man.exists():
            print(f"skip missing manifest {man}", file=sys.stderr)
            continue
        data = json.loads(man.read_text())
        manifests.append(data)
        for item in data.get("cuts") or data.get("entries") or []:
            # Support both list-of-ids and list-of-objects (manifest uses "id")
            if isinstance(item, str):
                cut_id = item
            else:
                cut_id = item.get("id") or item.get("cut_id")
            if not cut_id:
                continue
            for suffix in (".json", ".pos.f32", ".idx.u32"):
                # Prefer paths from manifest when present
                rel = None
                if isinstance(item, dict):
                    if suffix == ".json":
                        rel = item.get("json")
                    elif suffix == ".pos.f32":
                        rel = item.get("positions")
                    elif suffix == ".idx.u32":
                        rel = item.get("indices")
                candidates = []
                if rel:
                    candidates.append(src / rel)
                candidates.extend([src / "cuts" / f"{cut_id}{suffix}", src / f"{cut_id}{suffix}"])
                for candidate in candidates:
                    if candidate.exists():
                        shutil.copy2(candidate, cuts / f"{cut_id}{suffix}")
                        break
            n += 1
    # Prefer schema from first; list all cut files present
    cut_ids = sorted({p.stem for p in cuts.glob("*.json")})
    out_man = {
        "schema": "clusterlod_cut_export/v1",
        "created_at": utc_now(),
        "source_manifests": [str(s) for s in src_dirs],
        "cuts": cut_ids,
        "note": "Merged round-two F2 multi-mesh export for CuRast oracle",
    }
    (dest / "manifest.json").write_text(json.dumps(out_man, indent=2) + "\n")
    print(f"merged {len(cut_ids)} cuts into {dest}")
    return len(cut_ids)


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
    # Prefer cheaper reliable
    offer = offers[0]
    oid = offer.get("id") or offer.get("ask_contract_id")
    print(f"picked offer {oid} dph={offer.get('dph_total')} gpu={offer.get('gpu_name')}")
    return int(oid)


def create_instance(offer_id: int) -> int:
    out = vast(
        "create",
        "instance",
        str(offer_id),
        "--image",
        "nvidia/cuda:12.4.1-devel-ubuntu22.04",
        "--disk",
        "32",
        "--ssh",
        "--direct",
        "--raw",
    )
    print(out)
    data = json.loads(out) if out.strip().startswith("{") else {}
    # Fallback: parse show instances
    for _ in range(60):
        time.sleep(5)
        raw = vast("show", "instances", "--raw")
        insts = json.loads(raw)
        for inst in insts:
            status = str(inst.get("actual_status") or inst.get("status") or "")
            if status.lower() in ("running", "created", "loading", "starting"):
                iid = int(inst["id"])
                if status.lower() == "running" and inst.get("ssh_host"):
                    return iid
                print(f"waiting instance {iid} status={status}")
        if data.get("new_contract"):
            pass
    raise SystemExit("instance did not become running")


def wait_running(iid: int) -> dict:
    for _ in range(90):
        raw = vast("show", "instances", "--raw")
        for inst in json.loads(raw):
            if int(inst["id"]) != iid:
                continue
            status = str(inst.get("actual_status") or "")
            print(f"instance {iid} status={status} ssh={inst.get('ssh_host')}:{inst.get('ssh_port')}")
            if status == "running" and inst.get("ssh_host"):
                return inst
        time.sleep(5)
    raise SystemExit(f"instance {iid} not running")


def ssh_base(inst: dict) -> list[str]:
    host = inst["ssh_host"]
    port = str(inst["ssh_port"])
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
        port,
        f"root@{host}",
    ]


def wait_ssh(inst: dict, attempts: int = 40) -> None:
    """SSH can lag 'running' status on Vast; retry until a trivial command works."""
    last = None
    for i in range(attempts):
        try:
            subprocess.check_call(ssh_base(inst) + ["true"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            print(f"ssh ready after {i+1} attempt(s)")
            return
        except subprocess.CalledProcessError as e:
            last = e
            print(f"ssh not ready ({i+1}/{attempts}); sleep 8s")
            time.sleep(8)
    raise SystemExit(f"ssh never became ready: {last}")


def scp_to(inst: dict, local: Path, remote: str) -> None:
    host = inst["ssh_host"]
    port = str(inst["ssh_port"])
    cmd = [
        "scp",
        "-i",
        str(SSH_KEY),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "UserKnownHostsFile=" + str(Path.home() / ".ssh" / "known_hosts_vast"),
        "-P",
        port,
        "-r",
        str(local),
        f"root@{host}:{remote}",
    ]
    subprocess.check_call(cmd)


def scp_from(inst: dict, remote: str, local: Path) -> None:
    host = inst["ssh_host"]
    port = str(inst["ssh_port"])
    local.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "scp",
        "-i",
        str(SSH_KEY),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "UserKnownHostsFile=" + str(Path.home() / ".ssh" / "known_hosts_vast"),
        "-P",
        port,
        f"root@{host}:{remote}",
        str(local),
    ]
    subprocess.check_call(cmd)


def main() -> int:
    if not os.environ.get("VAST_API_KEY"):
        print("VAST_API_KEY missing — skip F2 GPU", file=sys.stderr)
        return 2
    if not SSH_KEY.exists():
        print("SSH key missing", SSH_KEY, file=sys.stderr)
        return 2

    stock = INTERNAL / "cuts_r2_f2_multi" / "stock"
    diff = INTERNAL / "cuts_r2_f2_multi" / "diffsimp"
    merged = INTERNAL / "cuts_r2_f2_merged"
    n = merge_cut_exports([stock, diff], merged)
    if n == 0:
        print("no cuts to time", file=sys.stderr)
        return 1

    offer = pick_offer()
    # create may return immediately
    create_out = vast(
        "create",
        "instance",
        str(offer),
        "--image",
        "nvidia/cuda:12.4.1-devel-ubuntu22.04",
        "--disk",
        "32",
        "--ssh",
        "--direct",
    )
    # Avoid printing API keys from create payload
    print("create: ok" if "success" in create_out else f"create: {create_out[:200]}")
    # Find newest instance
    time.sleep(3)
    insts = json.loads(vast("show", "instances", "--raw"))
    if not insts:
        raise SystemExit("no instances after create")
    iid = int(sorted(insts, key=lambda x: x.get("id", 0))[-1]["id"])
    inst = wait_running(iid)
    log_path = INTERNAL / "vast_r2_f2_run.log"
    try:
        wait_ssh(inst)
        # remote prep — upload only the ~1MB oracle tree (not the full CuRast checkout)
        remote_cmd = " && ".join(
            [
                "mkdir -p /workspace/CuRast/tools /workspace",
                "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake g++ >/tmp/apt.log 2>&1 || true",
            ]
        )
        subprocess.check_call(ssh_base(inst) + [remote_cmd])
        # Tar the oracle for a fast single-stream upload
        tar_path = INTERNAL / "clusterlod_oracle_bundle.tgz"
        subprocess.check_call(
            ["tar", "-C", str(CURAST / "tools"), "-czf", str(tar_path), "clusterlod_oracle"],
        )
        cuts_tar = INTERNAL / "cuts_r2_f2_merged.tgz"
        subprocess.check_call(["tar", "-C", str(merged.parent), "-czf", str(cuts_tar), merged.name])
        scp_to(inst, tar_path, "/workspace/clusterlod_oracle_bundle.tgz")
        scp_to(inst, cuts_tar, "/workspace/cuts.tgz")
        run_remote = (
            "set -euo pipefail; "
            "tar -C /workspace/CuRast/tools -xzf /workspace/clusterlod_oracle_bundle.tgz; "
            "tar -C /workspace -xzf /workspace/cuts.tgz; "
            "CUTS=/workspace/cuts_r2_f2_merged; "
            "cd /workspace/CuRast; "
            "cmake -S tools/clusterlod_oracle -B build/clusterlod_oracle "
            "  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86; "
            "cmake --build build/clusterlod_oracle --target clusterlod_oracle -j$(nproc); "
            "./build/clusterlod_oracle/clusterlod_oracle --cuts-dir \"$CUTS\" "
            "  --out-json /workspace/curast_timings_r2.json --repeats 30 --warmup 5 --filter-thr 2; "
            "echo ORACLE_DONE"
        )
        with log_path.open("w") as logf:
            subprocess.check_call(ssh_base(inst) + [run_remote], stdout=logf, stderr=subprocess.STDOUT)
        out_json = DOCS / "curast_timings_f2_r2_rtx3060.json"
        scp_from(inst, "/workspace/curast_timings_r2.json", out_json)
        # annotate
        data = json.loads(out_json.read_text())
        data["round"] = 2
        data["pipeline_impl"] = data.get("pipeline_impl") or "standalone_atomic_depth"
        data["visbuffer_parity_note"] = (
            "Timings are standalone_atomic_depth (small-triangle Nanite-like proxy), "
            "NOT full 3-stage CuRast visbuffer. Full parity deferred; label all comparisons accordingly."
        )
        data["fetched_at"] = utc_now()
        data["instance_id"] = iid
        data["n_cuts"] = len(data.get("timings") or [])
        out_json.write_text(json.dumps(data, indent=2) + "\n")
        shutil.copy2(out_json, INTERNAL / out_json.name)
        print(f"wrote {out_json} n_timings={data['n_cuts']}")
        return 0
    finally:
        try:
            # Destroy without dumping secrets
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
