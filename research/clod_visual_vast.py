#!/usr/bin/env python3
"""Rent Vast RTX 3060, time mid-distance visual-validation cuts, destroy instance."""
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
INTERNAL = STORE / "internal" / "autoresearch" / "visual-validation"
DOCS = STORE / "docs" / "autoresearch" / "visual-validation"
CURAST = Path("/agent/repos/CuRast")
SSH_KEY = Path.home() / ".ssh" / "id_ed25519_vast"
VASTAI = Path.home() / ".local" / "bin" / "vastai"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def vast(*args: str) -> str:
    key = os.environ.get("VAST_API_KEY")
    if not key:
        raise SystemExit("VAST_API_KEY missing")
    return subprocess.check_output([str(VASTAI), "--api-key", key, *args], text=True)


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


def wait_running(iid: int) -> dict:
    for i in range(90):
        insts = json.loads(vast("show", "instances", "--raw"))
        inst = next((x for x in insts if int(x.get("id", -1)) == iid), None)
        if not inst:
            time.sleep(5)
            continue
        status = inst.get("actual_status") or inst.get("status")
        print(f"instance {iid} status={status} ssh={inst.get('ssh_host')}:{inst.get('ssh_port')}")
        if status == "running" and inst.get("ssh_host"):
            return inst
        time.sleep(5)
    raise SystemExit("instance never running")


def wait_ssh(inst: dict, attempts: int = 40) -> None:
    for i in range(attempts):
        try:
            subprocess.check_call(ssh_base(inst) + ["true"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            print(f"ssh ready after {i+1} attempt(s)")
            return
        except Exception:
            print(f"ssh not ready ({i+1}/{attempts}); sleep 8s")
            time.sleep(8)
    raise SystemExit("ssh never ready")


def scp_to(inst: dict, local: Path, remote: str) -> None:
    cmd = [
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
    subprocess.check_call(cmd)


def scp_from(inst: dict, remote: str, local: Path) -> None:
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
        str(inst["ssh_port"]),
        f"root@{inst['ssh_host']}:{remote}",
        str(local),
    ]
    subprocess.check_call(cmd)


def main() -> int:
    if not os.environ.get("VAST_API_KEY"):
        print("VAST_API_KEY missing", file=sys.stderr)
        return 2
    if not SSH_KEY.exists():
        print("SSH key missing", SSH_KEY, file=sys.stderr)
        return 2

    cuts = INTERNAL / "cuts_mid_d04"
    if not (cuts / "manifest.json").exists():
        print("missing cuts", cuts, file=sys.stderr)
        return 1

    # Ensure CuRast oracle branch files present
    oracle = CURAST / "tools" / "clusterlod_oracle"
    if not oracle.exists():
        print("checkout CuRast oracle branch first", file=sys.stderr)
        return 1

    offer = pick_offer()
    create_out = vast(
        "create",
        "instance",
        str(offer),
        "--image",
        "nvidia/cuda:12.4.1-devel-ubuntu22.04",
        "--disk",
        "40",
        "--ssh",
        "--direct",
    )
    print("create:", "ok" if "success" in create_out else create_out[:200])
    time.sleep(3)
    insts = json.loads(vast("show", "instances", "--raw"))
    iid = int(sorted(insts, key=lambda x: x.get("id", 0))[-1]["id"])
    inst = wait_running(iid)
    log_path = INTERNAL / "vast_visual_run.log"
    try:
        wait_ssh(inst)
        subprocess.check_call(
            ssh_base(inst)
            + [
                "mkdir -p /workspace/CuRast/tools /workspace && apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake g++ >/tmp/apt.log 2>&1 || true"
            ]
        )
        tar_oracle = INTERNAL / "clusterlod_oracle_bundle.tgz"
        subprocess.check_call(["tar", "-C", str(CURAST / "tools"), "-czf", str(tar_oracle), "clusterlod_oracle"])
        cuts_tar = INTERNAL / "cuts_mid_d04.tgz"
        subprocess.check_call(["tar", "-C", str(cuts.parent), "-czf", str(cuts_tar), cuts.name])
        scp_to(inst, tar_oracle, "/workspace/clusterlod_oracle_bundle.tgz")
        scp_to(inst, cuts_tar, "/workspace/cuts.tgz")
        run_remote = (
            "set -euo pipefail; "
            "tar -C /workspace/CuRast/tools -xzf /workspace/clusterlod_oracle_bundle.tgz; "
            "tar -C /workspace -xzf /workspace/cuts.tgz; "
            "cd /workspace/CuRast; "
            "cmake -S tools/clusterlod_oracle -B build/clusterlod_oracle "
            "  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86; "
            "cmake --build build/clusterlod_oracle --target clusterlod_oracle -j$(nproc); "
            "./build/clusterlod_oracle/clusterlod_oracle --cuts-dir /workspace/cuts_mid_d04 "
            "  --out-json /workspace/curast_timings_visual.json --repeats 30 --warmup 5; "
            "echo ORACLE_DONE"
        )
        with log_path.open("w") as logf:
            subprocess.check_call(ssh_base(inst) + [run_remote], stdout=logf, stderr=subprocess.STDOUT)
        out_json = INTERNAL / "curast_timings_visual_rtx3060.json"
        scp_from(inst, "/workspace/curast_timings_visual.json", out_json)
        data = json.loads(out_json.read_text())
        data["pipeline_impl"] = data.get("pipeline_impl") or "standalone_atomic_depth"
        data["timing_label"] = "standalone_atomic_depth (not full 3-stage visbuffer)"
        data["visbuffer_parity_note"] = (
            "Timings are standalone_atomic_depth proxy, NOT full CuRast visbuffer."
        )
        data["fetched_at"] = utc_now()
        data["instance_id"] = iid
        data["n_cuts"] = len(data.get("timings") or [])
        data["suite"] = "visual-validation-mid-distance-d04"
        out_json.write_text(json.dumps(data, indent=2) + "\n")
        DOCS.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_json, DOCS / out_json.name)
        print(f"wrote {out_json} n_timings={data['n_cuts']}")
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
