#!/usr/bin/env python3
"""F2 CuRast timings for converge pass-2 candidates on Vast RTX 3060."""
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

# cfg0 stock/diffsimp defaults; cfg1 mild split2; cfg5 heavy Q0 island; plus DiffSimp cfg1
KEEP_PREFIXES = (
    # stock from bridge/multi exports — filled dynamically
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def vast(*args: str) -> str:
    key = os.environ.get("VAST_API_KEY")
    if not key:
        raise SystemExit("VAST_API_KEY missing")
    cmd = [str(VASTAI), "--api-key", key, *args]
    return subprocess.check_output(cmd, text=True)


def build_focused_cuts(dest: Path) -> list[str]:
    """Assemble a compact F2 set with remapped cfg ids.

    stock:
      cfg0 = default
      cfg1 = bridge split2 multi-Q0 best (fill0.3, mp2.25) if present else multi mild
      cfg2 = heavy Q0 island (split4, mp2.5)
      cfg3 = mesh-adaptive portfolio (per-mesh knobs; same cfg id across meshes)
    diffsimp:
      cfg0 = default
      cfg1 = R2-like + mild merge multi-Q0 (proxy-worse mean)
    """
    dest.mkdir(parents=True, exist_ok=True)
    cuts = dest / "cuts"
    if cuts.exists():
        shutil.rmtree(cuts)
    cuts.mkdir(parents=True)

    bridge = INTERNAL / "cuts_cv2_bridge" / "stock" / "cuts"
    multi = INTERNAL / "cuts_cv2_multi" / "stock" / "cuts"
    adaptive = INTERNAL / "cuts_cv2_adaptive_portfolio" / "merged" / "cuts"
    diffsimp = INTERNAL / "cuts_cv2_diffsimp_multi" / "diffsimp" / "cuts"
    legacy = INTERNAL / "cuts_cv_q0_f2" / "stock" / "cuts"

    # Discover bridge best cfg id from raw run
    bridge_cfg = None
    raw = INTERNAL / "raw_runs" / "CV2-T42-split2-bridge-multi.json"
    if raw.exists():
        data = json.loads(raw.read_text())
        best = None
        for c in data.get("candidates") or []:
            if not c.get("accepted") or c.get("id") == 0:
                continue
            cut = c.get("score_mean_cut_tris_thr2")
            cfg = c.get("config") or {}
            if float(cfg.get("cluster_split_factor") or 99) != 2.0:
                continue
            if best is None or (cut is not None and cut < best[0]):
                best = (cut, c.get("id"), cfg)
        if best:
            bridge_cfg = int(best[1])
            print(f"bridge winner cfg{bridge_cfg} mean_cut={best[0]} cfg={best[2]}")

    def copy_remap(src_dir: Path, mesh: str, method: str, src_id: int, dst_id: int) -> bool:
        src_stem = f"{mesh}_{method}_cfg{src_id}_thr2"
        dst_stem = f"{mesh}_{method}_cfg{dst_id}_thr2"
        for suf in (".json", ".pos.f32", ".idx.u32"):
            sp = src_dir / f"{src_stem}{suf}"
            if not sp.exists():
                return False
        for suf in (".json", ".pos.f32", ".idx.u32"):
            sp = src_dir / f"{src_stem}{suf}"
            dp = cuts / f"{dst_stem}{suf}"
            if suf == ".json":
                d = json.loads(sp.read_text())
                d["config_id"] = dst_id
                d["positions_file"] = f"cuts/{dst_stem}.pos.f32"
                d["indices_file"] = f"cuts/{dst_stem}.idx.u32"
                dp.write_text(json.dumps(d, indent=2) + "\n")
            else:
                shutil.copy2(sp, dp)
        return True

    kept = []
    meshes = ("spot", "teapot", "bunny")

    # stock cfg0 from multi or legacy
    for mesh in meshes:
        ok = False
        for src in (multi, legacy, bridge):
            if src.is_dir() and copy_remap(src, mesh, "stock", 0, 0):
                ok = True
                break
        if ok:
            kept.append(f"{mesh}_stock_cfg0_thr2")

    # stock cfg1 = bridge winner
    if bridge_cfg is not None and bridge.is_dir():
        for mesh in meshes:
            if copy_remap(bridge, mesh, "stock", bridge_cfg, 1):
                kept.append(f"{mesh}_stock_cfg1_thr2")

    # stock cfg2 = heavy island from multi (id 5) or legacy cfg1
    for mesh in meshes:
        ok = False
        if multi.is_dir() and copy_remap(multi, mesh, "stock", 5, 2):
            ok = True
        elif legacy.is_dir() and copy_remap(legacy, mesh, "stock", 1, 2):
            ok = True
        if ok:
            kept.append(f"{mesh}_stock_cfg2_thr2")

    # stock cfg3 = adaptive portfolio
    if adaptive.is_dir():
        for mesh in meshes:
            if copy_remap(adaptive, mesh, "stock", 1, 3):
                kept.append(f"{mesh}_stock_cfg3_thr2")

    # diffsimp cfg0 + cfg1
    if diffsimp.is_dir():
        for mesh in meshes:
            if copy_remap(diffsimp, mesh, "diffsimp", 0, 0):
                kept.append(f"{mesh}_diffsimp_cfg0_thr2")
            if copy_remap(diffsimp, mesh, "diffsimp", 1, 1):
                kept.append(f"{mesh}_diffsimp_cfg1_thr2")

    man = {
        "schema": "clusterlod_cut_export/v1",
        "created_at": utc_now(),
        "note": "Converge2 F2 remapped: stock0 default; stock1 split2 bridge Q0; stock2 heavy island; stock3 mesh-adaptive; diffsimp0/1",
        "cuts": kept,
        "bridge_src_cfg": bridge_cfg,
    }
    (dest / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    print(f"focused cuts: {len(kept)} -> {dest}")
    return kept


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

    focused = INTERNAL / "cuts_cv2_f2_focused"
    kept = build_focused_cuts(focused)
    if len(kept) < 6:
        print(f"too few focused cuts: {kept}", file=sys.stderr)
        return 1

    iid, inst = wait_running()
    log_path = INTERNAL / "vast_cv2_f2_run.log"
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
        cuts_tar = INTERNAL / "cuts_cv2_f2_focused.tgz"
        subprocess.check_call(["tar", "-C", str(focused.parent), "-czf", str(cuts_tar), focused.name])
        scp_to(inst, tar_oracle, "/workspace/clusterlod_oracle_bundle.tgz")
        scp_to(inst, cuts_tar, "/workspace/cuts.tgz")
        run_remote = (
            "set -euo pipefail; "
            "tar -C /workspace/CuRast/tools -xzf /workspace/clusterlod_oracle_bundle.tgz; "
            "tar -C /workspace -xzf /workspace/cuts.tgz; "
            "CUTS=/workspace/cuts_cv2_f2_focused; "
            "cd /workspace/CuRast; "
            "cmake -S tools/clusterlod_oracle -B build/clusterlod_oracle "
            "  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86; "
            "cmake --build build/clusterlod_oracle --target clusterlod_oracle -j$(nproc); "
            "./build/clusterlod_oracle/clusterlod_oracle --cuts-dir \"$CUTS\" "
            "  --out-json /workspace/curast_timings_cv2.json --repeats 40 --warmup 8 --filter-thr 2; "
            "echo ORACLE_DONE"
        )
        with log_path.open("w") as logf:
            subprocess.check_call(ssh_base(inst) + [run_remote], stdout=logf, stderr=subprocess.STDOUT)
        out_json = DOCS / "curast_timings_f2_cv2_rtx3060.json"
        scp_from(inst, "/workspace/curast_timings_cv2.json", out_json)
        data = json.loads(out_json.read_text())
        data["round"] = 3
        data["pass"] = 2
        data["pipeline_impl"] = data.get("pipeline_impl") or "standalone_atomic_depth"
        data["visbuffer_parity_note"] = (
            "Timings are standalone_atomic_depth (small-triangle Nanite-like proxy), "
            "NOT full 3-stage CuRast visbuffer."
        )
        data["fetched_at"] = utc_now()
        data["instance_id"] = iid
        data["n_cuts"] = len(data.get("timings") or [])
        data["cuts"] = kept
        out_json.write_text(json.dumps(data, indent=2) + "\n")
        shutil.copy2(out_json, INTERNAL / out_json.name)
        print(f"wrote {out_json} n={data['n_cuts']}")
        by = {t["cut_id"]: t for t in data.get("timings") or []}
        from math import prod

        def geomean(xs):
            xs = [x for x in xs if x and x > 0]
            return prod(xs) ** (1 / len(xs)) if xs else None

        for method in ("stock", "diffsimp"):
            ratios = []
            for mesh in ("spot", "teapot", "bunny"):
                b = by.get(f"{mesh}_{method}_cfg0_thr2")
                if not b:
                    continue
                for cfg in sorted({k.split("_cfg")[1].split("_")[0] for k in by if k.startswith(f"{mesh}_{method}_cfg") and k.endswith("_thr2")}):
                    if cfg == "0":
                        continue
                    c = by.get(f"{mesh}_{method}_cfg{cfg}_thr2")
                    if not c:
                        continue
                    r = c["full_frame_ms"] / b["full_frame_ms"]
                    ratios.append(r)
                    sc = c.get("stage_counts") or {}
                    print(
                        f"{mesh}/{method}/cfg{cfg}: ff={c['full_frame_ms']:.4f} vs0={b['full_frame_ms']:.4f} "
                        f"ratio={r:.4f} stages={sc} pipe={c.get('curast_visbuffer_pipeline_ms')}"
                    )
            # per cfg geomean across meshes
            cfg_ids = sorted(
                {
                    k.split("_cfg")[1].split("_")[0]
                    for k in by
                    if f"_{method}_cfg" in k and k.endswith("_thr2") and not k.endswith("cfg0_thr2")
                }
            )
            for cfg in cfg_ids:
                rs = []
                for mesh in ("spot", "teapot", "bunny"):
                    b = by.get(f"{mesh}_{method}_cfg0_thr2")
                    c = by.get(f"{mesh}_{method}_cfg{cfg}_thr2")
                    if b and c:
                        rs.append(c["full_frame_ms"] / b["full_frame_ms"])
                gm = geomean(rs)
                if gm is not None:
                    print(f"GEOMEAN {method} cfg{cfg}/cfg0 = {gm:.4f} (n={len(rs)})")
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
