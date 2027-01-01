"""Step 4b: start one detached s4b_extract_unsw.py process per amendment-02 device (tested by tests/test_s4b_launch.py).

Each device's pcap is found by its MAC (file names differ from device names, e.g. NestProtectSmokeAlarm_18b43025bee4).
A device whose dev<IDX>_meta.json exists is skipped. PIDs are written to runs/s4b_extract_pids.json.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s4b_launch_unsw.py PCAP_DIR [--dry-run]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "data" / "processed_unsw"
RUNS = STUDY / "runs"


def map_devices(devices, pcap_dir):
    files = [p for p in Path(pcap_dir).iterdir() if p.suffix in (".pcap", ".pcapng")]
    m = {}
    for d in devices:
        key = d["mac"].replace(":", "").lower()
        hits = [p for p in files if key in p.name.lower()]
        if len(hits) != 1:
            raise SystemExit(f"device {d['index']} {d['name']}: {len(hits)} pcap files for MAC {d['mac']}")
        m[d["index"]] = hits[0]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pcap_dir")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((STUDY / "configs" / "amendment_02.json").read_text())
    m = map_devices(cfg["devices"], a.pcap_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    pids = {}
    for d in cfg["devices"]:
        i, p = d["index"], m[d["index"]]
        print(f"{i:2d} {d['name']:24s} {p.name}")
        if a.dry_run or (OUT / f"dev{i}_meta.json").exists():
            continue
        log = open(RUNS / f"s4b_extract_{i}.log", "a")
        pr = subprocess.Popen([sys.executable, "-I", str(STUDY / "src" / "s4b_extract_unsw.py"), str(p), str(i), str(OUT),
                               "--max-rows", str(cfg["max_rows_per_device"])],
                              stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd="/tmp",
                              start_new_session=True)
        pids[i] = pr.pid
    if not a.dry_run:
        (RUNS / "s4b_extract_pids.json").write_text(json.dumps({"started": time.strftime("%F %T"), "pids": pids}, indent=1))
        print(f"started {len(pids)} processes")


if __name__ == "__main__":
    main()
