"""Tests for src/s4b_launch_unsw.py (device -> pcap mapping by MAC, amendment 02). Written before the script.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s4b_launch.py   (exit 0 = all pass)
"""
import sys
import tempfile
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))
FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


try:
    import s4b_launch_unsw as L
except ImportError as e:
    print("FAIL import:", e)
    sys.exit(1)

DEV = [{"index": 0, "name": "A", "mac": "aa:bb:cc:dd:ee:01"},
       {"index": 1, "name": "NestProtect", "mac": "18:b4:30:25:be:e4"},
       {"index": 2, "name": "Triby", "mac": "18:b7:9e:02:20:44"}]
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    for n in ["A_aabbccddee01.pcap", "NestProtectSmokeAlarm_18b43025bee4.pcap", "TribySpeaker_18B79E022044.pcapng",
              "Excluded_746a89002e25.pcap"]:
        (d / n).write_bytes(b"x")
    m = L.map_devices(DEV, d)
    check("maps all 3 devices", sorted(m) == [0, 1, 2])
    check("plain match", m[0].name == "A_aabbccddee01.pcap")
    check("different name, same MAC", m[1].name == "NestProtectSmokeAlarm_18b43025bee4.pcap")
    check("upper-case MAC and pcapng", m[2].name == "TribySpeaker_18B79E022044.pcapng")
    check("excluded file not used", all("746a89002e25" not in p.name for p in m.values()))
    (d / "Dup_aabbccddee01.pcap").write_bytes(b"x")
    try:
        L.map_devices(DEV, d)
        check("two files for one MAC is an error", False)
    except SystemExit:
        check("two files for one MAC is an error", True)
    (d / "Dup_aabbccddee01.pcap").unlink()
    (d / "A_aabbccddee01.pcap").unlink()
    try:
        L.map_devices(DEV, d)
        check("missing file is an error", False)
    except SystemExit:
        check("missing file is an error", True)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
