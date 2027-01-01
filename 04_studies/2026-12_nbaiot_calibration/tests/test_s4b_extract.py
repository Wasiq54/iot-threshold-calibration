"""Known-answer tests for src/s4b_extract_unsw.py (amendment 02 §2), on a synthetic pcap. Written before the script.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s4b_extract.py   (exit 0 = all pass)
"""
import json
import math
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import dpkt
import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))
import fe_dpkt as FE  # noqa: E402

PY = sys.executable
SCRIPT = STUDY / "src" / "s4b_extract_unsw.py"
FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


ip4 = lambda s: socket.inet_pton(socket.AF_INET, s)  # noqa: E731
M1, M2 = b"\x00\x11\x22\x33\x44\x55", b"\x66\x77\x88\x99\xaa\xbb"


def frame(i):
    ip = dpkt.ip.IP(src=ip4("10.0.0.1" if i % 3 else "10.0.0.2"), dst=ip4("10.0.0.9"), p=dpkt.ip.IP_PROTO_UDP,
                    data=dpkt.udp.UDP(sport=1000 + i % 7, dport=53, data=b"x" * (1 + i % 50)))
    ip.len = len(bytes(ip))
    return bytes(dpkt.ethernet.Ethernet(src=M1, dst=M2, type=dpkt.ethernet.ETH_TYPE_IP, data=ip))


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    pcap, out = tmp / "dev.pcap", tmp / "out"
    pkts = []
    with open(pcap, "wb") as f:
        w = dpkt.pcap.Writer(f)
        for i in range(1000):
            if i in (100, 500):  # two malformed frames: skipped, not counted in j
                w.writepkt(b"\x01\x02", ts=1000.0 + i * 0.5)
            b = frame(i)
            w.writepkt(b, ts=1000.0 + i * 0.5 + 0.1)
            pkts.append((1000.0 + i * 0.5 + 0.1, b))

    cmd = [PY, "-I", str(SCRIPT), str(pcap), "7", str(out), "--max-rows", "100"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    check("script exits 0", r.returncode == 0)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
    meta_p = out / "dev7_meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        X64 = np.load(out / "dev7_benign_f64.npy")
        X32 = np.load(out / "dev7_benign.npy")
        ref, _ = FE.extract(pkts)  # full-stream extraction, then thinning
        check("meta: parsed 1000, skipped 2, s = ceil(1000/100) = 10, rows 100",
              (meta["packets_parsed"], meta["frames_skipped"], meta["s"], meta["rows"]) == (1000, 2, 10, 100))
        check("rows = full-stream features at j % s == 0 (thinning after extraction), exact", X64.shape == (100, 115) and np.array_equal(X64, ref[::10]))
        check("float32 cache = float32 cast of float64", X32.dtype == np.float32 and np.array_equal(X32, X64.astype(np.float32)))
        check("meta has sha256 of float32 cache and time span", len(meta.get("sha256_f32", "")) == 64 and meta["t_first"] < meta["t_last"])
        check("no tmp files left (atomic writes)", not any("tmp" in p.name for p in out.iterdir()))
        mt = meta_p.stat().st_mtime_ns
        r2 = subprocess.run(cmd, capture_output=True, text=True)
        check("re-run is skipped (resumable) and leaves outputs unchanged", r2.returncode == 0 and "skip" in r2.stdout.lower() and meta_p.stat().st_mtime_ns == mt)
    else:
        check("meta written", False)

    # fewer packets than max rows: s = 1, all rows kept
    out2 = tmp / "out2"
    r3 = subprocess.run([PY, "-I", str(SCRIPT), str(pcap), "8", str(out2), "--max-rows", "5000"], capture_output=True, text=True)
    m2 = json.loads((out2 / "dev8_meta.json").read_text()) if (out2 / "dev8_meta.json").exists() else {}
    check("n <= M: s = 1 and all 1000 rows kept", r3.returncode == 0 and m2.get("s") == 1 and m2.get("rows") == 1000)

    # pcapng whose final block is cut short (CanaryCamera case): stop at the last complete block and flag it
    png, out3 = tmp / "dev.pcapng", tmp / "out3"
    with open(png, "wb") as f:
        w = dpkt.pcapng.Writer(f)
        for i in range(200):
            w.writepkt(frame(i), ts=2000.0 + i * 0.25)
    full = png.read_bytes()
    png.write_bytes(full[:-10])                       # cut 10 bytes from the last packet block
    r4 = subprocess.run([PY, "-I", str(SCRIPT), str(png), "9", str(out3), "--max-rows", "5000"], capture_output=True, text=True)
    m4 = json.loads((out3 / "dev9_meta.json").read_text()) if (out3 / "dev9_meta.json").exists() else {}
    ref4, _ = FE.extract([(2000.0 + i * 0.25, frame(i)) for i in range(199)])
    check("truncated pcapng tail: exits 0, 199 packets, flagged", r4.returncode == 0 and m4.get("packets_parsed") == 199
          and m4.get("truncated_tail") is True)
    check("truncated pcapng tail: rows equal the 199 complete packets", m4 != {} and np.array_equal(np.load(out3 / "dev9_benign_f64.npy"), ref4))
    check("clean pcap: truncated_tail is False", meta_p.exists() and json.loads(meta_p.read_text()).get("truncated_tail") is False)

    # v3 (amendment 04): --episodes skips the flagged frames while reading; rows equal extraction without them
    S = b"\xaa\xbb\xcc\x00\x00\x05"
    def flood(k):
        ip = dpkt.ip.IP(src=ip4("10.0.0.5"), dst=ip4("10.0.0.9"), p=dpkt.ip.IP_PROTO_ICMP,
                        data=dpkt.icmp.ICMP(type=8, data=dpkt.icmp.ICMP.Echo(id=1, seq=k, data=b"x" * 30)))
        ip.len = len(bytes(ip))
        return bytes(dpkt.ethernet.Ethernet(src=S, dst=M2, type=dpkt.ethernet.ETH_TYPE_IP, data=ip))
    mixed, kept = [], []
    for i in range(600):
        ts = 3000.0 + i
        mixed.append((ts, frame(i)))
        kept.append((ts, frame(i)))
        if 200 <= i < 260:                                   # flood inside [3150, 3300)
            mixed.append((ts + 0.5, flood(i)))
    mixed.append((3400.5, flood(999)))                       # same source after the window: kept
    kept.append((3400.5, flood(999)))
    kept.sort(key=lambda x: x[0])
    mixed.sort(key=lambda x: x[0])
    pe, out5 = tmp / "ep.pcap", tmp / "out5"
    with open(pe, "wb") as f:
        w = dpkt.pcap.Writer(f)
        for ts, b in mixed:
            w.writepkt(b, ts=ts)
    epf = tmp / "episodes.json"
    epf.write_text(json.dumps({"devices": {"11": [{"src": "10.0.0.5", "t0": 3150, "t1": 3300}], "12": []}}))
    r5 = subprocess.run([PY, "-I", str(SCRIPT), str(pe), "11", str(out5), "--max-rows", "200", "--episodes", str(epf)],
                        capture_output=True, text=True)
    m5 = json.loads((out5 / "dev11_meta.json").read_text()) if (out5 / "dev11_meta.json").exists() else {}
    ref5, _ = FE.extract(kept)
    check("episodes: exits 0, 60 frames excluded, parsed = kept frames", r5.returncode == 0 and m5.get("excluded_frames") == 60
          and m5.get("packets_parsed") == len(kept) and m5.get("s") == math.ceil(len(kept) / 200))
    check("episodes: rows equal extraction of the kept frames, thinned", m5 != {} and
          np.array_equal(np.load(out5 / "dev11_benign_f64.npy"), ref5[::m5["s"]]))
    check("episodes: meta records the episodes file and script hashes", len(m5.get("episodes_sha256", "")) == 64
          and len(m5.get("extract_script_sha256", "")) == 64 and m5.get("episodes") == [{"src": "10.0.0.5", "t0": 3150, "t1": 3300}])
    r6 = subprocess.run([PY, "-I", str(SCRIPT), str(pe), "12", tmp / "out6", "--max-rows", "200", "--episodes", str(epf)],
                        capture_output=True, text=True)
    m6 = json.loads((tmp / "out6" / "dev12_meta.json").read_text()) if (tmp / "out6" / "dev12_meta.json").exists() else {}
    check("episodes: device without episodes keeps every frame", r6.returncode == 0 and m6.get("excluded_frames") == 0
          and m6.get("packets_parsed") == len(mixed))
    check("no --episodes: excluded_frames 0", meta_p.exists() and json.loads(meta_p.read_text()).get("excluded_frames") == 0)

print(f"{len(FAILS)} failures")
sys.exit(1 if FAILS else 0)
