"""Known-answer tests for the deviation_s4b_02 helpers in src/step4b_check.py (summary-table correction). Written before the code.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_step4b_check.py   (exit 0 = all pass)
"""
import datetime as dt
import sys
import tempfile
from pathlib import Path

import dpkt

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))
FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


try:
    import step4b_check as C
except ImportError as e:
    print("FAIL import:", e)
    sys.exit(1)

# the correction table is exactly the two devices of deviation_s4b_02
check("corrections = devices 20 and 21 only", C.SUMMARY_CORRECTIONS == {20: 944_000, 21: 686_000})

# packet-count parsing of the official summary format
check("parse '4,667k'", C.parse_k("4,667k") == 4_667_000)
check("parse '686k'", C.parse_k("686k") == 686_000)
check("parse '<1k' is None", C.parse_k("<1k") is None)

with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    csv = tmp / "s.csv"
    csv.write_text("﻿Device Name,Device MAC Address,First Seen,Last Seen,Number of Packets,Number of Flows\n"
                   'A,aa:bb:cc:00:00:01,30/9/2016,7/4/2017,686k,52k\n'
                   'B,aa:bb:cc:00:00:02,22/9/2016,7/10/2016,944k,11k\n'
                   'C,aa:bb:cc:00:00:03,1/10/2016,2/10/2016,"1,000k",1k\n', encoding="utf-8")
    rows = C.summary_rows(csv)
    check("summary rows parsed (BOM, quotes, dates)", rows["A"] == {"mac": "aa:bb:cc:00:00:01", "first": dt.date(2016, 9, 30),
                                                                    "last": dt.date(2017, 4, 7), "packets": 686_000}
          and rows["C"]["packets"] == 1_000_000 and len(rows) == 3)

    # a correction is accepted only as a pure swap of listed values between the corrected devices
    check("pure swap accepted", C.pure_swap({"A": 944_000, "B": 686_000}, rows))
    check("non-swap value rejected", not C.pure_swap({"A": 945_000, "B": 686_000}, rows))
    check("unchanged value rejected", not C.pure_swap({"A": 686_000, "B": 944_000}, rows))
    check("single-device correction rejected", not C.pure_swap({"A": 944_000}, rows))

    # capture span must fall on the listed first/last dates, within 1 day (time-zone slack)
    t0 = dt.datetime(2016, 9, 30, 14, 0, tzinfo=dt.timezone.utc).timestamp()
    t1 = dt.datetime(2017, 4, 7, 13, 58, tzinfo=dt.timezone.utc).timestamp()
    check("span matches own row", C.span_matches(t0, t1, rows["A"]))
    check("span does not match other row", not C.span_matches(t0, t1, rows["B"]))
    check("span off by 2 days rejected", not C.span_matches(t0 + 2 * 86400, t1, rows["A"]))

    # MAC share over a small pcap and pcapng
    mac, other = bytes.fromhex("aabbcc000001"), bytes.fromhex("aabbcc0000ff")
    def frame(src, dst):
        return dst + src + b"\x08\x00" + b"\x00" * 40
    frames = [frame(mac, other)] * 6 + [frame(other, mac)] * 3 + [frame(other, other)]
    for name, W in (("x.pcap", dpkt.pcap.Writer), ("x.pcapng", dpkt.pcapng.Writer)):
        p = tmp / name
        with open(p, "wb") as f:
            w = W(f)
            for k, b in enumerate(frames):
                w.writepkt(b, ts=1_475_000_000 + k)
        check(f"mac share {name} = 0.9", C.mac_share(p, "aa:bb:cc:00:00:01") == 0.9)

# v3 (amendment 04): independent block counter, frame accounting, pcc report
import numpy as np  # noqa: E402
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    fr = [bytes.fromhex("aabbcc000001") + bytes.fromhex("aabbcc0000ff") + b"\x08\x00" + b"\x00" * (40 + k % 9) for k in range(57)]
    for name, W in (("c.pcap", dpkt.pcap.Writer), ("c.pcapng", dpkt.pcapng.Writer)):
        p = tmp / name
        with open(p, "wb") as f:
            w = W(f)
            for k, b in enumerate(fr):
                w.writepkt(b, ts=1_475_000_000 + k * 0.25)
        check(f"count_frames {name} = 57 (no dpkt)", C.count_frames(p) == (57, False))
    t = tmp / "t.pcapng"
    t.write_bytes((tmp / "c.pcapng").read_bytes()[:-5])
    check("count_frames: cut-short pcapng tail -> 56, truncated", C.count_frames(t) == (56, True))
    t2 = tmp / "t.pcap"
    t2.write_bytes((tmp / "c.pcap").read_bytes()[:-5])
    check("count_frames: cut-short pcap tail -> 56, truncated", C.count_frames(t2) == (56, True))

check("accounting: parsed + skipped + excluded = frames", C.accounting_ok({"packets_parsed": 90, "frames_skipped": 2, "excluded_frames": 8}, 100, 8))
check("accounting: v1/v2 meta without excluded_frames counts as 0", C.accounting_ok({"packets_parsed": 99, "frames_skipped": 1}, 100, 0))
check("accounting: meta and scan excluded must agree", not C.accounting_ok({"packets_parsed": 90, "frames_skipped": 2, "excluded_frames": 8}, 100, 7))
check("accounting: off by one fails", not C.accounting_ok({"packets_parsed": 90, "frames_skipped": 1, "excluded_frames": 8}, 100, 8))

X = np.zeros((10, 4))
X[:3, 1] = 5.0
X[0, 2] = -3.5
X[1, 3] = 2.9
rep = C.pcc_report(X, {"a_pcc": 1, "b_pcc": 2, "c_pcc": 3}, 3.0)
check("pcc report: share of rows with any |pcc| > 3 and per-column max", rep == {"rows_any_gt": 0.3, "max_abs": {"a_pcc": 5.0, "b_pcc": 3.5, "c_pcc": 2.9}})

# v4 (amendment 05 §3): independent reader and scan (no dpkt, no s4b_episodes)
import socket  # noqa: E402
ip4 = lambda x: socket.inet_aton(x)  # noqa: E731
DEVM, GWM, ATT, LANM = (bytes.fromhex(x) for x in ("aabbcc000001", "14cc205133ea", "24fd52f04c23", "aabbcc000077"))


def ipv4(src_mac, dst_mac, sip, dip, proto, l4):
    hdr = bytes([0x45, 0]) + (20 + len(l4)).to_bytes(2, "big") + b"\x00\x00\x00\x00\x40" + bytes([proto]) + b"\x00\x00" + ip4(sip) + ip4(dip)
    return dst_mac + src_mac + b"\x08\x00" + hdr + l4


def syn(sip, dport):
    return ipv4(LANM, DEVM, sip, "10.0.0.9", 6, (40000).to_bytes(2, "big") + dport.to_bytes(2, "big") + b"\x00" * 9 + b"\x02" + b"\x00" * 6)


def arpf(sha, spa):
    return DEVM + sha + b"\x08\x06" + b"\x00\x01\x08\x00\x06\x04\x00\x02" + sha + ip4(spa) + DEVM + ip4("10.0.0.9")


V0 = 1_480_000_020.0
recs = [(V0 + 2.0 * k, ipv4(GWM, DEVM, "52.1.1.1", "10.0.0.9", 17, b"\x00" * 12)) for k in range(300)]
recs += [(V0 + 600 + 0.1 * k, syn("10.0.0.5", 80)) for k in range(400)]           # SYN flood minute
recs += [(V0 + 1200 + 0.5 * k, ipv4(ATT, DEVM, "52.1.1.1", "10.0.0.9", 17, b"\x00" * 12)) for k in range(20)]  # MITM via ATT
recs += [(V0 + 1190.0, arpf(ATT, "192.168.1.1")), (V0 + 50.0, arpf(GWM, "192.168.1.1"))]
recs += [(V0 + 300 + 0.5 * k, ipv4(GWM, DEVM, "8.8.8.8", "10.0.0.9", 1, b"\x00" * 8)) for k in range(9)]   # 9 echo replies
recs.sort(key=lambda x: x[0])
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    for name, W in (("r.pcap", dpkt.pcap.Writer), ("r.pcapng", dpkt.pcapng.Writer)):
        p = tmp / name
        with open(p, "wb") as f:
            w = W(f)
            for ts, b in recs:
                w.writepkt(b, ts=ts)
        got = list(C.iter_records(p))
        check(f"v4 iter_records {name}: same frames and times as written", len(got) == len(recs)
              and all(g[1] == r[1] and abs(g[0] - r[0]) < 1e-6 for g, r in zip(got, recs)))
    eps = [{"src": "10.0.0.5", "t0": V0 + 0, "t1": V0 + 1260}, {"kind": "arp_spoof", "mac": "24:fd:52:f0:4c:23", "t0": V0 + 590, "t1": V0 + 1800}]
    gw = {"mac": "14:cc:20:51:33:ea", "ip": "192.168.1.1"}
    a = C.indep_scan(tmp / "r.pcapng", "aa:bb:cc:00:00:01", [], gw)
    b = C.indep_scan(tmp / "r.pcapng", "aa:bb:cc:00:00:01", eps, gw)
    check("v4 indep_scan without episodes: counts, flagged minute, guards", a["frames"] == len(recs) and a["excluded"] == 0
          and a["mac_share"] == 1.0 and [x[0] for x in a["flagged"]] == ["10.0.0.5"] and a["gw_claims_by_other"] == 1
          and a["public_via_non_gateway"] == 20 and a["max_echo_reply_src_min"] == 9 and a["max_udp_src_min"] == 30)
    check("v4 indep_scan with episodes: flood and spoofer removed, guards clean", b["excluded"] == 400 + 20 + 1 and b["flagged"] == []
          and b["gw_claims_by_other"] == 0 and b["public_via_non_gateway"] == 0 and b["peers"]["14cc205133ea"] == 300 + 9 + 1)
    c = C.indep_scan(tmp / "r.pcapng", "aa:bb:cc:00:00:01", [{"kind": "truncate", "t0": V0 + 590}], gw)
    check("v5 indep_scan truncate episode: every frame at or after the cut removed (5 + 400 + 20 + 1)",
          c["excluded"] == 426 and c["flagged"] == [] and c["gw_claims_by_other"] == 0 and c["public_via_non_gateway"] == 0
          and c["frames"] == len(recs) and c["t_last"] == recs[-1][0])
    check("v5 independent sets from all frames (not affected by episodes)",
          a["flagged_sources_all"] == b["flagged_sources_all"] == c["flagged_sources_all"] == ["10.0.0.5"]
          and a["gw_claimers_all"] == b["gw_claimers_all"] == ["24:fd:52:f0:4c:23"])

check("v4 gateway match compares MAC and IP only (config also has a description)",
      C.gateway_matches({"mac": "14:cc:20:51:33:ea", "ip": "192.168.1.1"}, {"mac": "14:cc:20:51:33:ea", "ip": "192.168.1.1", "derivation": "x"})
      and not C.gateway_matches({"mac": "14:cc:20:51:33:eb", "ip": "192.168.1.1"}, {"mac": "14:cc:20:51:33:ea", "ip": "192.168.1.1"})
      and not C.gateway_matches({"mac": "14:cc:20:51:33:ea", "ip": "192.168.1.2"}, {"mac": "14:cc:20:51:33:ea", "ip": "192.168.1.1"}))

SP = [{"kind": "arp_spoof", "mac": "aa", "t0": 500.0, "t1": 900.0}, {"kind": "arp_spoof", "mac": "bb", "t0": 300.0, "t1": 400.0}]
check("v5 truncation_ok: cut exactly at the earliest spoof start; none without spoofing",
      C.truncation_ok(SP + [{"kind": "truncate", "t0": 300.0}]) and C.truncation_ok([{"src": "1.2.3.4", "t0": 1, "t1": 2}])
      and not C.truncation_ok(SP) and not C.truncation_ok(SP + [{"kind": "truncate", "t0": 500.0}])
      and not C.truncation_ok([{"kind": "truncate", "t0": 1.0}])
      and not C.truncation_ok(SP + [{"kind": "truncate", "t0": 300.0}, {"kind": "truncate", "t0": 300.0}]))

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
