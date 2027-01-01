"""Known-answer unit tests for the Step 4b feature extractor (fe_dpkt.py, v2: N-BaIoT-compatible 115 features), on synthetic packets.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s4b.py   (exit 0 = all pass)
"""
import io
import socket
import sys
from pathlib import Path

import dpkt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fe_dpkt as FE  # noqa: E402

FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


M1, M2 = b"\x00\x11\x22\x33\x44\x55", b"\x66\x77\x88\x99\xaa\xbb"
ip4 = lambda s: socket.inet_pton(socket.AF_INET, s)  # noqa: E731


def eth(data, t):
    return bytes(dpkt.ethernet.Ethernet(src=M1, dst=M2, type=t, data=data))


def tcp_frame(sport=1234, dport=80, payload=b"x" * 10):
    ip = dpkt.ip.IP(src=ip4("10.0.0.1"), dst=ip4("10.0.0.2"), p=dpkt.ip.IP_PROTO_TCP, data=dpkt.tcp.TCP(sport=sport, dport=dport, data=payload))
    ip.len = len(bytes(ip))
    return eth(ip, dpkt.ethernet.ETH_TYPE_IP)


udp6 = dpkt.ip6.IP6(src=socket.inet_pton(socket.AF_INET6, "fe80::1"), dst=socket.inet_pton(socket.AF_INET6, "fe80::2"),
                    nxt=dpkt.ip.IP_PROTO_UDP, hlim=64, data=dpkt.udp.UDP(sport=53, dport=5353, data=b"q"))
udp6.plen = len(bytes(udp6.data))
f_udp6 = eth(udp6, dpkt.ethernet.ETH_TYPE_IP6)
arp = dpkt.arp.ARP(sha=M1, spa=ip4("192.168.1.5"), tha=M2, tpa=ip4("192.168.1.1"))
f_arp = eth(arp, dpkt.ethernet.ETH_TYPE_ARP)
icmp_ip = dpkt.ip.IP(src=ip4("10.0.0.1"), dst=ip4("8.8.8.8"), p=dpkt.ip.IP_PROTO_ICMP, data=dpkt.icmp.ICMP(type=8, data=dpkt.icmp.ICMP.Echo(id=1, seq=1)))
icmp_ip.len = len(bytes(icmp_ip))
f_icmp = eth(icmp_ip, dpkt.ethernet.ETH_TYPE_IP)
f_other = eth(b"\x00" * 46, 0x88CC)  # LLDP-like L2 frame

check("TCP fields", FE.fields(tcp_frame()) == (0, "00:11:22:33:44:55", "66:77:88:99:aa:bb", "10.0.0.1", "1234", "10.0.0.2", "80", len(tcp_frame())))
fu = FE.fields(f_udp6)
check("IPv6 UDP fields", fu[0] == 1 and fu[3] == "fe80::1" and fu[4] == "53" and fu[6] == "5353")
check("ARP -> 'arp' with ARP IPs, IPtype 0", FE.fields(f_arp)[:7] == (0, "00:11:22:33:44:55", "66:77:88:99:aa:bb", "192.168.1.5", "arp", "192.168.1.1", "arp"))
check("ICMP -> 'icmp', IPtype 0", FE.fields(f_icmp)[3:7] == ("10.0.0.1", "icmp", "8.8.8.8", "icmp") and FE.fields(f_icmp)[0] == 0)
fo = FE.fields(f_other)
check("other L2 -> MACs as IPs, no proto", np.isnan(fo[0]) and fo[3] == "00:11:22:33:44:55" and fo[5] == "66:77:88:99:aa:bb" and fo[4] == "")

# ---- v2 (2026-12-15): N-BaIoT-compatible 115 features. Definitions come from invariants measured on the
# N-BaIoT benign CSVs (9 devices; record: 02_datasets/records/nbaiot_feature_definitions.md) ----
import json  # noqa: E402
MAN = json.loads((Path(__file__).resolve().parents[1] / "data/processed/manifest.json").read_text())["features"]
H = FE.headers()
check("115 headers equal the study's N-BaIoT feature names, same order", H == MAN and len(H) == 115)
check("F100 index = all columns except HH_jit (100)",
      FE.f100_index() == [i for i, f in enumerate(MAN) if not f.startswith("HH_jit_")] and len(FE.f100_index()) == 100)
MI, HB, HH, JIT, HP = 0, 15, 30, 65, 80   # block offsets; 1D blocks: 3 values per lambda, 2D blocks: 7
L1 = 2  # position of lambda=1 in [5, 3, 1, .1, .01]


def tcp(src="10.0.0.1", dst="10.0.0.2", sport=1234, dport=80, smac=M1, dmac=M2, payload=b"x" * 10):
    ip = dpkt.ip.IP(src=ip4(src), dst=ip4(dst), p=dpkt.ip.IP_PROTO_TCP, data=dpkt.tcp.TCP(sport=sport, dport=dport, data=payload))
    ip.len = len(bytes(ip))
    return bytes(dpkt.ethernet.Ethernet(src=smac, dst=dmac, type=dpkt.ethernet.ETH_TYPE_IP, data=ip))


# known answers on a 2-packet stream, dt = 1 s
X, sk = FE.extract([(100.0, tcp()), (101.0, tcp())])
check("damped weight after 2 packets, dt=1, lambda=1 -> 1.5", abs(X[1, MI + L1 * 3] - 1.5) < 1e-9)
check("mean frame size equals frame length", abs(X[1, MI + L1 * 3 + 1] - len(tcp())) < 1e-9)
check("first jitter is 0 (no timestamp artefact)", X[0, JIT + L1 * 3 + 1] == 0.0)
check("second jitter mean: values (0, 1 s) decayed -> 1/1.5", abs(X[1, JIT + L1 * 3 + 1] - 1 / 1.5) < 1e-9)
check("no packets skipped, all finite, 115 columns", sk == 0 and np.isfinite(X).all() and X.shape == (2, 115))
check("I1 H block == MI block when each IP has one MAC (N-BaIoT: 99.8-100% of rows)", np.allclose(X[:, HB:HB + 15], X[:, MI:MI + 15]))

# mixed traffic: A=10.0.0.1, B=10.0.0.2, C=10.0.0.3
M3 = b"\x02\x00\x00\x00\x00\x03"
Y, _ = FE.extract([(10.0, tcp()),                                   # 0 A->B
                   (10.5, tcp(dst="10.0.0.3")),                     # 1 A->C (second destination)
                   (11.0, tcp(sport=1235)),                         # 2 A->B, new socket
                   (11.5, tcp("10.0.0.2", "10.0.0.1", 80, 1234, M2, M1)),  # 3 B->A reply
                   (12.0, tcp(smac=M3))])                           # 4 A->B from a second MAC
wHH = np.stack([Y[:, HH + k * 7] for k in range(5)], 1)
wJ = np.stack([Y[:, JIT + k * 3] for k in range(5)], 1)
wH = np.stack([Y[:, HB + k * 3] for k in range(5)], 1)
wHP = np.stack([Y[:, HP + k * 7] for k in range(5)], 1)
check("I2 one IP with two MACs: H weight > MI weight", Y[4, HB + L1 * 3] > Y[4, MI + L1 * 3] + 0.5)
check("I3 HH weight == HH_jit weight, all rows and lambdas (N-BaIoT: 100%)", np.allclose(wHH, wJ))
check("I4 HH weight <= H weight everywhere (N-BaIoT: 100%), < at the 2nd destination", (wHH <= wH + 1e-9).all() and wHH[1, L1] < wH[1, L1] - 0.5)
# (fixed 2026-12-15: the first version required a gap > 0.5 where the exact gap is 0.5; now exact known answers)
check("I5 HpHp weight <= HH weight for TCP; new socket on same channel: HpHp=1, HH=1+2^-1=1.5", (wHP <= wHH + 1e-9).all() and abs(wHP[2, L1] - 1) < 1e-9 and abs(wHH[2, L1] - 1.5) < 1e-9)
check("I6 reverse direction is the 2D partner: B->A reply has magnitude > mean", Y[3, HH + L1 * 7 + 3] > Y[3, HH + L1 * 7 + 1] + 1)

# 2D layout [weight, mean, std, magnitude, radius, cov, pcc]: varying sizes, no reverse traffic yet
Z, _ = FE.extract([(1.0, tcp("10.0.0.2", "10.0.0.3", smac=M2)),           # B->C first
                   (2.0, tcp(payload=b"x" * 10)), (3.0, tcp(payload=b"x" * 60))])  # then A->B twice
hh = Z[2, HH + L1 * 7: HH + L1 * 7 + 7]
var_h = Z[2, HB + L1 * 3 + 2]
check("I7 HH std (index 2) squared == H variance when the channel is all of A's traffic (N-BaIoT: 89-100%)", var_h > 1 and abs(hh[2] ** 2 - var_h) < 1e-6 * var_h)
check("I8 no reverse traffic: magnitude (index 3) == mean", abs(hh[3] - hh[1]) < 1e-9)
check("I9 no reverse traffic: radius (index 4) == variance of the stream", abs(hh[4] - hh[2] ** 2) < 1e-6 * hh[2] ** 2)
check("I10 partner is the reverse channel B->A, not B's own traffic to C", abs(Z[1, HH + L1 * 7 + 3] - Z[1, HH + L1 * 7 + 1]) < 1e-9)

# pcap round trip through dpkt writer/reader
bio = io.BytesIO()
w = dpkt.pcap.Writer(bio)
for ts, b in [(1.0, tcp_frame()), (1.5, f_arp), (2.0, f_icmp), (2.5, f_udp6), (3.0, f_other)]:
    w.writepkt(b, ts=ts)
bio.seek(0)
X2, sk2 = FE.extract(dpkt.pcap.Reader(bio))
check("pcap round trip: 5 packets, 0 skipped, finite, 115 columns", X2.shape == (5, 115) and sk2 == 0 and np.isfinite(X2).all())
check("malformed frame is skipped, not fatal", FE.extract([(1.0, b"\x01\x02")])[1] in (0, 1))

print(f"{len(FAILS)} failures")
sys.exit(1 if FAILS else 0)
