"""Known-answer tests for src/s4b_episodes.py (amendment 04 §2-§4: episode rule, exclusion, partners). Written before the code.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s4b_episodes.py   (exit 0 = all pass)
"""
import json
import socket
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
    import s4b_episodes as E
except ImportError as e:
    print("FAIL import:", e)
    sys.exit(1)

ip4 = lambda s: socket.inet_pton(socket.AF_INET, s)  # noqa: E731
DEV, RTR, LAN = bytes.fromhex("aabbcc000001"), bytes.fromhex("aabbcc0000fe"), bytes.fromhex("aabbcc000077")
DEV_IP = "10.0.0.9"


def eth(src, dst, payload, typ=dpkt.ethernet.ETH_TYPE_IP):
    return bytes(dpkt.ethernet.Ethernet(src=src, dst=dst, type=typ, data=payload))


def tcp(sip, dip, sport, dport, flags):
    ip = dpkt.ip.IP(src=ip4(sip), dst=ip4(dip), p=dpkt.ip.IP_PROTO_TCP,
                    data=dpkt.tcp.TCP(sport=sport, dport=dport, flags=flags))
    ip.len = len(bytes(ip))
    return ip


def echo(sip, dip, typ=8):
    ip = dpkt.ip.IP(src=ip4(sip), dst=ip4(dip), p=dpkt.ip.IP_PROTO_ICMP,
                    data=dpkt.icmp.ICMP(type=typ, data=dpkt.icmp.ICMP.Echo(id=1, seq=1, data=b"x" * 20)))
    ip.len = len(bytes(ip))
    return ip


def udp(sip, dip):
    ip = dpkt.ip.IP(src=ip4(sip), dst=ip4(dip), p=dpkt.ip.IP_PROTO_UDP, data=dpkt.udp.UDP(sport=5000, dport=53, data=b"q"))
    ip.len = len(bytes(ip))
    return ip


def arp(spa, tpa):
    a = dpkt.arp.ARP(sha=LAN, spa=ip4(spa), tha=DEV, tpa=ip4(tpa), op=dpkt.arp.ARP_OP_REQUEST)
    return eth(LAN, DEV, a, dpkt.ethernet.ETH_TYPE_ARP)


SYN, SYNACK = dpkt.tcp.TH_SYN, dpkt.tcp.TH_SYN | dpkt.tcp.TH_ACK
T0 = 1_480_000_020.0           # minute 24,666,667 starts at 1,480,000,020
pk = []
# normal: router-mediated cloud traffic every 2 s for 3 hours, plus 50 SYN/min from a normal LAN app for 3 minutes
for k in range(5400):
    pk.append((T0 + 2.0 * k, eth(RTR, DEV, udp("52.1.1.1", DEV_IP))))
for m in range(3):
    for k in range(50):
        pk.append((T0 + 600 + 60 * m + k, eth(LAN, DEV, tcp("10.0.0.50", DEV_IP, 40000 + k, 80, SYN))))
# SYN flood from 10.0.0.5: 400 SYN in minute +60, its SYN-ACK replies, and 10 more SYN at minute +90 (joined: gap 30 min)
for k in range(400):
    pk.append((T0 + 3600 + k * 0.1, eth(LAN, DEV, tcp("10.0.0.5", DEV_IP, 1024 + k, 80, SYN))))
    pk.append((T0 + 3600 + k * 0.1 + 0.01, eth(DEV, LAN, tcp(DEV_IP, "10.0.0.5", 80, 1024 + k, SYNACK))))
for k in range(320):
    pk.append((T0 + 5400 + k * 0.1, eth(LAN, DEV, tcp("10.0.0.5", DEV_IP, 3000 + k, 80, SYN))))
# 10.0.0.5 again 3 h later, not flagged and beyond the join gap -> kept
pk.append((T0 + 10790.0, eth(LAN, DEV, tcp("10.0.0.5", DEV_IP, 999, 80, SYN))))
# ping flood from 10.0.0.6 (350 echo requests in one minute) + device replies + an ARP request from it
for k in range(350):
    pk.append((T0 + 7200 + k * 0.1, eth(LAN, DEV, echo("10.0.0.6", DEV_IP))))
    pk.append((T0 + 7200 + k * 0.1 + 0.01, eth(DEV, LAN, echo(DEV_IP, "10.0.0.6", 0))))
pk.append((T0 + 7199.0, arp("10.0.0.6", DEV_IP)))
# port scan from 10.0.0.7: 150 SYN to 150 distinct ports within one minute (below the SYN rate threshold)
for k in range(150):
    pk.append((T0 + 9000 + k * 0.2, eth(LAN, DEV, tcp("10.0.0.7", DEV_IP, 50000, 1 + k, SYN))))
pk.sort(key=lambda x: x[0])
N_FLOOD5 = 400 * 2 + 320
N_PING6 = 350 * 2 + 1
N_SCAN7 = 150

RULE = E.RULE
check("rule read from configs/amendment_04.json", RULE == json.loads((STUDY / "configs" / "amendment_04.json").read_text())["episode_rule"])

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    paths = {}
    for name, W in (("x.pcap", dpkt.pcap.Writer), ("x.pcapng", dpkt.pcapng.Writer)):
        p = td / name
        with open(p, "wb") as f:
            w = W(f)
            for ts, b in pk:
                w.writepkt(b, ts=ts)
        paths[name] = p
    trunc = td / "t.pcapng"
    trunc.write_bytes(paths["x.pcapng"].read_bytes()[:-7])

    st = {}
    check("iter_frames reads pcap", sum(1 for _ in E.iter_frames(paths["x.pcap"], st)) == len(pk) and not st.get("truncated_tail"))
    check("iter_frames reads pcapng", sum(1 for _ in E.iter_frames(paths["x.pcapng"], {})) == len(pk))
    st2 = {}
    check("iter_frames: cut-short pcapng tail stops and is flagged",
          sum(1 for _ in E.iter_frames(trunc, st2)) == len(pk) - 1 and st2.get("truncated_tail") is True)

    S = E.scan_file(paths["x.pcapng"], "aa:bb:cc:00:00:01")
    check("scan: frames and MAC share", S["frames"] == len(pk) and S["mac_share"] == 1.0)
    check("scan: span", S["t_first"] == pk[0][0] and S["t_last"] == pk[-1][0])
    srcs = sorted({x[0] for x in S["flagged_minutes"]})
    check("scan: flagged sources = SYN flood, ping flood, port scan (not the normal app)", srcs == ["10.0.0.5", "10.0.0.6", "10.0.0.7"])
    check("scan: maxima over unflagged source-minutes", S["max_unflagged"] == {"syn": 50, "echo": 0, "ports": 1})

    eps = E.flag_episodes(S["flagged_minutes"])
    e5 = [e for e in eps if e["src"] == "10.0.0.5"]
    m0 = int((T0 + 3600) // 60)
    check("episodes: flood minutes 30 min apart are joined into one episode", len(e5) == 1 and e5[0]["first_min"] == m0
          and e5[0]["last_min"] == int((T0 + 5400) // 60))
    check("episodes: window = first - 600 s to last + 60 + 600 s", e5 and e5[0]["t0"] == m0 * 60 - 600
          and e5[0]["t1"] == e5[0]["last_min"] * 60 + 660)
    check("episodes: 3 in total", len(eps) == 3)

    ex = E.make_excluder(eps)
    check("excluder: SYN from source in window", ex(T0 + 3600.0, eth(LAN, DEV, tcp("10.0.0.5", DEV_IP, 1, 80, SYN))))
    check("excluder: device reply to source in window", ex(T0 + 3600.0, eth(DEV, LAN, tcp(DEV_IP, "10.0.0.5", 80, 1, SYNACK))))
    check("excluder: same source outside window kept", not ex(T0 + 10790.0, eth(LAN, DEV, tcp("10.0.0.5", DEV_IP, 1, 80, SYN))))
    check("excluder: ARP from source in window", ex(T0 + 7199.0, arp("10.0.0.6", DEV_IP)))
    check("excluder: other host in window kept", not ex(T0 + 3600.0, eth(RTR, DEV, udp("52.1.1.1", DEV_IP))))

    S2 = E.scan_file(paths["x.pcap"], "aa:bb:cc:00:00:01", excluder=ex)
    check("scan with excluder: excluded = flood + ping (+ARP) + scan frames", S2["excluded"] == N_FLOOD5 + N_PING6 + N_SCAN7)
    check("scan with excluder: no flagged minute remains", S2["flagged_minutes"] == [] and S2["frames"] == len(pk))

    # partners and clusters
    peers = {0: {"aabbcc000002": 30, "aabbcc0000fe": 70}, 1: {"aabbcc000001": 30, "aabbcc0000fe": 970},
             2: {"aabbcc000004": 4, "aabbcc0000fe": 96}, 3: {"aabbcc000003": 4, "aabbcc0000fe": 9996}}
    tot = {0: 100, 1: 1000, 2: 100, 3: 10000}
    macs = {0: "aa:bb:cc:00:00:01", 1: "aa:bb:cc:00:00:02", 2: "aa:bb:cc:00:00:03", 3: "aa:bb:cc:00:00:04"}
    sh = E.partner_shares(peers, tot, macs)
    check("partner shares", sh[0][1] == 0.3 and sh[1][0] == 0.03 and sh[2][3] == 0.04 and 1 not in sh[2])
    check("clusters: edge if either share >= 0.05", E.clusters(sh, 0.05) == [[0, 1]])

# --- v2 (amendment 05): ARP-spoof episodes, guards, gateway derivation ---
A05 = json.loads((STUDY / "configs" / "amendment_05.json").read_text())
check("v2: gateway and spoof rule read from configs/amendment_05.json", getattr(E, "GATEWAY", None) == A05["gateway"]
      and getattr(E, "SPOOF_RULE", None) == A05["arp_spoof_rule"])
GWM, GWIP = bytes.fromhex(A05["gateway"]["mac"].replace(":", "")), A05["gateway"]["ip"]
ATT, OTH = bytes.fromhex("24fd52f04c23"), bytes.fromhex("aabbcc000033")


def arp_claim(sha, spa, tpa=DEV_IP, dst=DEV, op=dpkt.arp.ARP_OP_REPLY):
    a = dpkt.arp.ARP(sha=sha, spa=ip4(spa), tha=dst, tpa=ip4(tpa), op=op)
    return eth(sha, dst, a, dpkt.ethernet.ETH_TYPE_ARP)


def pub(src_mac, dst_mac, sip, dip):
    return eth(src_mac, dst_mac, udp(sip, dip))


U0 = 1_490_000_040.0                                   # minute-aligned
q = []
for k in range(3000):                                  # normal: public traffic via the gateway, every 4 s
    q.append((U0 + 4.0 * k, pub(GWM, DEV, "52.1.1.1", DEV_IP)))
    if k % 10 == 0:
        q.append((U0 + 4.0 * k + 1, pub(DEV, GWM, DEV_IP, "52.1.1.1")))
q.append((U0 + 100.0, arp_claim(GWM, GWIP)))           # the real gateway claims its IP
q.append((U0 + 200.0, arp_claim(OTH, "192.168.1.240")))  # DHCP churn: another LAN IP, not the gateway -> not a spoofer
q.append((U0 + 300.0, arp_claim(ATT, "192.168.1.141", tpa="192.168.1.1", dst=b"\xff" * 6, op=dpkt.arp.ARP_OP_REQUEST)))  # sweep, 2 h before
for k in range(5):                                     # spoofed gateway claims 7200..7500, then MITM traffic via ATT until 8100
    q.append((U0 + 7200.0 + 75 * k, arp_claim(ATT, GWIP)))
for k in range(90):
    q.append((U0 + 7300.0 + 10 * k, pub(ATT, DEV, "52.1.1.1", DEV_IP)))
    q.append((U0 + 7300.0 + 10 * k + 1, pub(DEV, ATT, DEV_IP, "52.1.1.1")))
q.append((U0 + 11500.0, pub(ATT, DEV, "10.0.0.77", DEV_IP)))  # ATT later, LAN-only, beyond window -> kept
for k in range(30):                                    # 30 UDP/min from one source, 7 echo replies/min from the gateway
    q.append((U0 + 9000.0 + k, eth(LAN, DEV, udp("10.0.0.88", DEV_IP))))
for k in range(7):
    q.append((U0 + 9100.0 + k, eth(GWM, DEV, echo("8.8.8.8", DEV_IP, typ=0))))
q.sort(key=lambda x: x[0])
N_SPOOF = 5 + 180

with tempfile.TemporaryDirectory() as td:
    pq = Path(td) / "s.pcapng"
    with open(pq, "wb") as f:
        w = dpkt.pcapng.Writer(f)
        for ts, b in q:
            w.writepkt(b, ts=ts)
    S3 = E.scan_file(pq, "aa:bb:cc:00:00:01")
    check("v2 scan: gateway-IP claims by other MACs listed with times",
          [c[0] for c in S3["gw_claims"]] == ["24fd52f04c23"] * 5 and S3["gw_claims"][0][1] == U0 + 7200.0)
    check("v2 scan: public frames via non-gateway MACs", sorted(S3["public_via"]) == ["24fd52f04c23"] and len(S3["public_via"]["24fd52f04c23"]) == 180)
    check("v2 scan: guard maxima (UDP and echo replies per source-minute)", S3["guards"]["max_udp_src_min"] == 30
          and S3["guards"]["max_echo_reply_src_min"] == 7)
    sp = E.flag_spoof_episodes(S3["gw_claims"], S3["public_via"])
    check("v2 spoof episode: one, kind arp_spoof, window from first claim - 600 to last MITM frame + 600",
          sp == [{"kind": "arp_spoof", "mac": "24:fd:52:f0:4c:23", "t0": U0 + 7200.0 - 600, "t1": U0 + 7300.0 + 891 + 600,
                  "n_claims": 5, "n_public_via": 180}])
    ex2 = E.make_excluder(sp)
    check("v2 excluder: spoofer frames in window", ex2(U0 + 7300.0, pub(ATT, DEV, "52.1.1.1", DEV_IP))
          and ex2(U0 + 7301.0, pub(DEV, ATT, DEV_IP, "52.1.1.1")))
    check("v2 excluder: spoofer outside window and gateway frames kept", not ex2(U0 + 11500.0, pub(ATT, DEV, "10.0.0.77", DEV_IP))
          and not ex2(U0 + 7300.0, pub(GWM, DEV, "52.1.1.1", DEV_IP)) and not ex2(U0 + 300.0, q[0][1]))
    S4 = E.scan_file(pq, "aa:bb:cc:00:00:01", excluder=ex2)
    check("v2 scan with excluder: spoofed claims and MITM frames removed", S4["excluded"] == N_SPOOF and S4["gw_claims"] == []
          and S4["public_via"] == {})
    gw = E.derive_gateway({0: S3["public_by_mac"]}, {0: S3["arp_claims"]})
    check("v2 gateway derived from data = config", gw == (A05["gateway"]["mac"], A05["gateway"]["ip"]))
    check("public IP test", E.is_public(ip4("52.1.1.1")) and not any(E.is_public(ip4(x)) for x in
          ("10.1.2.3", "192.168.1.1", "172.16.0.1", "172.31.9.9", "127.0.0.1", "169.254.1.1", "0.0.0.0", "239.255.255.250",
           "255.255.255.255", "100.64.0.1")) and E.is_public(ip4("172.32.0.1")))

# --- v3 (deviation S4b-03): the spoof window covers the spoofer's continuous session (frames <= margin_s apart) ---
q2 = list(q) + [(U0 + 8300.0 + 60 * k, arp_claim(ATT, "192.168.1.240")) for k in range(12)]   # continues to 8960
q2.sort(key=lambda x: x[0])
with tempfile.TemporaryDirectory() as td:
    pq2 = Path(td) / "s2.pcap"
    with open(pq2, "wb") as f:
        w = dpkt.pcap.Writer(f)
        for ts, b in q2:
            w.writepkt(b, ts=ts)
    mt = E.mac_times(pq2, "24:fd:52:f0:4c:23")
    check("v3 mac_times: every frame of the MAC, sorted", len(mt) == 1 + 5 + 180 + 1 + 12 and mt == sorted(mt))
    S5 = E.scan_file(pq2, "aa:bb:cc:00:00:01")
    sp3 = E.flag_spoof_episodes(S5["gw_claims"], S5["public_via"], mac_ts={"24fd52f04c23": mt})
    check("v3 spoof window = session around the claims (gaps <= 600 s) +- 600 s",
          sp3 == [{"kind": "arp_spoof", "mac": "24:fd:52:f0:4c:23", "t0": U0 + 7200.0 - 600, "t1": U0 + 8960.0 + 600,
                   "n_claims": 5, "n_public_via": 180, "session": [U0 + 7200.0, U0 + 8960.0]}])
    S6 = E.scan_file(pq2, "aa:bb:cc:00:00:01", excluder=E.make_excluder(sp3))
    check("v3: session frames excluded; the sweep 2 h before and the LAN frame 2500 s after are kept", S6["excluded"] == 5 + 180 + 12)

# amendment 06: truncation after a man-in-the-middle
ex = E.make_excluder([{"kind": "truncate", "t0": 100.0}])
fr = b"\x00" * 60
check("a06 truncate episode: every frame at or after the cut is excluded, earlier frames kept",
      ex(100.0, fr) and ex(5e9, fr) and not ex(99.999, fr))
sp = [{"kind": "arp_spoof", "mac": "aa:aa:aa:aa:aa:aa", "t0": 500.0, "t1": 900.0},
      {"kind": "arp_spoof", "mac": "bb:bb:bb:bb:bb:bb", "t0": 300.0, "t1": 400.0}]
check("a06 truncation episodes: one cut at the earliest spoof window start; none without spoofing",
      E.truncation_episodes(sp) == [{"kind": "truncate", "t0": 300.0}] and E.truncation_episodes([]) == [])
check("a06 rules loaded from amendment_06.json", E.TRUNC_RULE == E.A06["truncation_rule"]
      and E.SPOOF_WINDOW_RULE == E.A06["spoof_window_rule_s4b03"] and E.SPOOF_WINDOW_RULE["session_gap_s"] == E.SPOOF_RULE["margin_s"])

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
