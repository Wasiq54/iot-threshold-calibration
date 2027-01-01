"""N-BaIoT-compatible Kitsune/AfterImage features (115) with a dpkt packet reader (Step 4b; tested by ../tests/test_s4b.py).

v2 (2026-12-15). v1 (Kitsune-py netStat, 100 features) is in ../_superseded/fe_dpkt_v1_kitsunepy100_2026-12-15.py.
Why v2: the N-BaIoT CSVs contradict Kitsune-py's netStat (no H block; HH keyed on srcIP alone). The definitions below
come from invariants measured on the N-BaIoT benign CSVs (9 devices; 02_datasets/records/nbaiot_feature_definitions.md):
  H == MI on 99.8-100% of rows; HH weight == HH_jit weight (100%); HH weight <= H weight (100%);
  HH std^2 == H variance where the channel carries all of the source's traffic; magnitude >= mean (100%).

- Statistics: the public Kitsune-py AfterImage.py, UNCHANGED, pinned to commit 7c8ea51e (MIT licence), vendored in
  02_datasets/tools/kitsune_py_7c8ea51e.../. Only incStatDB.update_get_1D_Stats / update_get_1D2D_Stats are used.
  NumPy 2 compatibility: the removed alias np.Inf is restored as np.inf (identical value) before import.
- Streams (one incStatDB each), for lambdas [5, 3, 1, 0.1, 0.01]:
    MI_dir: 1D, key srcMAC+srcIP                      -> weight, mean, variance
    H     : 1D, key srcIP                              -> weight, mean, variance
    HH    : channel srcIP>dstIP, 2D partner dstIP>srcIP -> weight, mean, std, magnitude, radius, covariance, pcc
    HH_jit: 1D inter-arrival time of channel srcIP>dstIP -> weight, mean, variance
    HpHp  : socket channel srcIP+sport>dstIP+dport (ARP: srcMAC>dstMAC), 2D partner = reverse -> as HH
  ASSUMPTION (not testable on the CSVs alone): the 2D partner is the reverse direction (Kitsune paper, NDSS 2018),
  and HpHp is keyed on the socket channel (like HH), not on the source socket alone.
- Packet fields: dpkt re-implementation of the scapy branch of Kitsune's FeatureExtractor.get_next_vector:
  IPv4/IPv6 src/dst; TCP/UDP ports as strings; otherwise ARP -> 'arp' with ARP protocol addresses (IPtype 0);
  ICMP(v4) -> 'icmp' (IPtype 0); otherwise, if no IP and no ports, MAC addresses stand in for IPs.
  framelen = captured frame length; timestamp = pcap time (float seconds).
"""
import math
import socket
import sys
from pathlib import Path

import dpkt
import numpy as np

KITSUNE = Path(__file__).resolve().parents[3] / "02_datasets" / "tools" / "kitsune_py_7c8ea51e89268d9a20399dca4bf32d663e638eb4"
if "Inf" not in np.__dict__:  # NumPy 2 removed the alias np.Inf (= np.inf); unchanged AfterImage.py uses it once (incStatDB default limit)
    np.Inf = np.inf
sys.path.insert(0, str(KITSUNE))
import AfterImage as af  # noqa: E402

LAMBDAS = [5, 3, 1, 0.1, 0.01]
LNAMES = ["L5", "L3", "L1", "L0.1", "L0.01"]
S1D = ["weight", "mean", "variance"]
S2D = ["weight", "mean", "std", "magnitude", "radius", "covariance", "pcc"]


def mac(b):
    return ":".join(f"{x:02x}" for x in b)


def fields(buf):
    """(IPtype, srcMAC, dstMAC, srcIP, srcproto, dstIP, dstproto, framelen) for one Ethernet frame."""
    eth = dpkt.ethernet.Ethernet(buf)
    srcMAC, dstMAC = mac(eth.src), mac(eth.dst)
    IPtype, srcIP, dstIP = np.nan, "", ""
    l3 = eth.data
    if isinstance(l3, dpkt.ip.IP):
        srcIP, dstIP, IPtype = socket.inet_ntop(socket.AF_INET, l3.src), socket.inet_ntop(socket.AF_INET, l3.dst), 0
    elif isinstance(l3, dpkt.ip6.IP6):
        srcIP, dstIP, IPtype = socket.inet_ntop(socket.AF_INET6, l3.src), socket.inet_ntop(socket.AF_INET6, l3.dst), 1
    l4 = l3.data if isinstance(l3, (dpkt.ip.IP, dpkt.ip6.IP6)) else None
    if isinstance(l4, (dpkt.tcp.TCP, dpkt.udp.UDP)):
        srcproto, dstproto = str(l4.sport), str(l4.dport)
    else:
        srcproto, dstproto = "", ""
    if srcproto == "":
        if isinstance(l3, dpkt.arp.ARP):
            srcproto = dstproto = "arp"
            srcIP, dstIP = socket.inet_ntop(socket.AF_INET, l3.spa), socket.inet_ntop(socket.AF_INET, l3.tpa)
            IPtype = 0
        elif isinstance(l4, dpkt.icmp.ICMP):
            srcproto = dstproto = "icmp"
            IPtype = 0
        elif srcIP + srcproto + dstIP + dstproto == "":
            srcIP, dstIP = srcMAC, dstMAC
    return IPtype, srcMAC, dstMAC, srcIP, srcproto, dstIP, dstproto, len(buf)


def reader(path):
    f = open(path, "rb")
    try:
        return f, dpkt.pcap.Reader(f)
    except ValueError:
        f.seek(0)
        return f, dpkt.pcapng.Reader(f)


def _pair(s):
    """AfterImage 1D2D output [w, mean, var, radius, magnitude, cov, pcc] -> N-BaIoT [w, mean, std, magnitude, radius, cov, pcc]."""
    return [s[0], s[1], math.sqrt(s[2]), s[4], s[3], s[5], s[6]]


class NBaIoTStat:
    """Incremental N-BaIoT feature vector (115 values, order = headers())."""

    def __init__(self, limit=10**12):
        self.MI, self.H, self.HH, self.JIT, self.HP = (af.incStatDB(limit=limit) for _ in range(5))

    def update(self, IPtype, srcMAC, dstMAC, srcIP, sp, dstIP, dp, size, t):
        s, d = (srcMAC, dstMAC) if sp == "arp" else (srcIP + "/" + sp, dstIP + "/" + dp)
        ch, rev = srcIP + ">" + dstIP, dstIP + ">" + srcIP
        mi, h, hh, jit, hp = [], [], [], [], []
        for L in LAMBDAS:
            mi += self.MI.update_get_1D_Stats(srcMAC + srcIP, t, size, L)
            h += self.H.update_get_1D_Stats(srcIP, t, size, L)
            hh += _pair(self.HH.update_get_1D2D_Stats(ch, rev, t, size, L))
            jit += self.JIT.update_get_1D_Stats(ch, t, 0, L, isTypeDiff=True)
            hp += _pair(self.HP.update_get_1D2D_Stats(s + ">" + d, d + ">" + s, t, size, L))
        return mi + h + hh + jit + hp


def extract(packets):
    """packets: iterable of (timestamp, raw frame bytes). Returns (features float64 [n,115], n_skipped)."""
    st = NBaIoTStat()
    out, skipped = [], 0
    for ts, buf in packets:
        try:
            f = fields(buf)
        except (dpkt.dpkt.UnpackError, ValueError, OSError):
            skipped += 1
            continue
        out.append(st.update(f[0], f[1], f[2], f[3], f[4], f[5], f[6], int(f[7]), float(ts)))
    return np.asarray(out, dtype=np.float64).reshape(-1, 115), skipped


def headers():
    names = []
    for block, stats in [("MI_dir", S1D), ("H", S1D), ("HH", S2D), ("HH_jit", S1D), ("HpHp", S2D)]:
        names += [f"{block}_{L}_{s}" for L in LNAMES for s in stats]
    return names


def f100_index():
    """Primary feature set F100 (amendment 01): all columns except the 15 HH_jit columns."""
    return [i for i, n in enumerate(headers()) if not n.startswith("HH_jit_")]
