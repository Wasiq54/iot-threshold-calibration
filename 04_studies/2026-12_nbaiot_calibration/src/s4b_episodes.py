"""Amendment 04: attack/probe episodes in the UNSW captures. Tested by tests/test_s4b_episodes.py.

Scans each original capture (frames sent to the device, per source IPv4 address and UTC clock minute): TCP SYN (SYN set,
ACK clear), ICMP echo requests, distinct device TCP ports SYN'd. A minute is flagged if any count reaches the
thresholds in configs/amendment_04.json; flagged minutes of a source within join_gap_s form one episode, whose window is
extended by margin_s. Inside the window, IPv4 frames to/from the source and ARP frames naming it are excluded. Also
reports the MAC peer counts, partner shares between listed devices and the dependence cluster.

v2 (amendment 05): ARP-spoof episodes (a non-gateway MAC claiming the gateway IP; frames with that MAC are excluded in
the window), check guards on kept frames (gateway claims, public-IP frames via non-gateway MACs, UDP and echo-reply
rates per source-minute), gateway derivation from the data. The amendment-04 IPv4 rule is unchanged.
v3 (deviation S4b-03): the spoof window covers the spoofer's continuous session in the capture (its frames at most
margin_s apart, starting from the joined gateway claims), extended by margin_s.
v4 (amendment 06): a device with an ARP-spoof episode also gets a truncate episode at its earliest window start (every
later frame excluded); the episodes file records the S4b-03 window rule and the truncation rule.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s4b_episodes.py
  -> configs/unsw_episodes.json, results/s4b_traffic_scan.json
"""
import bisect
import collections
import hashlib
import json
import os
import socket
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import dpkt

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
PCAPS = ROOT / "02_datasets" / "downloads" / "unsw_iotraffic" / "extracted" / "pcaps"
A04 = json.loads((STUDY / "configs" / "amendment_04.json").read_text())
RULE = A04["episode_rule"]
A05 = json.loads((STUDY / "configs" / "amendment_05.json").read_text())
A06 = json.loads((STUDY / "configs" / "amendment_06.json").read_text())
TRUNC_RULE = A06["truncation_rule"]
SPOOF_WINDOW_RULE = A06["spoof_window_rule_s4b03"]
GATEWAY = A05["gateway"]
SPOOF_RULE = A05["arp_spoof_rule"]
_GW_MAC = bytes.fromhex(GATEWAY["mac"].replace(":", ""))
_GW_IP = socket.inet_aton(GATEWAY["ip"])


def is_public(ip):
    """ip: 4 bytes. False for private, loopback, link-local, CGNAT, 0/8, multicast, reserved and broadcast."""
    a, b = ip[0], ip[1]
    return not (a in (0, 10, 127) or a >= 224 or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168)
                or (a == 169 and b == 254) or (a == 100 and 64 <= b <= 127))


def iter_frames(path, state):
    """Yield (ts, buf) from a pcap or pcapng; a final block cut short at end of file stops there (state['truncated_tail'])."""
    with open(path, "rb") as f:
        head = f.read(4)
        f.seek(0)
        rd = dpkt.pcapng.Reader(f) if head == b"\x0a\x0d\x0d\x0a" else dpkt.pcap.Reader(f)
        it = iter(rd)
        while True:
            try:
                ts, buf = next(it)
            except StopIteration:
                return
            except dpkt.dpkt.NeedData:
                if f.tell() != os.path.getsize(path):
                    raise
                state["truncated_tail"] = True
                return
            yield float(ts), buf


def scan_file(path, mac, excluder=None, rule=RULE):
    """Counts over all frames; rate statistics over the frames the excluder keeps."""
    m = bytes.fromhex(mac.replace(":", ""))
    n = hits = excluded = 0
    t_first = t_last = None
    peers = collections.Counter()
    syn, echo, ports = collections.Counter(), collections.Counter(), collections.defaultdict(set)
    udp, erep = collections.Counter(), collections.Counter()
    gw_claims, public_via, public_by_mac, arp_claims = [], collections.defaultdict(list), collections.Counter(), collections.Counter()
    state = {}
    for ts, b in iter_frames(path, state):
        n += 1
        t_first = ts if t_first is None else t_first
        t_last = ts
        dst, src = b[0:6], b[6:12]
        if src == m or dst == m:
            hits += 1
        peers[(dst if src == m else src).hex()] += 1
        if excluder is not None and excluder(ts, b):
            excluded += 1
            continue
        et = b[12:14]
        if et == b"\x08\x06" and len(b) >= 42:
            arp_claims[f"{b[22:28].hex()}|{socket.inet_ntoa(b[28:32])}"] += 1
            if b[28:32] == _GW_IP and b[22:28] != _GW_MAC:
                gw_claims.append([b[22:28].hex(), ts])
            continue
        if et != b"\x08\x00" or len(b) < 34:
            continue
        peer_mac, peer_ip = (dst, b[30:34]) if src == m else (src, b[26:30])
        if is_public(peer_ip):
            public_by_mac[peer_mac.hex()] += 1
            if peer_mac != _GW_MAC:
                public_via[peer_mac.hex()].append(ts)
        if src == m:
            continue
        ihl = (b[14] & 15) * 4
        l4, pr = 14 + ihl, b[23]
        key = (socket.inet_ntoa(b[26:30]), int(ts // 60))
        if pr == 6 and len(b) > l4 + 13 and (b[l4 + 13] & 0x12) == 0x02:
            syn[key] += 1
            ports[key].add(int.from_bytes(b[l4 + 2:l4 + 4], "big"))
        elif pr == 1 and len(b) > l4 and b[l4] == 8:
            echo[key] += 1
        elif pr == 1 and len(b) > l4 and b[l4] == 0:
            erep[key] += 1
        elif pr == 17:
            udp[key] += 1
    flagged, mx = [], {"syn": 0, "echo": 0, "ports": 0}
    for key in sorted(set(syn) | set(echo)):
        s, e, p = syn.get(key, 0), echo.get(key, 0), len(ports.get(key, ()))
        if s >= rule["syn_per_min"] or e >= rule["echo_per_min"] or p >= rule["distinct_syn_ports_per_min"]:
            flagged.append([key[0], key[1], s, e, p])
        else:
            mx = {"syn": max(mx["syn"], s), "echo": max(mx["echo"], e), "ports": max(mx["ports"], p)}
    return {"frames": n, "mac_share": hits / n if n else 0.0, "t_first": t_first, "t_last": t_last,
            "truncated_tail": bool(state.get("truncated_tail")), "excluded": excluded, "peers": dict(peers),
            "flagged_minutes": flagged, "max_unflagged": mx, "gw_claims": gw_claims, "public_via": dict(public_via),
            "public_by_mac": dict(public_by_mac), "arp_claims": dict(arp_claims),
            "guards": {"max_udp_src_min": max(udp.values(), default=0), "max_echo_reply_src_min": max(erep.values(), default=0),
                       "gw_claims_by_other": len(gw_claims), "public_via_non_gateway": sum(len(v) for v in public_via.values()),
                       "public_via_share": sum(len(v) for v in public_via.values()) / n if n else 0.0}}


def flag_episodes(flagged_minutes, rule=RULE):
    """Join flagged minutes per source (gap <= join_gap_s) into episodes with windows [t0, t1)."""
    by = collections.defaultdict(list)
    for src, minute, s, e, p in flagged_minutes:
        by[src].append((minute, s, e, p))
    out = []
    for src in sorted(by):
        rows = sorted(by[src])
        groups = [[rows[0]]]
        for r in rows[1:]:
            if (r[0] - groups[-1][-1][0]) * 60 <= rule["join_gap_s"]:
                groups[-1].append(r)
            else:
                groups.append([r])
        for g in groups:
            f, la = g[0][0], g[-1][0]
            out.append({"src": src, "first_min": f, "last_min": la, "t0": f * 60 - rule["margin_s"],
                        "t1": la * 60 + 60 + rule["margin_s"], "n_flagged_minutes": len(g),
                        "max_syn": max(x[1] for x in g), "max_echo": max(x[2] for x in g), "max_ports": max(x[3] for x in g)})
    return out


def mac_times(path, mac):
    m = bytes.fromhex(mac.replace(":", ""))
    return sorted(ts for ts, b in iter_frames(path, {}) if b[0:6] == m or b[6:12] == m)


def _session(T, a, b, gap):
    """Extend [a, b] over the sorted frame times T while consecutive frames are at most gap apart."""
    i, j = bisect.bisect_left(T, a), bisect.bisect_right(T, b) - 1
    while i > 0 and T[i] - T[i - 1] <= gap:
        i -= 1
    while j < len(T) - 1 and T[j + 1] - T[j] <= gap:
        j += 1
    return min(a, T[i]), max(b, T[j])


def flag_spoof_episodes(gw_claims, public_via, rule=SPOOF_RULE, mac_ts=None):
    """Amendment 05 with deviation S4b-03: per spoofing MAC, claims joined by join_gap_s; the group is extended over the
    MAC's continuous session (mac_ts; consecutive frames <= margin_s apart; without mac_ts: up to the last public-IP frame
    via the MAC within join_gap_s after the last claim); window = [session start - margin, session end + margin)."""
    by = collections.defaultdict(list)
    for mac, ts in gw_claims:
        by[mac].append(ts)
    out = []
    for mac in sorted(by):
        ts = sorted(by[mac])
        groups = [[ts[0]]]
        for t in ts[1:]:
            if t - groups[-1][-1] <= rule["join_gap_s"]:
                groups[-1].append(t)
            else:
                groups.append([t])
        pv = sorted(public_via.get(mac, []))
        for g in groups:
            name = ":".join(mac[k:k + 2] for k in range(0, 12, 2))
            if mac_ts is not None and mac_ts.get(mac):
                a, b = _session(mac_ts[mac], g[0], g[-1], rule["margin_s"])
                out.append({"kind": "arp_spoof", "mac": name, "t0": a - rule["margin_s"], "t1": b + rule["margin_s"],
                            "n_claims": len(g), "n_public_via": sum(1 for t in pv if a <= t <= b), "session": [a, b]})
                continue
            inside = [t for t in pv if g[0] - rule["join_gap_s"] <= t <= g[-1] + rule["join_gap_s"]]
            end = max([g[-1]] + inside)
            out.append({"kind": "arp_spoof", "mac": name,
                        "t0": g[0] - rule["margin_s"], "t1": end + rule["margin_s"], "n_claims": len(g), "n_public_via": len(inside)})
    return out


def derive_gateway(public_by_mac, arp_claims):
    """MAC with the most public-IP frames over all captures, and the IP it claims most in ARP."""
    tot, cl = collections.Counter(), collections.Counter()
    for c in public_by_mac.values():
        tot.update(c)
    mac = tot.most_common(1)[0][0]
    for c in arp_claims.values():
        for k, v in c.items():
            sha, spa = k.split("|")
            if sha == mac:
                cl[spa] += v
    return ":".join(mac[k:k + 2] for k in range(0, 12, 2)), cl.most_common(1)[0][0]


def truncation_episodes(spoof_eps):
    """Amendment 06: a device with an ARP-spoof episode is truncated at its earliest window start."""
    return [{"kind": "truncate", "t0": min(e["t0"] for e in spoof_eps)}] if spoof_eps else []


def make_excluder(episodes):
    eps = [(socket.inet_aton(e["src"]), e["t0"], e["t1"]) for e in episodes if "src" in e]
    macs = [(bytes.fromhex(e["mac"].replace(":", "")), e["t0"], e["t1"]) for e in episodes if "mac" in e]
    cut = min((e["t0"] for e in episodes if e.get("kind") == "truncate"), default=None)

    def excluded(ts, b):
        if cut is not None and ts >= cut:
            return True
        for mc, t0, t1 in macs:
            if t0 <= ts < t1 and (b[0:6] == mc or b[6:12] == mc):
                return True
        for ip, t0, t1 in eps:
            if t0 <= ts < t1:
                et = b[12:14]
                if et == b"\x08\x00" and (b[26:30] == ip or b[30:34] == ip):
                    return True
                if et == b"\x08\x06" and (b[28:32] == ip or b[38:42] == ip):
                    return True
        return False
    return excluded


def partner_shares(peers, totals, macs):
    """shares[i][j] = frames of i whose peer is j's MAC / frames of i (listed devices only, nonzero)."""
    hexes = {j: m.replace(":", "").lower() for j, m in macs.items()}
    return {i: {j: peers[i][h] / totals[i] for j, h in hexes.items() if j != i and peers[i].get(h, 0) > 0} for i in peers}


def clusters(shares, thr):
    adj = collections.defaultdict(set)
    for i, row in shares.items():
        for j, v in row.items():
            if v >= thr:
                adj[i].add(j)
                adj[j].add(i)
    seen, out = set(), []
    for i in sorted(adj):
        if i in seen:
            continue
        comp, stack = set(), [i]
        while stack:
            x = stack.pop()
            if x not in comp:
                comp.add(x)
                stack.extend(adj[x] - comp)
        seen |= comp
        out.append(sorted(comp))
    return out


def device_pcaps():
    cfg = json.loads((STUDY / "configs" / "amendment_02.json").read_text())
    files = sorted(os.listdir(PCAPS))
    out = {}
    for d in cfg["devices"]:
        hit = [f for f in files if d["mac"].replace(":", "").lower() in f.lower()]
        if len(hit) != 1:
            raise SystemExit(f"{d['name']}: {len(hit)} pcaps match the MAC")
        out[d["index"]] = (d["name"], d["mac"], PCAPS / hit[0])
    return out


def _scan(args):
    i, mac, path, episodes = args
    return i, scan_file(path, mac, make_excluder(episodes) if episodes is not None else None)


def main():
    t0 = time.time()
    dev = device_pcaps()
    with Pool(len(dev)) as pool:
        first = dict(pool.map(_scan, [(i, m, p, None) for i, (_, m, p) in dev.items()]))
    ip_eps = {i: flag_episodes(first[i]["flagged_minutes"]) for i in dev}
    pairs = sorted({(i, c[0]) for i in dev for c in first[i]["gw_claims"]})
    with Pool(max(1, len(pairs))) as pool:
        mts = pool.starmap(mac_times, [(dev[i][2], m) for i, m in pairs])
    mt = {i: {m: t for (j, m), t in zip(pairs, mts) if j == i} for i in dev}
    sp_eps = {i: flag_spoof_episodes(first[i]["gw_claims"], first[i]["public_via"], mac_ts=mt[i]) for i in dev}
    eps = {i: ip_eps[i] + sp_eps[i] + truncation_episodes(sp_eps[i]) for i in dev}
    with Pool(len(dev)) as pool:                       # second pass on every device: residuals and guards on kept frames
        second = dict(pool.map(_scan, [(i, dev[i][1], dev[i][2], eps[i]) for i in dev]))
    sh = partner_shares({i: first[i]["peers"] for i in dev}, {i: first[i]["frames"] for i in dev}, {i: dev[i][1] for i in dev})
    cl = clusters(sh, A04["dependence"]["partner_share"])
    ep_doc = {"rule": RULE, "spoof_rule": SPOOF_RULE, "spoof_window_rule": SPOOF_WINDOW_RULE, "truncation_rule": TRUNC_RULE,
              "gateway": GATEWAY, "amendments": [A04["document"], A05["document"], A06["document"]],
              "devices": {str(i): eps[i] for i in dev}}
    (STUDY / "configs" / "unsw_episodes.json").write_text(json.dumps(ep_doc, indent=1))
    gmac, gip = derive_gateway({i: first[i]["public_by_mac"] for i in dev}, {i: first[i]["arp_claims"] for i in dev})
    res = {"devices": {}, "flagged": {dev[i][0]: sorted({e["src"] for e in ip_eps[i]}) for i in dev if ip_eps[i]},
           "spoof_flagged": {dev[i][0]: sorted({e["mac"] for e in sp_eps[i]}) for i in dev if sp_eps[i]},
           "truncated_at": {dev[i][0]: truncation_episodes(sp_eps[i])[0]["t0"] for i in dev if sp_eps[i]},
           "gateway_derived": {"mac": gmac, "ip": gip},
           "partner_shares": {dev[i][0]: {dev[j][0]: round(v, 5) for j, v in sorted(row.items())} for i, row in sh.items()},
           "clusters": [[dev[i][0] for i in c] for c in cl],
           "episodes_sha256": hashlib.sha256((STUDY / "configs" / "unsw_episodes.json").read_bytes()).hexdigest()}
    for i in dev:
        r, k = first[i], second[i]
        top = sorted(r["peers"].items(), key=lambda x: -x[1])[:5]
        res["devices"][str(i)] = {"name": dev[i][0], "pcap": dev[i][2].name, "frames": r["frames"], "mac_share": r["mac_share"],
                                  "t_first": r["t_first"], "t_last": r["t_last"], "truncated_tail": r["truncated_tail"],
                                  "max_unflagged": r["max_unflagged"], "top_peers": top, "episodes": eps[i],
                                  "excluded": k["excluded"], "flagged_after_exclusion": k["flagged_minutes"],
                                  "guards_all_frames": r["guards"], "guards_kept": k["guards"]}
    res["seconds"] = round(time.time() - t0, 1)
    (STUDY / "results" / "s4b_traffic_scan.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"flagged": res["flagged"], "spoof_flagged": res["spoof_flagged"], "gateway": res["gateway_derived"],
                      "clusters": res["clusters"], "excluded": {dev[i][0]: res["devices"][str(i)]["excluded"] for i in dev if eps[i]},
                      "seconds": res["seconds"]}))


if __name__ == "__main__":
    sys.exit(main())
