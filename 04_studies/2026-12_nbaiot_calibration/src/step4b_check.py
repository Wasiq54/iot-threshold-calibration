"""Step 4b end check (amendment 02 §3). Must-rules fixed 2026-12-15 before the audit ran. Writes checkpoints/step4b_check.json.
v2 (deviation_s4b_02): M3 uses SUMMARY_CORRECTIONS for the two devices whose counts the official table swaps; M3b verifies it.
v3 (amendment 04): M3 subtracts the excluded episode frames; M3x exact frame accounting against an independent block
counter (no dpkt); M3c labelled-MAC share and span for all 25 devices; M9 episode rule; M10 dependence cluster; pcc report.
v4 (amendment 05, deviation S4b-03): an independent reader and scan (no dpkt, no s4b_episodes) recompute frames, excluded
frames, MAC share, spans, flagged minutes on kept frames, guards (M11) and the partner cluster; M9 adds the ARP-spoof rule;
M5/M6 cover the F90 extra rows.
v5 (amendment 06): truncate episodes (capture cut after a man-in-the-middle) in the independent scan; M9 adds the
truncation rule and compares the flagged IPv4 sources and gateway claimers derived independently from all frames.

Recomputes from the files (does not trust results/s4b_unsw_audit.json): file integrity, packet counts, timestamp-like
jitter, and the cross-device shared rows with an independent method (np.unique over the pooled rows, with a known-answer
self-test), then compares them with configs/unsw_drop_rows.json.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step4b_check.py   (exit 0 = passed)
"""
import csv
import datetime as dt
import hashlib
import collections
import json
import math
import mmap
import socket
import struct
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import dpkt
import numpy as np

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
DATA = STUDY / "data" / "processed_unsw"
sys.path.insert(0, str(STUDY / "src"))
import fe_dpkt as FE  # noqa: E402

H = FE.headers()
F100 = [j for j, h in enumerate(H) if not h.startswith("HH_jit_")]
F65 = [j for j in F100 if not H[j].startswith("HpHp_")]
JM = [j for j, h in enumerate(H) if h.startswith("HH_jit_") and h.endswith("_mean")]
TRUNC_ALLOWED = {6}           # deviation_s4b_01 (CanaryCamera); any other truncated capture needs its own record
FROZEN_S4B = ["src/fe_dpkt.py", "tests/test_s4b.py", "src/s4b_extract_unsw.py", "tests/test_s4b_extract.py",
              "src/s4b_launch_unsw.py", "tests/test_s4b_launch.py", "src/s4b_audit_unsw.py", "tests/test_s4b_audit.py",
              "src/step4b_check.py", "configs/amendment_02.json", "amendments/amendment_02_2026-12-15.md",
              "amendments/deviation_s4b_01_2026-12-15.md", "amendments/deviation_s4b_02_2026-12-15.md",
              "tests/test_step4b_check.py", "amendments/amendment_04_2026-12-15.md", "configs/amendment_04.json",
              "src/s4b_episodes.py", "tests/test_s4b_episodes.py", "amendments/amendment_05_2026-12-15.md",
              "configs/amendment_05.json", "amendments/deviation_s4b_03_2026-12-15.md",
              "amendments/amendment_06_2026-12-15.md", "configs/amendment_06.json"]
TESTS = ["tests/test_s4b.py", "tests/test_s4b_extract.py", "tests/test_s4b_launch.py", "tests/test_s4b_audit.py",
         "tests/test_step4b_check.py", "tests/test_s4b_episodes.py"]
A04 = json.loads((STUDY / "configs" / "amendment_04.json").read_text())
SCAN = STUDY / "results" / "s4b_traffic_scan.json"
EPISODES = STUDY / "configs" / "unsw_episodes.json"
PCC = {H[j]: j for j in F100 if H[j].endswith("_pcc")}
F90 = [j for j in F100 if not H[j].endswith("_pcc")]
A05 = json.loads((STUDY / "configs" / "amendment_05.json").read_text())
A06 = json.loads((STUDY / "configs" / "amendment_06.json").read_text())
SUMMARY_CSV = ROOT / "02_datasets" / "downloads" / "unsw_iotraffic" / "device_pcap_summary.csv"
PCAPS = ROOT / "02_datasets" / "downloads" / "unsw_iotraffic" / "extracted" / "pcaps"
SUMMARY_CORRECTIONS = {20: 944_000, 21: 686_000}   # deviation_s4b_02: the official table swaps these two packet counts


def parse_k(v):
    """'4,667k' -> 4667000; '<1k' -> None."""
    v = v.strip()
    return None if v.startswith("<") else int(v.rstrip("k").replace(",", "")) * 1000


def summary_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        out = {}
        for r in csv.DictReader(f):
            d = lambda s: dt.datetime.strptime(s.strip(), "%d/%m/%Y").date()  # noqa: E731
            out[r["Device Name"].strip()] = {"mac": r["Device MAC Address"].strip().lower(), "first": d(r["First Seen"]),
                                             "last": d(r["Last Seen"]), "packets": parse_k(r["Number of Packets"])}
    return out


def pure_swap(corr, rows):
    """corr: {device name: corrected count}. Accept only a permutation of the listed values that changes every one."""
    listed = [rows[n]["packets"] for n in corr]
    return len(corr) >= 2 and sorted(corr.values()) == sorted(listed) and all(corr[n] != rows[n]["packets"] for n in corr)


def span_matches(t_first, t_last, row, tol_days=1):
    f = dt.datetime.fromtimestamp(t_first, dt.timezone.utc).date()
    l_ = dt.datetime.fromtimestamp(t_last, dt.timezone.utc).date()
    return abs((f - row["first"]).days) <= tol_days and abs((l_ - row["last"]).days) <= tol_days


def mac_share(path, mac):
    """Fraction of Ethernet frames with the MAC as source or destination (pcap or pcapng)."""
    m = bytes.fromhex(mac.replace(":", ""))
    n = hit = 0
    with open(path, "rb") as f:
        head = f.read(4)
        f.seek(0)
        rd = dpkt.pcapng.Reader(f) if head == b"\x0a\x0d\x0d\x0a" else dpkt.pcap.Reader(f)
        for _, b in rd:
            n += 1
            hit += b[0:6] == m or b[6:12] == m
    return hit / n if n else 0.0


def count_frames(path):
    """Independent frame count (no dpkt): complete packet records of a pcap, or EPB/SPB/PB blocks of a pcapng.
    Returns (count, truncated) where truncated means the file ends inside a record or block."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        size, n = len(mm), 0
        if mm[0:4] == b"\x0a\x0d\x0d\x0a":
            off, e = 0, "<"
            while off < size:
                if off + 12 > size:
                    return n, True
                if mm[off:off + 4] == b"\x0a\x0d\x0d\x0a":
                    e = "<" if mm[off + 8:off + 12] == b"\x4d\x3c\x2b\x1a" else ">"
                typ, ln = struct.unpack_from(e + "II", mm, off)
                if ln < 12 or ln % 4:
                    raise ValueError(f"{path}: bad block length {ln} at {off}")
                if off + ln > size:
                    return n, True
                n += typ in (2, 3, 6)
                off += ln
            return n, False
        magic = mm[0:4]
        e = "<" if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
        off = 24
        while off < size:
            if off + 16 > size:
                return n, True
            incl = struct.unpack_from(e + "I", mm, off + 8)[0]
            if off + 16 + incl > size:
                return n, True
            n += 1
            off += 16 + incl
        return n, False


def iter_records(path, state=None):
    """Independent reader (no dpkt): yields (ts, frame bytes) from a pcap (us or ns) or a pcapng (EPB; if_tsresol)."""
    state = {} if state is None else state
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        size = len(mm)
        if mm[0:4] == b"\x0a\x0d\x0d\x0a":
            off, e, res = 0, "<", []
            while off < size:
                if off + 12 > size:
                    state["truncated"] = True
                    return
                if mm[off:off + 4] == b"\x0a\x0d\x0d\x0a":
                    e = "<" if mm[off + 8:off + 12] == b"\x4d\x3c\x2b\x1a" else ">"
                    res = []
                typ, ln = struct.unpack_from(e + "II", mm, off)
                if off + ln > size:
                    state["truncated"] = True
                    return
                if typ == 1:                                       # interface description: look for if_tsresol (9)
                    r, o = 1e-6, off + 16
                    while o + 4 <= off + ln - 4:
                        code, olen = struct.unpack_from(e + "HH", mm, o)
                        if code == 0:
                            break
                        if code == 9:
                            v = mm[o + 4]
                            r = 2.0 ** -(v & 0x7F) if v & 0x80 else 10.0 ** -v
                        o += 4 + olen + (-olen % 4)
                    res.append(r)
                elif typ == 6:
                    iface, hi, lo, cap = struct.unpack_from(e + "IIII", mm, off + 8)
                    yield ((hi << 32) | lo) * res[iface], bytes(mm[off + 28:off + 28 + cap])
                elif typ in (2, 3):
                    raise ValueError(f"{path}: packet block type {typ} not handled")
                off += ln
            return
        magic = mm[0:4]
        e = "<" if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
        frac = 1e-9 if magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d") else 1e-6
        off = 24
        while off < size:
            if off + 16 > size:
                state["truncated"] = True
                return
            sec, sub, incl = struct.unpack_from(e + "III", mm, off)
            if off + 16 + incl > size:
                state["truncated"] = True
                return
            yield sec + sub * frac, bytes(mm[off + 16:off + 16 + incl])
            off += 16 + incl


def _public(ip):
    a, b = ip[0], ip[1]
    if a in (0, 10, 127) or a >= 224:
        return False
    return not ((a == 172 and 16 <= b <= 31) or (a == 192 and b == 168) or (a == 169 and b == 254) or (a == 100 and 64 <= b <= 127))


def indep_scan(path, mac, episodes, gateway, rule=None):
    """Independent recomputation of the amendment 04/05 quantities for one capture (kept frames after the episodes)."""
    rule = rule or A04["episode_rule"]
    m = bytes.fromhex(mac.replace(":", ""))
    gwm, gwip = bytes.fromhex(gateway["mac"].replace(":", "")), socket.inet_aton(gateway["ip"])
    ipw = [(socket.inet_aton(x["src"]), x["t0"], x["t1"]) for x in episodes if "src" in x]
    mw = [(bytes.fromhex(x["mac"].replace(":", "")), x["t0"], x["t1"]) for x in episodes if "mac" in x]
    cut = min((x["t0"] for x in episodes if x.get("kind") == "truncate"), default=None)
    claimers, syn_a, echo_a, ports_a = set(), collections.Counter(), collections.Counter(), collections.defaultdict(set)
    n = hits = exc = gwo = pubvia = 0
    t_first = t_last = None
    peers = collections.Counter()
    syn, echo, erep, udp = (collections.Counter() for _ in range(4))
    ports = collections.defaultdict(set)
    st = {}
    for ts, b in iter_records(path, st):
        n += 1
        t_first = ts if t_first is None else t_first
        t_last = ts
        dst, src, et = b[0:6], b[6:12], b[12:14]
        hits += src == m or dst == m
        peers[(dst if src == m else src).hex()] += 1
        if et == b"\x08\x06" and len(b) >= 42 and b[28:32] == gwip and b[22:28] != gwm:     # all frames: gateway claimers
            claimers.add(b[22:28])
        elif et == b"\x08\x00" and len(b) >= 34 and src != m:                              # all frames: flagged sources
            l4a, ka = 14 + (b[14] & 15) * 4, (b[26:30], int(ts // 60))
            if b[23] == 6 and len(b) > l4a + 13 and (b[l4a + 13] & 0x12) == 0x02:
                syn_a[ka] += 1
                ports_a[ka].add(b[l4a + 2:l4a + 4])
            elif b[23] == 1 and len(b) > l4a and b[l4a] == 8:
                echo_a[ka] += 1
        drop = (cut is not None and ts >= cut) or any(t0 <= ts < t1 and (dst == mc or src == mc) for mc, t0, t1 in mw)
        if not drop and et == b"\x08\x00":
            drop = any(t0 <= ts < t1 and (b[26:30] == ip or b[30:34] == ip) for ip, t0, t1 in ipw)
        elif not drop and et == b"\x08\x06":
            drop = any(t0 <= ts < t1 and (b[28:32] == ip or b[38:42] == ip) for ip, t0, t1 in ipw)
        if drop:
            exc += 1
            continue
        if et == b"\x08\x06":
            gwo += len(b) >= 42 and b[28:32] == gwip and b[22:28] != gwm
            continue
        if et != b"\x08\x00" or len(b) < 34:
            continue
        pm, pip = (dst, b[30:34]) if src == m else (src, b[26:30])
        pubvia += _public(pip) and pm != gwm
        if src == m:
            continue
        l4, pr = 14 + (b[14] & 15) * 4, b[23]
        key = (b[26:30], int(ts // 60))
        if pr == 6 and len(b) > l4 + 13 and (b[l4 + 13] & 0x12) == 0x02:
            syn[key] += 1
            ports[key].add(b[l4 + 2:l4 + 4])
        elif pr == 1 and len(b) > l4:
            if b[l4] == 8:
                echo[key] += 1
            elif b[l4] == 0:
                erep[key] += 1
        elif pr == 17:
            udp[key] += 1
    flagged = [[socket.inet_ntoa(k[0]), k[1], syn.get(k, 0), echo.get(k, 0), len(ports.get(k, ()))]
               for k in sorted(set(syn) | set(echo))
               if syn.get(k, 0) >= rule["syn_per_min"] or echo.get(k, 0) >= rule["echo_per_min"]
               or len(ports.get(k, ())) >= rule["distinct_syn_ports_per_min"]]
    fl_all = sorted({socket.inet_ntoa(k[0]) for k in set(syn_a) | set(echo_a)
                     if syn_a.get(k, 0) >= rule["syn_per_min"] or echo_a.get(k, 0) >= rule["echo_per_min"]
                     or len(ports_a.get(k, ())) >= rule["distinct_syn_ports_per_min"]})
    return {"frames": n, "excluded": exc, "mac_share": hits / n if n else 0.0, "t_first": t_first, "t_last": t_last,
            "flagged_sources_all": fl_all, "gw_claimers_all": sorted(":".join(f"{x:02x}" for x in c) for c in claimers),
            "truncated": bool(st.get("truncated")), "flagged": flagged, "gw_claims_by_other": int(gwo),
            "public_via_non_gateway": int(pubvia), "public_via_share": pubvia / n if n else 0.0,
            "max_udp_src_min": max(udp.values(), default=0), "max_echo_reply_src_min": max(erep.values(), default=0),
            "peers": dict(peers)}


def _iscan(args):
    return indep_scan(*args)


def own_clusters(peers, totals, macs, thr):
    hx = {i: m.replace(":", "").lower() for i, m in macs.items()}
    adj = collections.defaultdict(set)
    for i in peers:
        for j in peers:
            if i != j and (peers[i].get(hx[j], 0) / totals[i] >= thr or peers[j].get(hx[i], 0) / totals[j] >= thr):
                adj[i].add(j)
    out, seen = [], set()
    for i in sorted(adj):
        if i not in seen:
            comp, todo = set(), [i]
            while todo:
                x = todo.pop()
                if x not in comp:
                    comp.add(x)
                    todo += list(adj[x])
            seen |= comp
            out.append(sorted(comp))
    return out


def truncation_ok(eps):
    """Amendment 06: exactly one truncate episode, at the earliest ARP-spoof window start, iff the device has ARP-spoof episodes."""
    sp = [e["t0"] for e in eps if e.get("kind") == "arp_spoof"]
    tr = [e for e in eps if e.get("kind") == "truncate"]
    return tr == ([{"kind": "truncate", "t0": min(sp)}] if sp else [])


def gateway_matches(derived, cfg):
    return derived.get("mac") == cfg["mac"] and derived.get("ip") == cfg["ip"]


def accounting_ok(meta, scan_frames, scan_excluded):
    ex = meta.get("excluded_frames", 0)
    return ex == scan_excluded and meta["packets_parsed"] + meta["frames_skipped"] + ex == scan_frames


def pcc_report(X, cols, thr):
    A = np.abs(np.asarray(X, dtype=np.float64)[:, list(cols.values())])
    return {"rows_any_gt": round(float((A > thr).any(1).mean()), 6),
            "max_abs": {c: round(float(A[:, k].max()), 6) for k, c in enumerate(cols)}}


def shared_mask(B, cols):
    """Per device, a boolean mask of rows whose float32 vector (cols) occurs in another device."""
    devs = list(B)
    X = np.ascontiguousarray(np.concatenate([np.asarray(B[d], np.float32)[:, cols] for d in devs]) + np.float32(0.0))
    lab = np.concatenate([np.full(len(B[d]), k, dtype=np.int64) for k, d in enumerate(devs)])
    _, inv = np.unique(X.view(np.dtype((np.void, X.shape[1] * 4))).ravel(), return_inverse=True)
    inv = inv.ravel()
    pairs = np.unique(np.stack([inv, lab], 1), axis=0)
    ndev = np.bincount(pairs[:, 0], minlength=int(inv.max()) + 1)
    m, out, o = ndev[inv] > 1, {}, 0
    for d in devs:
        out[d] = m[o:o + len(B[d])]
        o += len(B[d])
    return out


def selftest():
    B = {0: np.array([[1, 2], [3, 4], [5, 6], [1, 2]], np.float32), 1: np.array([[3, 4], [7, 8]], np.float32),
         2: np.array([[-0.0, 1], [9, 9]], np.float32), 3: np.array([[0.0, 1]], np.float32)}
    m = shared_mask(B, [0, 1])
    return (m[0].tolist() == [False, True, False, False] and m[1].tolist() == [True, False]
            and m[2].tolist() == [True, False] and m[3].tolist() == [True])


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    cfg = json.loads((STUDY / "configs" / "amendment_02.json").read_text())
    frozen = json.loads((STUDY / "configs" / "frozen_hashes.json").read_text())["sha256"]
    M = cfg["max_rows_per_device"]
    must, info, B = {}, {"devices": {}}, {}

    must["selftest_shared_mask"] = selftest()
    must["frozen_hashes"] = {f: frozen.get(f) == sha(STUDY / f) for f in FROZEN_S4B}
    must["unit_tests"] = {t: subprocess.run([sys.executable, "-I", str(STUDY / t)], capture_output=True, cwd="/tmp").returncode == 0
                          for t in TESTS}

    files, counts, skipped, jit, trunc, metas = {}, {}, {}, {}, {}, {}
    for d in cfg["devices"]:
        i = d["index"]
        mp = DATA / f"dev{i}_meta.json"
        if not mp.exists():
            files[i] = False
            continue
        m = json.loads(mp.read_text())
        X32 = np.load(DATA / f"dev{i}_benign.npy")
        X64 = np.load(DATA / f"dev{i}_benign_f64.npy")
        n, s = m["packets_parsed"], m["s"]
        files[i] = bool(X32.shape == X64.shape == (m["rows"], 115) and s == max(1, math.ceil(n / M)) and m["rows"] == -(-n // s)
                        and hashlib.sha256(np.ascontiguousarray(X32).tobytes()).hexdigest() == m["sha256_f32"]
                        and np.array_equal(X32, X64.astype(np.float32)) and bool(np.isfinite(X64).all())
                        and d["mac"].replace(":", "").lower() in m["pcap"].lower()
                        and m["extractor_sha256"] == frozen["src/fe_dpkt.py"])
        fr = n + m["frames_skipped"]
        exp = SUMMARY_CORRECTIONS.get(i, d["summary_packets"]) - m.get("excluded_frames", 0)
        counts[i] = abs(fr - exp) / exp <= 0.05
        metas[i] = m
        skipped[i] = m["frames_skipped"] / fr <= 0.01
        jit[i] = int((X64[:, JM] > (m["t_last"] - m["t_first"]) + 1.0).any(1).sum()) == 0
        trunc[i] = bool(m.get("truncated_tail", False))
        info["devices"][i] = {"name": d["name"], "rows": m["rows"], "packets_parsed": n, "frames_skipped": m["frames_skipped"],
                              "summary": d["summary_packets"], "summary_expected": exp, "rel_diff": round((fr - exp) / exp, 5),
                              "rel_diff_uncorrected": round((fr - d["summary_packets"]) / d["summary_packets"], 5),
                              "excluded_frames": m.get("excluded_frames", 0), "s": s, "truncated_tail": trunc[i],
                              "seconds": m["seconds"], "pcc": pcc_report(X64, PCC, A04["pcc_report"]["threshold_abs"])}
        B[i] = X32
        del X64
    must["M1_files_complete_and_consistent"] = files
    must["M2_frames_skipped_le_1pct"] = skipped
    must["M3_frames_vs_summary_within_5pct"] = counts
    rows = summary_rows(SUMMARY_CSV)
    byidx = {d["index"]: d for d in cfg["devices"]}
    corr = {byidx[i]["name"]: v for i, v in SUMMARY_CORRECTIONS.items()}
    m3b = {"summary_csv_sha256": sha(SUMMARY_CSV) == cfg["summary_csv_sha256"], "pure_swap": pure_swap(corr, rows)}
    for i in SUMMARY_CORRECTIONS:
        d, m = byidx[i], metas.get(i)
        share = mac_share(PCAPS / m["pcap"], d["mac"]) if m else 0.0
        info.setdefault("summary_corrections", {})[i] = {"name": d["name"], "listed": rows[d["name"]]["packets"],
                                                          "corrected": SUMMARY_CORRECTIONS[i], "mac_share": share}
        m3b[f"{i}_span_matches_own_row"] = bool(m) and span_matches(m["t_first"], m["t_last"], rows[d["name"]])
        m3b[f"{i}_mac_share_eq_1"] = share == 1.0
    must["M3b_summary_corrections_verified"] = m3b

    sc = json.loads(SCAN.read_text())
    sd = {int(k): v for k, v in sc["devices"].items()}
    epdoc = json.loads(EPISODES.read_text())
    gw = A05["gateway"]
    with Pool(len(sd)) as pool:                       # independent reader and scan (no dpkt, no s4b_episodes)
        ind = dict(zip(sd, pool.map(_iscan, [(PCAPS / sd[i]["pcap"], byidx[i]["mac"], epdoc["devices"][str(i)], gw) for i in sd])))
    info["independent_scan"] = {i: {k: v for k, v in r.items() if k != "peers"} for i, r in ind.items()}
    must["M3x_exact_frame_accounting"] = {
        i: bool(i in metas and ind[i]["frames"] == sd[i]["frames"] and ind[i]["truncated"] == (i in TRUNC_ALLOWED)
                and ind[i]["excluded"] == sd[i]["excluded"] and accounting_ok(metas[i], ind[i]["frames"], ind[i]["excluded"]))
        for i in byidx}
    must["M3c_mac_share_and_span_all_devices"] = {
        i: bool(ind[i]["mac_share"] == 1.0 and byidx[i]["mac"].replace(":", "").lower() in sd[i]["pcap"].lower()
                and span_matches(ind[i]["t_first"], ind[i]["t_last"], rows[byidx[i]["name"]])
                and abs(ind[i]["t_first"] - sd[i]["t_first"]) < 1e-5 and abs(ind[i]["t_last"] - sd[i]["t_last"]) < 1e-5)
        for i in byidx}
    m9 = {"flagged_equals_expected": sc["flagged"] == A04["expected_flagged_from_diagnostic"],
          "spoof_flagged_equals_expected": sc["spoof_flagged"] == A05["expected_spoof_from_diagnostic"],
          "gateway_derived_equals_config": gateway_matches(sc["gateway_derived"], gw),
          "no_flagged_minute_left_independent": all(not r["flagged"] for r in ind.values()),
          "no_flagged_minute_left_scan": all(not v["flagged_after_exclusion"] for v in sd.values()),
          "episodes_file_sha": sha(EPISODES) == sc["episodes_sha256"],
          "rules_match_amendments": (epdoc["rule"] == A04["episode_rule"] and epdoc["spoof_rule"] == A05["arp_spoof_rule"]
                                     and epdoc["spoof_window_rule"] == A06["spoof_window_rule_s4b03"]
                                     and epdoc["truncation_rule"] == A06["truncation_rule"]),
          "flagged_sources_independent_equal_scan": {byidx[i]["name"]: r["flagged_sources_all"] for i, r in ind.items()
                                                     if r["flagged_sources_all"]} == sc["flagged"],
          "gateway_claimers_independent_equal_scan": {byidx[i]["name"]: r["gw_claimers_all"] for i, r in ind.items()
                                                      if r["gw_claimers_all"]} == sc["spoof_flagged"],
          "truncation_equals_expected": ({byidx[i]["name"]: e["t0"] for i in byidx for e in epdoc["devices"][str(i)]
                                          if e.get("kind") == "truncate"}
                                         == sc["truncated_at"] == A06["expected_truncation_from_diagnostic"])}
    for i in byidx:
        eps, m = epdoc["devices"][str(i)], metas.get(i, {})
        m9[f"{i}_truncation_rule"] = truncation_ok(eps)
        if eps:
            m9[f"{i}_meta_episodes"] = bool(m.get("episodes") == eps and m.get("episodes_sha256") == sha(EPISODES)
                                            and m.get("extract_script_sha256") == frozen["src/s4b_extract_unsw.py"]
                                            and m.get("excluded_frames") == sd[i]["excluded"] > 0)
        else:
            m9[f"{i}_no_episode_no_exclusion"] = m.get("excluded_frames", 0) == 0 and sd[i]["excluded"] == 0 == ind[i]["excluded"]
    must["M9_episode_rules_applied"] = m9
    names = {i: byidx[i]["name"] for i in byidx}
    oc = own_clusters({i: ind[i]["peers"] for i in ind}, {i: ind[i]["frames"] for i in ind}, {i: byidx[i]["mac"] for i in byidx},
                      A04["dependence"]["partner_share"])
    must["M10_dependence_cluster"] = (sc["clusters"] == [A04["dependence"]["expected_cluster"]]
                                      and [[names[i] for i in c] for c in oc] == sc["clusters"])
    g = A05["check_guards_on_kept_frames"]
    must["M11_guards_on_kept_frames"] = {
        i: bool(r["gw_claims_by_other"] == 0 and r["public_via_share"] <= g["public_ip_frames_via_non_gateway_mac_max_share"]
                and r["max_udp_src_min"] < g["udp_per_source_minute_max"]
                and r["max_echo_reply_src_min"] < g["icmp_echo_reply_per_source_minute_max"]) for i, r in ind.items()}
    must["M4_no_timestamp_like_jitter"] = jit
    must["M4b_truncated_tail_only_with_deviation"] = all((not t) or i in TRUNC_ALLOWED for i, t in trunc.items())

    if all(files.get(d["index"]) for d in cfg["devices"]):
        mk = {name: shared_mask(B, cols) for name, cols in (("F100", F100), ("F65", F65))}
        union = {i: np.flatnonzero(mk["F100"][i] | mk["F65"][i]).tolist() for i in B}
        info["shared_rows_independent"] = {name: {i: int(v[i].sum()) for i in B} for name, v in mk.items()}
        dp = STUDY / "configs" / "unsw_drop_rows.json"
        drop = json.loads(dp.read_text())["rows"] if dp.exists() else {}
        must["M5_drop_file_equals_independent_shared_rows"] = {i: drop.get(str(i)) == union[i] for i in B}
        m90 = shared_mask(B, F90)
        extra = {i: sorted(set(np.flatnonzero(m90[i]).tolist()) - set(union[i])) for i in B}
        ex_file = json.loads(dp.read_text()).get("rows_F90_extra", {}) if dp.exists() else {}
        info["F90_extra_rows"] = {i: len(v) for i, v in extra.items()}
        must["M5b_F90_extra_rows_equal_independent"] = {i: ex_file.get(str(i)) == extra[i] for i in B}
        C = {i: np.delete(B[i], union[i], axis=0) for i in B}
        C90 = {i: np.delete(B[i], sorted(set(union[i]) | set(extra[i])), axis=0) for i in B}
        must["M6_no_shared_rows_after_drop"] = (all(not v[i].any() for v in (shared_mask(C, F100), shared_mask(C, F65)) for i in C)
                                                and all(not v.any() for v in shared_mask(C90, F90).values()))
        ev = {i: len(C[i]) - int(0.30 * len(C[i])) for i in C}
        info["eval_rows_after_drop"] = ev
        ev90 = {i: len(C90[i]) - int(0.30 * len(C90[i])) for i in C90}
        info["eval_rows_after_drop_F90"] = ev90
        must["M7_eval_rows_ge_10000"] = {i: ev[i] >= 10_000 and ev90[i] >= 10_000 for i in C}
        ap = STUDY / "results" / "s4b_unsw_audit.json"
        au = json.loads(ap.read_text()) if ap.exists() else {}
        must["M8_audit_complete_and_consistent"] = (len(au.get("integrity", {})) == 25 and
                                                    {int(k): v["eval"] for k, v in au.get("after_drop", {}).items()} == ev)
    else:
        must["M5_M8"] = False

    def ok(v):
        return all(ok(x) for x in v.values()) if isinstance(v, dict) else bool(v)
    res = {"step": "S4b", "passed": ok(must), "must": must, **info}
    (STUDY / "checkpoints" / "step4b_check.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"passed": res["passed"], "failed": [k for k, v in must.items() if not ok(v)]}))
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
