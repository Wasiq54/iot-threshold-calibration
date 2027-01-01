"""Step 1: identifier-free per-device feature arrays with global exact-packet de-duplication.
Run: .venv/bin/python -I src/prepare.py"""
import os, sys, json, re, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, multiprocessing as mp
from common import *

def umap(s, f):
    u = pd.unique(s); return s.map(dict(zip(u, [f(v) for v in u])))
def first(v): return v.split(",")[0] if v else ""
def num(v):
    v = first(v)
    try: return float(int(v, 16)) if v.startswith("0x") else float(v)
    except ValueError: return -1.0
def optlen(v): return len(v.replace(":", "")) / 2.0 if v else -1.0

def own_ip(dev):
    j = json.load(open(os.path.join(INV, "per_device", dev + ".json")))
    return next(i for i, _ in j["top_ips_benign"] if re.match(r"192\.168\.(1[7-9]|20)\.", i))

def run(dev):
    out = os.path.join(PROC, dev + ".npz")
    if os.path.exists(out): return dev, None
    df = pd.read_csv(os.path.join(CSV_DIR, dev + ".csv"), dtype=str, keep_default_na=False)
    rowkey = np.load(os.path.join(INV, "rowhash", dev + ".npz"))["h"]
    assert len(rowkey) == len(df)
    t = pd.to_datetime(df["frame.time"].str.replace(" GMT", "", regex=False), format="%b %d, %Y %H:%M:%S.%f")
    X = pd.DataFrame(index=df.index)
    X["frame_len"] = umap(df["frame.len"], num)
    toks = umap(df["frame.protocols"], lambda v: frozenset(v.split(":")))
    for p in PROTOS: X[f"p_{p}"] = toks.map(lambda s, p=p: float(p in s))
    X["ip_proto"] = umap(df["ip.proto"], num); X["ip_flags"] = umap(df["ip.flags"], num); X["ip_tos"] = umap(df["ip.tos"], num)
    X["tcp_flags"] = umap(df["tcp.flags"], num); X["tcp_win"] = umap(df["tcp.window_size_value"], num)
    X["tcp_wscale"] = umap(df["tcp.window_size_scalefactor"], num); X["tcp_pdu"] = umap(df["tcp.pdu.size"], num)
    X["tcp_optlen"] = umap(df["tcp.options"], optlen)
    sp = umap(df["tcp.srcport"].where(df["tcp.srcport"] != "", df["udp.srcport"]), num)
    dp = umap(df["tcp.dstport"].where(df["tcp.dstport"] != "", df["udp.dstport"]), num)
    X["min_port"] = np.where((sp >= 0) & (dp >= 0), np.minimum(sp, dp), np.maximum(sp, dp))
    X["sport_lt1024"] = ((sp >= 0) & (sp < 1024)).astype(float); X["dport_lt1024"] = ((dp >= 0) & (dp < 1024)).astype(float)
    X["outbound"] = (df["ip.src"].map(first) == own_ip(dev)).astype(float)
    X = X[FEATURES].astype(np.float32)
    lab = df["label"].to_numpy()
    keep = lab != "Unknown"
    bp = ((t >= BENIGN_PHASE[0]) & (t <= BENIGN_PHASE[1])).to_numpy()
    np.savez(out, X=X.to_numpy()[keep], y=(lab[keep] != "Benign").astype(np.int8), label=lab[keep].astype("U40"),
             t=(t.astype("int64").to_numpy() / 1e9)[keep], benign_phase=bp[keep], rowkey=rowkey[keep])
    return dev, dict(rows=len(df), unknown=int((~keep).sum()))

if __name__ == "__main__":
    os.makedirs(PROC, exist_ok=True); t0 = time.time()
    devs = sorted(d for d in groups() if d not in EXCLUDED)
    devs.sort(key=lambda d: -os.path.getsize(os.path.join(CSV_DIR, d + ".csv")))
    with mp.Pool(16) as p: res = dict(p.map(run, devs, chunksize=1))
    # global de-duplication of exact packets across files (keep first device in sorted-name order)
    seen = set(); dropped = {}
    for d in sorted(devs):
        z = dict(np.load(os.path.join(PROC, d + ".npz")))
        k = z["rowkey"]; m = np.array([h not in seen for h in k.tolist()]) if seen else np.ones(len(k), bool)
        _, first_idx = np.unique(k, return_index=True); within = np.zeros(len(k), bool); within[first_idx] = True
        m &= within
        dropped[d] = int((~m).sum())
        if dropped[d]:
            np.savez(os.path.join(PROC, d + ".npz"), **{a: v[m] for a, v in z.items()})
        seen.update(k[m].tolist())
    json.dump(dict(prepare=res, dedup_dropped=dropped, seconds=round(time.time() - t0)), open(os.path.join(CHK, "step1_prepare.json"), "w"), indent=1)
    print("done", len(devs), "devices", round(time.time() - t0), "s")
