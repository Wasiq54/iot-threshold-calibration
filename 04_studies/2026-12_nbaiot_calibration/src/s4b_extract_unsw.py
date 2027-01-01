"""Step 4b: N-BaIoT-compatible features for one UNSW-IoTraffic device pcap (amendment 02 §2; tested by tests/test_s4b_extract.py).

Pass 1 counts parsed packets n (a capture cut short in its final block stops there, flagged truncated_tail) (frames that fe_dpkt.fields() parses). Pass 2 computes the 115 features on EVERY parsed
packet (exact damped statistics) and keeps packet j (0-based over parsed packets) if j % s == 0, s = ceil(n / max_rows).
Outputs in OUT_DIR (atomic: tmp file + os.replace; a finished device is skipped on re-run):
  dev<IDX>_benign_f64.npy, dev<IDX>_benign.npy (float32), dev<IDX>_meta.json (written last = completion marker).

v3 (amendment 04): --episodes FILE (configs/unsw_episodes.json) skips, in both passes, the frames that
s4b_episodes.make_excluder flags for device IDX; they are counted in excluded_frames and never reach the features.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s4b_extract_unsw.py PCAP IDX OUT_DIR [--max-rows 200000]
     [--episodes FILE]
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import dpkt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fe_dpkt as FE  # noqa: E402


def frames(path, state, excluder=None):
    """Yield (ts, buf, fields or None). A capture whose final block is cut short at end of file (pcapng NeedData at
    EOF) stops at the last complete block and sets state["truncated_tail"]; any other read error is raised."""
    f, rdr = FE.reader(path)
    if hasattr(rdr, "datalink") and rdr.datalink() != dpkt.pcap.DLT_EN10MB:
        raise SystemExit(f"{path}: link type {rdr.datalink()} is not Ethernet")
    it = iter(rdr)
    try:
        while True:
            try:
                ts, buf = next(it)
            except StopIteration:
                break
            except dpkt.dpkt.NeedData:
                if f.tell() != os.path.getsize(path):
                    raise
                state["truncated_tail"] = True
                break
            if excluder is not None and excluder(float(ts), buf):
                state["excluded"] = state.get("excluded", 0) + 1
                continue
            try:
                yield float(ts), buf, FE.fields(buf)
            except (dpkt.dpkt.UnpackError, ValueError, OSError):
                yield float(ts), buf, None
    finally:
        f.close()


def save_npy(path, arr):
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pcap")
    ap.add_argument("idx", type=int)
    ap.add_argument("out")
    ap.add_argument("--max-rows", type=int, default=200_000)
    ap.add_argument("--episodes", default=None)
    a = ap.parse_args()
    episodes, ep_sha, excluder = [], None, None
    if a.episodes:
        import s4b_episodes as EP
        raw = Path(a.episodes).read_bytes()
        ep_sha = hashlib.sha256(raw).hexdigest()
        episodes = json.loads(raw)["devices"].get(str(a.idx), [])
        excluder = EP.make_excluder(episodes) if episodes else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_p = out / f"dev{a.idx}_meta.json"
    if meta_p.exists():
        print(f"skip: {meta_p} exists (device already finished)")
        return
    t0 = time.time()
    n = skipped = 0
    state = {"truncated_tail": False}
    for _, _, f in frames(a.pcap, state, excluder):
        if f is None:
            skipped += 1
        else:
            n += 1
    if n == 0:
        raise SystemExit("no parsable packets")
    s = max(1, math.ceil(n / a.max_rows))
    print(f"pass 1: {n} parsed, {skipped} skipped, s = {s} ({time.time() - t0:.0f} s)", flush=True)

    st = FE.NBaIoTStat()
    rows, j, t_first, t_last = [], 0, None, None
    excluded = state.get("excluded", 0)
    state2 = {"truncated_tail": False}
    for ts, _, f in frames(a.pcap, state2, excluder):
        if f is None:
            continue
        v = st.update(f[0], f[1], f[2], f[3], f[4], f[5], f[6], int(f[7]), ts)
        if j % s == 0:
            rows.append(v)
        t_first = ts if t_first is None else t_first
        t_last = ts
        j += 1
        if j % 1_000_000 == 0:
            print(f"pass 2: {j}/{n} packets ({time.time() - t0:.0f} s)", flush=True)
    if j != n or state2.get("excluded", 0) != excluded:
        raise SystemExit(f"pass 2 parsed {j} packets / excluded {state2.get('excluded', 0)}, pass 1 {n} / {excluded}")
    X64 = np.asarray(rows, dtype=np.float64).reshape(-1, 115)
    X32 = X64.astype(np.float32)
    save_npy(out / f"dev{a.idx}_benign_f64.npy", X64)
    save_npy(out / f"dev{a.idx}_benign.npy", X32)
    meta = {"pcap": Path(a.pcap).name, "idx": a.idx, "packets_parsed": n, "frames_skipped": skipped, "max_rows": a.max_rows,
            "s": s, "rows": int(X64.shape[0]), "truncated_tail": state["truncated_tail"], "finite": bool(np.isfinite(X64).all()), "t_first": t_first, "t_last": t_last,
            "sha256_f32": hashlib.sha256(X32.tobytes()).hexdigest(), "seconds": round(time.time() - t0, 1),
            "extractor_sha256": hashlib.sha256((Path(__file__).parent / "fe_dpkt.py").read_bytes()).hexdigest(),
            "extract_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "excluded_frames": excluded, "episodes": episodes, "episodes_sha256": ep_sha}
    tmp = meta_p.with_name(meta_p.name + ".tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, meta_p)
    print(f"done: {meta['rows']} rows, {meta['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
