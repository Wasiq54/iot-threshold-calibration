"""Step 2: build the float32 cache (row order kept) and record the environment.

Outputs in data/processed/:
- dev{d}_benign.npy (n x 115, float32, file row order)
- dev{d}_attack.npy (all attack rows of the device, files in sorted order, row order kept)
- dev{d}_attack_meta.json (per-file segments: family, attack type, start, stop)
- manifest.json (feature names, counts, sha256 per array, source archive hash)
Also writes runs/environment.txt.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step2_cache.py
"""
import json
import platform
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import CACHE, DEVICES, RAW, ROOT, RUNS, sha256, write_json  # noqa: E402


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    feats = None
    manifest = {"source_zip_sha256": sha256(ROOT / "02_datasets/downloads/nbaiot/N-BaIoT.zip"),
                "devices": {}}
    for d in DEVICES:
        b = pd.read_csv(RAW / f"{d}.benign.csv")
        feats = feats or list(b.columns)
        assert list(b.columns) == feats
        Xb = b.to_numpy(np.float32)
        np.save(CACHE / f"dev{d}_benign.npy", Xb)

        segs, parts, start = [], [], 0
        for f in sorted(RAW.glob(f"{d}.*.csv")):
            fam = f.name.split(".")[1]
            if fam == "benign":
                continue
            a = pd.read_csv(f)
            assert list(a.columns) == feats
            parts.append(a.to_numpy(np.float32))
            segs.append({"file": f.name, "family": fam, "attack": f.name.split(".")[2],
                         "start": start, "stop": start + len(a)})
            start += len(a)
        Xa = np.concatenate(parts)
        np.save(CACHE / f"dev{d}_attack.npy", Xa)
        write_json(CACHE / f"dev{d}_attack_meta.json", segs)
        manifest["devices"][d] = {
            "benign_rows": len(Xb), "attack_rows": len(Xa),
            "benign_sha256": sha256(CACHE / f"dev{d}_benign.npy"),
            "attack_sha256": sha256(CACHE / f"dev{d}_attack.npy")}
        print(d, len(Xb), len(Xa), flush=True)
    manifest["features"] = feats
    write_json(CACHE / "manifest.json", manifest)

    RUNS.mkdir(parents=True, exist_ok=True)
    env = [f"python {sys.version}", f"platform {platform.platform()}"]
    try:
        import torch
        env += [f"torch {torch.__version__}", f"cuda_available {torch.cuda.is_available()}",
                f"cuda {torch.version.cuda}",
                f"gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}"]
    except Exception as e:  # recorded, not fatal here; step 3 needs the GPU
        env.append(f"torch import failed: {e}")
    env.append("---- pip freeze ----")
    env.append(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)
    env.append("---- nvidia-smi ----")
    env.append(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    (RUNS / "environment.txt").write_text("\n".join(env))


if __name__ == "__main__":
    main()
