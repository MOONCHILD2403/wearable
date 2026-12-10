"""Correct the recorded NormWear 2-D patch size without recomputing features."""
import json
from pathlib import Path
import numpy as np

RUN = Path(__file__).resolve().parent
root = RUN / "cache" / "normwear_features"
count = 0
for path in root.rglob("features.npz"):
    with np.load(path, allow_pickle=False) as f:
        arrays = {key: f[key].copy() for key in f.files if key != "metadata"}
        metadata = json.loads(f["metadata"].item())
    metadata["signature"]["patch_size"] = [9, 5]
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays, metadata=np.asarray(json.dumps(metadata)))
    tmp.replace(path)
    count += 1
print(f"updated metadata only for {count} existing NormWear feature shards; embeddings untouched")
