"""Turn a folder of per-scan .npy embeddings (<image_id>.npy) into an embedding store parquet.

    python scripts/embeddings_from_npy.py --npy-dir path/to/embeddings \
        --labels data/labels/inspect_mortality_12mo.parquet --out embeddings/merlin_inspect.parquet

Only scans that appear in the task file are kept.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--npy-dir", required=True)
ap.add_argument("--labels", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
keys = pd.read_parquet(a.labels)[["person_id", "image_id"]].drop_duplicates()
d = Path(a.npy_dir)
keys = keys[[(d / f"{i}.npy").exists() for i in keys.image_id]].reset_index(drop=True)
vec = np.stack([np.load(d / f"{i}.npy").ravel() for i in keys.image_id]).astype("float32")
emb = pd.concat([keys, pd.DataFrame(vec, columns=[f"e{i}" for i in range(vec.shape[1])])], axis=1)
emb.to_parquet(a.out, index=False)
print(f"Wrote {a.out}: {len(emb)} scans x {vec.shape[1]} dims")
