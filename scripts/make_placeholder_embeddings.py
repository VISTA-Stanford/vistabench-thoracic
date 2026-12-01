"""Write a placeholder embedding file (random vectors) for every CT in a task file.

Use it to check the evaluation runs end to end before real embeddings exist. Random
vectors should score an AUROC near 0.5; anything far from that means a leak or a bug.

    python scripts/make_placeholder_embeddings.py \
        --labels data/labels/inspect_mortality_12mo.parquet --out embeddings/placeholder_inspect.parquet
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--labels", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--dim", type=int, default=64)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
keys = pd.read_parquet(a.labels)[["person_id", "image_id"]].drop_duplicates().reset_index(drop=True)
vec = np.random.default_rng(a.seed).normal(size=(len(keys), a.dim)).astype("float32")
emb = pd.concat([keys, pd.DataFrame(vec, columns=[f"e{i}" for i in range(a.dim)])], axis=1)
emb.to_parquet(a.out, index=False)
print(f"Wrote {a.out}: {len(emb)} rows x {a.dim} dims (random placeholder)")
