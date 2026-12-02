"""Compute Merlin CT embeddings for INSPECT scans, using the public Merlin weights.

Merlin (Blankemeier et al., 2024) is a 3D CT foundation model. Its weights are public on
Hugging Face (stanfordmimi/Merlin, MIT license) and are downloaded automatically the first
time this runs. Install the extra dependencies first:  uv sync --extra dev --extra merlin --extra text

    python scripts/embed_ct_merlin.py \
        --ct-dir data/inspect/ctpa \
        --labels data/labels/lung_cohort.parquet \
        --out embeddings/merlin_inspect.parquet

Writes one 2,048-dimension embedding per CT, in the embedding store format
(see embeddings/README.md). A GPU is strongly recommended: about an hour for ~1,600 CTs on one GPU,
versus 1-2 minutes per CT on CPU. Use --max-cts 5 for a quick CPU check that everything runs.
"""
from __future__ import annotations

import argparse
import time
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ct-dir", required=True, help="folder containing <image_id>.nii.gz CT volumes (searched recursively)")
    ap.add_argument("--labels", required=True, help="task file; only its CTs are embedded")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache-dir", default="data/merlin_cache", help="preprocessed-volume cache")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-cts", type=int, default=None,
                    help="embed only the first N CTs (a quick CPU check; evaluation needs the full set)")
    a = ap.parse_args()
    t0 = time.time()

    import torch
    from merlin import Merlin
    from merlin.data import DataLoader

    keys = pd.read_parquet(a.labels)[["person_id", "image_id"]].drop_duplicates()
    # find <image_id>.nii.gz anywhere under --ct-dir (the download may nest CTs in a subfolder)
    paths = {p.name[: -len(".nii.gz")]: p for p in Path(a.ct_dir).rglob("*.nii.gz")}
    keys = keys[keys.image_id.isin(paths)].reset_index(drop=True)
    ct = Path(a.ct_dir)
    if a.max_cts:
        keys = keys.head(a.max_cts)
    if keys.empty:
        raise SystemExit(f"No CTs from {a.labels} found in {ct}")
    print(f"Embedding {len(keys)} CTs")

    Path(a.cache_dir).mkdir(parents=True, exist_ok=True)
    # Merlin's cache writes temp files then moves them; keep both on the same filesystem.
    os.environ["TMPDIR"] = tempfile.mkdtemp(dir=a.cache_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Merlin(ImageEmbedding=True).eval().to(device)
    loader = DataLoader(datalist=[{"image": str(paths[i])} for i in keys.image_id],
                        cache_dir=a.cache_dir, batchsize=a.batch_size, shuffle=False, num_workers=a.num_workers)
    out = []
    with torch.no_grad():
        for batch in loader:
            e = model(batch["image"].to(device)).cpu().numpy()
            out.append(e.reshape(-1, e.shape[-1]))
    vec = np.concatenate(out).astype("float32")
    if len(vec) != len(keys):
        raise SystemExit(f"Got {len(vec)} embeddings for {len(keys)} CTs; check the CT files")
    emb = pd.concat([keys, pd.DataFrame(vec, columns=[f"e{i}" for i in range(vec.shape[1])])], axis=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    emb.to_parquet(a.out, index=False)
    from vistabench_thoracic.runinfo import write_meta
    write_meta(a.out, model="stanfordmimi/Merlin (CT encoder)", rows=len(emb), seconds=round(time.time() - t0, 1))
    print(f"Wrote {a.out}: {len(emb)} CTs x {vec.shape[1]} dims")


if __name__ == "__main__":
    main()
