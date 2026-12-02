"""Embed each CT's radiology impression with the public Merlin text encoder.

Merlin was trained to align CT scans with their reports; its text encoder (Clinical-Longformer
plus Merlin's trained projection) is in the same public checkpoint as the CT encoder
(Hugging Face stanfordmimi/Merlin, MIT license). Runs fine on CPU.

    uv sync --extra dev --extra merlin --extra text
    python scripts/embed_reports_merlin.py \
        --labels data/labels/lung_cohort.parquet --out embeddings/merlin_report_cohort.parquet

Reads data/inspect/impressions_20250611.tsv (from scripts/download_inspect.py --tables).
Writes one 512-dimension embedding per CT study, in the embedding store format.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--impressions", default="data/inspect/impressions_20250611.tsv")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()

    import torch
    from merlin import Merlin

    lab = pd.read_parquet(a.labels)[["person_id", "image_id", "impression_id"]].drop_duplicates()
    imp = pd.read_csv(a.impressions, sep="\t", dtype={"impressions": str})
    df = lab.merge(imp, on="impression_id")
    df = df[df.impressions.fillna("").str.strip() != ""].reset_index(drop=True)
    print(f"Embedding {len(df)} impressions ({len(lab) - len(df)} studies without one)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Merlin().eval().to(device)
    encode = model.model.encode_text
    out = []
    with torch.no_grad():
        for i in range(0, len(df), a.batch_size):
            out.append(encode(df.impressions.iloc[i:i + a.batch_size].tolist()).float().cpu().numpy())
    vec = np.concatenate(out).astype("float32")
    emb = pd.concat([df[["person_id", "image_id"]], pd.DataFrame(vec, columns=[f"e{i}" for i in range(vec.shape[1])])], axis=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    emb.to_parquet(a.out, index=False)
    from vistabench_thoracic.runinfo import write_meta
    write_meta(a.out, model="stanfordmimi/Merlin (text encoder)", rows=len(emb), seconds=round(time.time() - t0, 1))
    print(f"Wrote {a.out}: {len(emb)} studies x {vec.shape[1]} dims")


if __name__ == "__main__":
    main()
