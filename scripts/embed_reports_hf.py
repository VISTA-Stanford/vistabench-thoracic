"""Embed each CT's radiology impression with a Hugging Face text encoder (default: GatorTron-base).

GatorTron (Yang et al., 2022) is a clinical language model; GatorTron-base is public on Hugging
Face (UFNLP/gatortron-base, Apache-2.0). As in VISTA-Bench, each report is embedded by mean
pooling the last hidden layer over its tokens, with up to 512 tokens per report (longer text is
truncated; INSPECT impressions are short). Runs on CPU (slow for GatorTron-base:
roughly 40-60 minutes for ~1,800 reports; minutes on a GPU).

    uv sync --extra dev --extra merlin --extra text
    python scripts/embed_reports_hf.py \
        --labels data/labels/lung_cohort.parquet --out embeddings/gatortron_report_cohort.parquet

Reads data/inspect/impressions_20250611.tsv (from scripts/download_inspect.py --tables).
Writes one embedding per CT study (1,024 dimensions for GatorTron-base), in the embedding store format.
"""
from __future__ import annotations

import argparse
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="UFNLP/gatortron-base")
    ap.add_argument("--impressions", default="data/inspect/impressions_20250611.tsv")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()

    import torch
    from transformers import AutoModel, AutoTokenizer

    lab = pd.read_parquet(a.labels)[["person_id", "image_id", "impression_id"]].drop_duplicates()
    imp = pd.read_csv(a.impressions, sep="\t", dtype={"impressions": str})
    df = lab.merge(imp, on="impression_id")
    df = df[df.impressions.fillna("").str.strip() != ""].reset_index(drop=True)
    print(f"Embedding {len(df)} impressions with {a.model} ({len(lab) - len(df)} studies without one)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(os.cpu_count() or 1)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model).eval().to(device)
    texts = df.impressions.tolist()
    # batch reports of similar length together (less padding), then restore the original order
    order = np.argsort([len(t) for t in texts])
    vec = np.zeros((len(texts), model.config.hidden_size), dtype="float32")
    n_batches = (len(texts) + a.batch_size - 1) // a.batch_size
    with torch.inference_mode():
        for k, i in enumerate(range(0, len(texts), a.batch_size), 1):
            idx = order[i:i + a.batch_size]
            batch = tok([texts[j] for j in idx], padding=True, truncation=True,
                        max_length=a.max_tokens, return_tensors="pt").to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vec[idx] = ((hidden * mask).sum(1) / mask.sum(1)).float().cpu().numpy()  # mean over real tokens
            if k % 10 == 0 or k == n_batches:
                print(f"  {k}/{n_batches} batches", flush=True)
    emb = pd.concat([df[["person_id", "image_id"]], pd.DataFrame(vec, columns=[f"e{i}" for i in range(vec.shape[1])])], axis=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    emb.to_parquet(a.out, index=False)
    from vistabench_thoracic.runinfo import write_meta
    write_meta(a.out, model=a.model, rows=len(emb), seconds=round(time.time() - t0, 1))
    print(f"Wrote {a.out}: {len(emb)} studies x {vec.shape[1]} dims")


if __name__ == "__main__":
    main()
