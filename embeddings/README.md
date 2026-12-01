# Embedding stores

VISTA-Bench evaluates frozen embeddings from foundation models, one store per model and
input (CT, pathology slide, report text, structured EHR). The VISTA-Bench Thoracic
embedding stores will be released with the benchmark (coming soon).

## Format

One parquet file per model, one row per CT (or per decision point):

| column | type | meaning |
| --- | --- | --- |
| `person_id` | int | patient |
| `image_id` | str | the CT the embedding was computed from |
| `e0` … `eN` | float | embedding dimensions |

Until the stores are released:

- `scripts/embed_ct_merlin.py` computes Merlin CT embeddings from the public weights.
- `scripts/embeddings_from_npy.py` converts a folder of your own per-scan `.npy` embeddings.
- `scripts/make_placeholder_embeddings.py` writes random vectors, to check the pipeline runs
  (expect an AUROC near 0.5).
