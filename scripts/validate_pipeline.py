"""Check that casmi.pipeline.predict reproduces the validated exp02 system on held-out query sets.

The query spectra are reformatted exactly like test.parquet (molecule_id, peaks, adduct, mode, precursor_mz),
the set's reference rule hides the held-out spectra, and the output is scored with the ported official metric.
Expected: MRR@25 close to exp02 ent_meanmax (np_class1 0.914, e180_class1 0.899). Padding can only add.

Usage:  python scripts/validate_pipeline.py [--sets np_class1 e180_class1] [--structure-map PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from casmi.evaluation import official_mrr, peak_memory_mb  # noqa: E402
from casmi.pipeline import PipelineConfig, predict  # noqa: E402
from casmi.splits import load_query_set  # noqa: E402

TRAIN = "data/raw/train.parquet"


def query_table(row_ids: np.ndarray, mol_of: dict[int, str]) -> pa.Table:
    """Read the held-out query rows from train.parquet in test.parquet's layout."""
    pf = pq.ParquetFile(TRAIN, memory_map=True, pre_buffer=False, buffer_size=8 << 20)
    cols = ["ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode", "precursor_mz"]
    parts, start = [], 0
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        lo, hi = np.searchsorted(row_ids, [start, start + n])
        if hi > lo:
            t = pf.read_row_group(rg, columns=cols).take(pa.array(row_ids[lo:hi] - start))
            t = t.append_column("row_id", pa.array(row_ids[lo:hi]))
            parts.append(t)
        start += n
    t = pa.concat_tables(parts)
    return t.append_column("molecule_id", pa.array([mol_of[r] for r in t["row_id"].to_pylist()]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["np_class1", "e180_class1"])
    ap.add_argument("--structure-map", default="data/processed/submission_bundle/structure_map.parquet")
    args = ap.parse_args()
    out = {}
    for name in args.sets:
        t0 = time.time()
        qs = load_query_set(name, "v2")
        rid = np.array(sorted(qs.queries["row_id"].to_pylist()), dtype=np.int64)
        mol_of = dict(zip(qs.queries["row_id"].to_pylist(), qs.queries["scoring_ik14"].to_pylist()))
        test = query_table(rid, mol_of)
        pred = predict(test, TRAIN, args.structure_map, PipelineConfig(), reference_row_mask=qs.reference_mask)
        mrr, ranks = official_mrr(pred, qs.answers)
        out[name] = {"official_mrr@25": mrr, "recall@1": sum(1 for r in ranks.values() if r == 1) / len(ranks),
                     "n": len(ranks), "seconds": round(time.time() - t0, 1)}
        print(name, out[name], f"peak {peak_memory_mb():.0f} MB", flush=True)
    os.makedirs("reports", exist_ok=True)
    with open("data/processed/submission_bundle/pipeline_validation.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
