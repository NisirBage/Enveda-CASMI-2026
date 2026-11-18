"""PubChem stage 3 (RDKit 2026.03.3), checkpointed per part.

For each stage-2 part (data/external/pubchem/stage2/part-NNNN.parquet):
  1. Formula prefilter (exp08 rules, experiments/exp08/prefilter_rules.json; no RDKit). Failing rows are counted, not written.
  2. For each remaining structure: MolFromSmiles -> NP-likeness score (Ertl, RDKit Contrib) -> exact mass, and the standard InChIKey
     first block (fast key) ONLY if NP score >= NP_KEY_THRESHOLD (-0.5). That's the "two-pass" saving, done conditionally
     in a single call. The fast key is null below the threshold or on failure.
  3. Write data/external/pubchem/stage3/part-NNNN.parquet atomically (.tmp, then rename) with a per-part stats JSON.
Parts already completed (parquet and stats present, with matching rules) are skipped, so the run resumes after an interruption.
Output order equals input order (imap preserves it), so results are deterministic.

Usage:  python scripts/pubchem_stage3.py [--workers 4] [--max-parts N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from casmi.pubchem_filter import formula_features, passes_prefilter  # noqa: E402

D = "data/external/pubchem"
IN, OUT = os.path.join(D, "stage2"), os.path.join(D, "stage3")
RULES_PATH = "experiments/exp08/prefilter_rules.json"
NP_KEY_THRESHOLD = -0.5
_np = None


def _work(smi: str):
    global _np
    from rdkit import Chem, RDConfig, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt

    if _np is None:
        RDLogger.DisableLog("rdApp.*")
        sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
        import npscorer

        _np = (npscorer, npscorer.readNPModel())
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return float("nan"), float("nan"), None
        nps = float(_np[0].scoreMol(m, _np[1]))
        key = Chem.MolToInchiKey(m)[:14] or None if nps >= NP_KEY_THRESHOLD else None
        return nps, ExactMolWt(m), key
    except Exception:
        return float("nan"), float("nan"), None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-parts", type=int, default=None, help="process at most N not-yet-done parts (smoke test)")
    args = ap.parse_args()
    import rdkit
    from casmi.evaluation import peak_memory_mb

    rules = json.load(open(RULES_PATH))
    bounds = rules["bounds"]
    sig = hashlib.sha1(json.dumps({"bounds": bounds, "np_key_threshold": NP_KEY_THRESHOLD, "rdkit": rdkit.__version__},
                                  sort_keys=True).encode()).hexdigest()[:12]
    os.makedirs(OUT, exist_ok=True)
    parts = sorted(p for p in os.listdir(IN) if p.endswith(".parquet"))
    todo = []
    for p in parts:
        st = os.path.join(OUT, p.replace(".parquet", ".json"))
        if os.path.exists(os.path.join(OUT, p)) and os.path.exists(st) and json.load(open(st)).get("signature") == sig:
            continue
        todo.append(p)
    if args.max_parts:
        todo = todo[: args.max_parts]
    t0 = time.time()
    print(f"{len(parts)} parts, {len(parts) - len([p for p in parts if p in todo]) if not args.max_parts else 'n/a'} already done, "
          f"{len(todo)} to process; signature {sig}", flush=True)
    done_rows = 0
    with Pool(args.workers) as pool:
        for n, p in enumerate(todo, 1):
            tp = time.time()
            t = pq.read_table(os.path.join(IN, p))
            cache = {}
            keep = []
            for f in t["formula"].to_pylist():
                r = cache.get(f)
                if r is None:
                    r = cache[f] = passes_prefilter(formula_features(f), bounds)
                keep.append(r)
            kt = t.filter(pa.array(keep))
            res = pool.map(_work, kt["smiles"].to_pylist(), chunksize=256)
            nps = np.array([r[0] for r in res], dtype=np.float32)
            out = kt.append_column("np_score", pa.array(nps)) \
                    .append_column("rdkit_mass", pa.array([r[1] for r in res], pa.float64())) \
                    .append_column("fast_ik14", pa.array([r[2] for r in res], pa.string()))
            tmp = os.path.join(OUT, p + ".tmp")
            pq.write_table(out, tmp, compression="zstd")
            os.replace(tmp, os.path.join(OUT, p))
            stats = {"part": p, "signature": sig, "rows_in": t.num_rows, "prefilter_kept": kt.num_rows,
                     "rdkit_failures": int(np.isnan(nps).sum()), "np_ge_key_threshold": int(np.sum(nps >= NP_KEY_THRESHOLD)),
                     "keys": int(sum(r[2] is not None for r in res)), "seconds": round(time.time() - tp, 1)}
            json.dump(stats, open(os.path.join(OUT, p.replace(".parquet", ".json")), "w"))
            done_rows += kt.num_rows
            el = time.time() - t0
            rate = el / done_rows * 1000 if done_rows else float("nan")
            remaining_rows = sum(pq.ParquetFile(os.path.join(IN, q)).metadata.num_rows for q in todo[n:]) * 0.882
            print(f"[{el/3600:5.2f} h] {n}/{len(todo)} {p}: {kt.num_rows:,} scored in {stats['seconds']} s "
                  f"({rate:.3f} ms/structure); ETA {remaining_rows * rate / 1000 / 3600:.1f} h; peak {peak_memory_mb():.0f} MB",
                  flush=True)

    # aggregate manifest over all parts present
    agg = {"rows_in": 0, "prefilter_kept": 0, "rdkit_failures": 0, "np_ge_key_threshold": 0, "keys": 0, "seconds": 0.0}
    n_done = 0
    for p in parts:
        st = os.path.join(OUT, p.replace(".parquet", ".json"))
        if os.path.exists(st):
            s = json.load(open(st))
            if s.get("signature") == sig:
                n_done += 1
                for k in agg:
                    agg[k] += s[k]
    json.dump({"script": "scripts/pubchem_stage3.py", "signature": sig, "rules": RULES_PATH, "np_key_threshold": NP_KEY_THRESHOLD,
               "parts_total": len(parts), "parts_done": n_done, "totals": agg, "workers": args.workers,
               "versions": {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__},
               "peak_memory_mb": round(peak_memory_mb(), 1)},
              open(os.path.join(D, "stage3_manifest.json"), "w"), indent=2)
    print(f"done: {n_done}/{len(parts)} parts complete; totals {agg}", flush=True)


if __name__ == "__main__":
    main()
