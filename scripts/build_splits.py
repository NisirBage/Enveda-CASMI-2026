"""M3: build versioned validation splits and query sets from the M2 reference index.

Inputs (from scripts/build_reference_index.py):
  data/interim/molecules.parquet, data/interim/spectra_meta.parquet

Outputs in data/processed/splits_<version>/:
  molecule_folds.parquet   scoring_ik14 -> p1_fold (molecule-disjoint), murcko scaffold, p2_fold (scaffold-disjoint),
                           np_score, mass, flags
  query_molecules.parquet  query_set, scoring_ik14, answer_smiles, n_query_spectra, np_score, mass,
                           ref_has_same_molecule, ref_has_timstof_same_molecule
  queries.parquet          query_set, row_id, scoring_ik14   (query spectra; row_id indexes train.parquet)
  exclusions.parquet       query_set, kind ('row' | 'molecule'), key  -> removed from the reference for that set
  manifest.json            seeds, rules, counts, versions, output hashes

Query sets (each one is a different stand-in for the hidden novelty classes):
  np_class1   all enveda-np-examples molecules. Queries = their enveda-np-examples (timsTOF) spectra. Only those spectra
              are removed from the reference, so each molecule's spectra from other libraries remain (class 1 analogue).
  p1_random   500 random molecules from P1 fold 0. Queries = their timsTOF spectra. The molecule is removed from the reference.
  p1_nplike   500 molecules from P1 fold 0 with NP-likeness in the pool's top quartile. Same removal rule as p1_random.
  p2_nplike   500 NP-like molecules from P2 (scaffold) fold 0. Every molecule sharing a query scaffold is removed.

Eligibility for p*_ sets: at least 1 timsTOF spectrum with a test adduct, mass in [157, 1159] Da, and not an
enveda-np-examples molecule. Query spectra per molecule are capped at 16 (the test max), chosen deterministically.

  e180_class1 (v2+) 500 enveda-180 molecules that also have non-Enveda spectra. Queries = their enveda-180 spectra,
              which are the only rows removed (class 1 analogue, less popularity-biased than np_class1).

v2 = v1 + e180_class1. All v1 sets are unchanged (same seed and salts).
v5 = v4 + pc_gap (class-2 analogue outside COCONUT, NP-score distribution matched to np_class1; see the code comment).

Usage:  python scripts/build_splits.py [--version v1] [--workers 3]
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
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

SEED = 20261116
N_FOLDS = 5
N_QUERY_MOLECULES = 500
MAX_SPECTRA_PER_QUERY_MOLECULE = 16
MASS_RANGE = (157.0, 1159.0)
TEST_ADDUCTS = [
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
]
NP_LIB = "enveda-np-examples"

_np_model = None


def _scaffold_worker(smiles: str):
    global _np_model
    from rdkit import Chem, RDConfig, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    if _np_model is None:
        sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
        import npscorer  # noqa: E402

        _np_model = (npscorer, npscorer.readNPModel())
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, float("nan")
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        scaf = None
    try:
        gen = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol)))
    except Exception:
        gen = None
    try:
        nps = float(_np_model[0].scoreMol(mol, _np_model[1]))
    except Exception:
        nps = float("nan")
    return scaf, gen, nps


def stable_hash(key: str, salt: str) -> int:
    return int.from_bytes(hashlib.sha1(f"{SEED}:{salt}:{key}".encode()).digest()[:8], "big")


def fold_of(key: str, salt: str) -> int:
    return stable_hash(key, salt) % N_FOLDS


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    import rdkit
    from casmi.identity import EXPECTED_RDKIT_VERSION  # noqa: F401  (version guard)

    t0 = time.time()
    out = os.path.join("data", "processed", f"splits_{args.version}")
    os.makedirs(out, exist_ok=True)

    mol = pq.read_table("data/interim/molecules.parquet",
                        columns=["scoring_ik14", "rep_smiles", "rep_exact_mass", "libs", "n_timstof_spectra"])
    keys = mol["scoring_ik14"].to_pylist()
    smiles = mol["rep_smiles"].to_pylist()
    mass = mol["rep_exact_mass"].to_numpy()
    libs = mol["libs"].to_pylist()
    print(f"[{time.time()-t0:6.1f}s] {len(keys):,} molecules; computing scaffolds + NP scores ({args.workers} workers)", flush=True)

    with Pool(args.workers) as pool:
        res = pool.map(_scaffold_worker, smiles, chunksize=512)
    scaf, gen, nps = zip(*res)
    nps = np.array(nps, dtype=float)
    print(f"[{time.time()-t0:6.1f}s] scaffolds done", flush=True)

    # Acyclic molecules have an empty scaffold; grouping them all together would make one giant
    # group, so each acyclic molecule is its own group (keyed by its scoring IK14).
    p2_group = [s if s else f"acyclic:{k}" for s, k in zip(scaf, keys)]
    p1_fold = np.array([fold_of(k, "p1") for k in keys], dtype=np.int8)
    p2_fold = np.array([fold_of(g, "p2") for g in p2_group], dtype=np.int8)
    is_np = np.array([NP_LIB in l for l in libs])

    folds = pa.table({
        "scoring_ik14": keys, "p1_fold": p1_fold, "murcko": list(scaf), "generic_murcko": list(gen),
        "p2_group": p2_group, "p2_fold": p2_fold, "np_score": nps, "mass": mass,
        "is_np_examples": is_np, "n_timstof_spectra": mol["n_timstof_spectra"],
    })
    pq.write_table(folds, os.path.join(out, "molecule_folds.parquet"), compression="zstd")

    # ---- spectrum-level eligibility ----------------------------------------------------------
    sp = pq.read_table("data/interim/spectra_meta.parquet",
                       columns=["row_id", "ingest_lib", "adduct", "is_timstof", "scoring_ik14", "precursor_error_ppm"])
    test_adduct = pc.is_in(sp["adduct"], pa.array(TEST_ADDUCTS))
    tims_rows = sp.filter(pc.and_(sp["is_timstof"], test_adduct))
    tims_mols = set(pc.unique(tims_rows["scoring_ik14"]).to_pylist())

    key_idx = {k: i for i, k in enumerate(keys)}
    eligible = np.array([
        (k in tims_mols) and MASS_RANGE[0] <= m <= MASS_RANGE[1] and not npf
        for k, m, npf in zip(keys, mass, is_np)
    ])

    def sample(pool_mask: np.ndarray, salt: str, n: int) -> list[str]:
        cand = [keys[i] for i in np.flatnonzero(pool_mask)]
        cand.sort(key=lambda k: stable_hash(k, salt))
        return cand[:n]

    pool1 = eligible & (p1_fold == 0)
    pool2 = eligible & (p2_fold == 0)
    np_thr1 = float(np.nanpercentile(nps[pool1], 75))
    np_thr2 = float(np.nanpercentile(nps[pool2], 75))
    sets: dict[str, list[str]] = {
        "np_class1": sorted(k for k, f in zip(keys, is_np) if f),
        "p1_random": sample(pool1, "p1_random", N_QUERY_MOLECULES),
        "p1_nplike": sample(pool1 & (nps >= np_thr1), "p1_nplike", N_QUERY_MOLECULES),
        "p2_nplike": sample(pool2 & (nps >= np_thr2), "p2_nplike", N_QUERY_MOLECULES),
    }
    if args.version != "v1":
        # v2+: second class-1 analogue, less biased towards common compounds than np_class1.
        # enveda-180 molecules that also have spectra in a non-Enveda library; queries are their enveda-180
        # spectra, and only those are removed from the reference.
        non_enveda = np.array([any(l not in ("enveda-180", NP_LIB) for l in ls) for ls in libs])
        in_e180 = np.array(["enveda-180" in ls for ls in libs])
        sets["e180_class1"] = sample(eligible & in_e180 & non_enveda, "e180_class1", N_QUERY_MOLECULES)
    if args.version not in ("v1", "v2"):
        # v3+: in-domain class-2 analogue. Same 250 natural products and the same query spectra as np_class1, but
        # every spectrum of each answer is removed, so the answer is reachable only through a structure database.
        sets["np_class2"] = list(sets["np_class1"])
    rare_rows: dict[str, list[int]] = {}
    if args.version not in ("v1", "v2", "v3"):
        # v4+: rare natural-product class-2 analogue (less biased towards common compounds than np_class2).
        # Molecules with spectra in exactly one non-Enveda library, NP-likeness >= 1.0, test mass range, and whose
        # standard InChIKey14 is in COCONUT 2026-11. Queries are their own (non-timsTOF) test-adduct spectra with
        # |precursor_error_ppm| <= 20. The molecule is removed from the reference entirely.
        coco_fast = set(pq.read_table("data/interim/coconut_structures.parquet", columns=["fast_ik14"])["fast_ik14"].to_pylist())
        st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"])
        in_coco = {k for k, f in zip(st["scoring_ik14"].to_pylist(), st["inchikey14"].to_pylist()) if f in coco_fast}
        del st, coco_fast
        err = sp["precursor_error_ppm"].to_numpy(zero_copy_only=False)
        okq = (~sp["is_timstof"].to_numpy(zero_copy_only=False)) & test_adduct.to_numpy(zero_copy_only=False) \
            & (np.isnan(err) | (np.abs(err) <= 20))
        sk = sp["scoring_ik14"].to_pylist()
        for i in np.flatnonzero(okq):
            rare_rows.setdefault(sk[i], []).append(i)
        del sk, err, okq
        rare_pool = np.array([
            len(ls) == 1 and ls[0] not in ("enveda-180", NP_LIB) and (nps[i] >= 1.0)
            and MASS_RANGE[0] <= mass[i] <= MASS_RANGE[1] and keys[i] in in_coco and keys[i] in rare_rows
            for i, ls in enumerate(libs)
        ])
        sets["rare_np_class2"] = sample(rare_pool, "rare_np_class2", N_QUERY_MOLECULES)
    if args.version not in ("v1", "v2", "v3", "v4"):
        # v5+: pc_gap, a class-2 analogue for molecules COCONUT can't reach (exp10). Molecules with spectra in exactly one
        # non-Enveda library, test mass range, own non-timsTOF test-adduct queries (as rare_np_class2), and neither the
        # scoring key nor any standard InChIKey14 of the molecule in COCONUT 2026-11. PubChem membership is NOT used.
        # The 200 molecules sampled in exp06b (calibration evidence for exp08/exp09) are excluded. To avoid baking in an
        # NP-score threshold, molecules are sampled so their NP-score distribution matches np_class1 (the test's domain):
        # 10 bins at np_class1's NP-score deciles, N/10 per bin, deterministic hash order within a bin.
        import csv as _csv
        coco_any = in_coco  # scoring keys with any standard InChIKey14 in COCONUT (built for rare_np_class2 above)
        coco_fast = set(pq.read_table("data/interim/coconut_structures.parquet", columns=["fast_ik14"])["fast_ik14"].to_pylist())
        exp06b = {r["scoring_ik14"] for r in _csv.DictReader(open("experiments/exp06b/lookups.csv"))}
        gap_pool = np.array([
            len(ls) == 1 and ls[0] not in ("enveda-180", NP_LIB) and np.isfinite(nps[i])
            and MASS_RANGE[0] <= mass[i] <= MASS_RANGE[1] and keys[i] not in coco_any and keys[i] not in coco_fast
            and keys[i] in rare_rows and keys[i] not in exp06b
            for i, ls in enumerate(libs)
        ])
        del coco_fast
        ref_np = np.array([nps[key_idx[k]] for k in sets["np_class1"]], dtype=float)
        edges = np.nanpercentile(ref_np, np.arange(10, 100, 10))
        bin_of = np.searchsorted(edges, nps, side="right")
        per_bin = N_QUERY_MOLECULES // 10
        pc_gap, bin_counts = [], {}
        for bi in range(10):
            got = sample(gap_pool & (bin_of == bi), "pc_gap", per_bin)
            bin_counts[str(bi)] = {"pool": int((gap_pool & (bin_of == bi)).sum()), "taken": len(got)}
            pc_gap += got
        sets["pc_gap"] = sorted(pc_gap)
        pc_gap_info = {"np_bin_edges_from_np_class1": [round(float(e), 4) for e in edges], "bins": bin_counts,
                       "pool": int(gap_pool.sum()), "excluded_exp06b": len(exp06b)}
    ROW_EXCLUSION_LIB = {"np_class1": NP_LIB, "e180_class1": "enveda-180", "np_class2": NP_LIB}
    QUERY_SALT = {"np_class2": "np_class1"}  # identical query spectra to np_class1

    # ---- query spectra ------------------------------------------------------------------------
    row_ids = sp["row_id"].to_numpy()
    sp_keys = sp["scoring_ik14"].to_pylist()
    sp_lib = sp["ingest_lib"].to_pylist()
    sp_tims = sp["is_timstof"].to_numpy(zero_copy_only=False)
    sp_testadd = test_adduct.to_numpy(zero_copy_only=False)

    rows_by_mol: dict[str, list[int]] = {}
    for i in np.flatnonzero(sp_tims & sp_testadd):
        rows_by_mol.setdefault(sp_keys[i], []).append(i)

    q_rows, q_mols, excl = [], [], []
    for name, mols in sets.items():
        mol_set = set(mols)
        for k in mols:
            idxs = rare_rows.get(k, []) if name in ("rare_np_class2", "pc_gap") else rows_by_mol.get(k, [])
            if name in ROW_EXCLUSION_LIB:
                idxs = [i for i in idxs if sp_lib[i] == ROW_EXCLUSION_LIB[name]]
            salt = QUERY_SALT.get(name, name)
            idxs = sorted(idxs, key=lambda i: stable_hash(str(row_ids[i]), salt))[:MAX_SPECTRA_PER_QUERY_MOLECULE]
            for i in sorted(idxs):
                q_rows.append((name, int(row_ids[i]), k))
        if name == "np_class1":
            # remove every enveda-np-examples spectrum (all are query candidates); keep other libraries
            for i in np.flatnonzero(np.array([l == NP_LIB for l in sp_lib])):
                excl.append((name, "row", str(int(row_ids[i]))))
        elif name == "e180_class1":
            # remove only these molecules' enveda-180 spectra; their other-library spectra stay searchable
            for i in np.flatnonzero(np.array([l == "enveda-180" for l in sp_lib])):
                if sp_keys[i] in mol_set:
                    excl.append((name, "row", str(int(row_ids[i]))))
        elif name.startswith("p1") or name in ("np_class2", "rare_np_class2", "pc_gap"):
            excl += [(name, "molecule", k) for k in mols]
        else:  # p2: remove every molecule in the same scaffold group as any query molecule
            groups = {p2_group[key_idx[k]] for k in mols}
            excl += [(name, "molecule", k) for k, g in zip(keys, p2_group) if g in groups]

    queries = pa.table({"query_set": [r[0] for r in q_rows], "row_id": pa.array([r[1] for r in q_rows], pa.int64()),
                        "scoring_ik14": [r[2] for r in q_rows]})
    exclusions = pa.table({"query_set": [e[0] for e in excl], "kind": [e[1] for e in excl], "key": [e[2] for e in excl]})

    # ---- per-query-molecule info: does the reference still contain the same molecule? ----------
    n_q = {}
    for name, _, k in q_rows:
        n_q[(name, k)] = n_q.get((name, k), 0) + 1
    for name, mols in sets.items():
        ex_rows = {int(e[2]) for e in excl if e[0] == name and e[1] == "row"}
        ex_mols = {e[2] for e in excl if e[0] == name and e[1] == "molecule"}
        mol_set = set(mols)
        ref_any, ref_tims = set(), set()
        if name in ROW_EXCLUSION_LIB:
            for i in range(len(sp_keys)):
                k = sp_keys[i]
                if k in mol_set and int(row_ids[i]) not in ex_rows:
                    ref_any.add(k)
                    if sp_tims[i]:
                        ref_tims.add(k)
        for k in mols:
            i = key_idx[k]
            q_mols.append({
                "query_set": name, "scoring_ik14": k, "answer_smiles": smiles[i],
                "n_query_spectra": n_q.get((name, k), 0), "np_score": float(nps[i]), "mass": float(mass[i]),
                "ref_has_same_molecule": k in ref_any and k not in ex_mols,
                "ref_has_timstof_same_molecule": k in ref_tims and k not in ex_mols,
            })
    qm = pa.Table.from_pylist(q_mols)

    pq.write_table(queries, os.path.join(out, "queries.parquet"), compression="zstd")
    pq.write_table(qm, os.path.join(out, "query_molecules.parquet"), compression="zstd")
    pq.write_table(exclusions, os.path.join(out, "exclusions.parquet"), compression="zstd")

    # ---- manifest -------------------------------------------------------------------------
    summary = {}
    for name in sets:
        sub = qm.filter(pc.equal(qm["query_set"], name))
        nq = sub["n_query_spectra"].to_numpy()
        summary[name] = {
            "n_molecules": sub.num_rows,
            "n_molecules_with_query_spectra": int((nq > 0).sum()),
            "n_query_spectra": int(nq.sum()),
            "query_spectra_per_molecule_median": float(np.median(nq)),
            "n_excluded_molecules": sum(1 for e in excl if e[0] == name and e[1] == "molecule"),
            "n_excluded_rows": sum(1 for e in excl if e[0] == name and e[1] == "row"),
            "n_ref_has_same_molecule": int(np.sum(sub["ref_has_same_molecule"].to_numpy(zero_copy_only=False))),
            "n_ref_has_timstof_same_molecule": int(np.sum(sub["ref_has_timstof_same_molecule"].to_numpy(zero_copy_only=False))),
            "np_score_median": float(np.nanmedian(sub["np_score"].to_numpy())),
            "mass_median": float(np.median(sub["mass"].to_numpy())),
        }
    adducts = sp.select(["row_id", "adduct"])
    ad_idx = pc.index_in(queries["row_id"], value_set=adducts["row_id"])
    q_ad = pc.take(adducts["adduct"], ad_idx).to_pylist()
    for name in sets:
        cnt: dict[str, int] = {}
        for qs, a in zip(queries["query_set"].to_pylist(), q_ad):
            if qs == name:
                cnt[a] = cnt.get(a, 0) + 1
        summary[name]["query_adducts"] = dict(sorted(cnt.items(), key=lambda x: -x[1]))

    manifest = {
        "script": "scripts/build_splits.py",
        "version": args.version,
        "seed": SEED,
        "n_folds": N_FOLDS,
        "rules": {
            "identity": "scoring_ik14 (official metric canonicalization, RDKit 2026.03.3)",
            "p1": "fold = sha1(seed:p1:scoring_ik14) mod 5",
            "p2": "fold = sha1(seed:p2:murcko_scaffold) mod 5; acyclic molecules grouped by own scoring_ik14",
            "eligibility": f"timsTOF spectrum with test adduct; mass in {MASS_RANGE}; not {NP_LIB}",
            "np_like_threshold_p1": np_thr1, "np_like_threshold_p2": np_thr2,
            "max_query_spectra_per_molecule": MAX_SPECTRA_PER_QUERY_MOLECULE,
        },
        "inputs": {p: file_sha256(p) for p in ["data/interim/molecules.parquet", "data/interim/spectra_meta.parquet"]},
        "outputs": {f: file_sha256(os.path.join(out, f)) for f in
                    ["molecule_folds.parquet", "queries.parquet", "query_molecules.parquet", "exclusions.parquet"]},
        "versions": {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__},
        "pool_sizes": {"eligible": int(eligible.sum()), "p1_fold0": int(pool1.sum()), "p2_fold0": int(pool2.sum()),
                       "n_p2_groups": len(set(p2_group)), "n_acyclic": sum(1 for s in scaf if not s)},
        "runtime_seconds": round(time.time() - t0, 1),
        "summary": summary,
    }
    if "pc_gap" in sets:
        manifest["pc_gap_sampling"] = pc_gap_info
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
