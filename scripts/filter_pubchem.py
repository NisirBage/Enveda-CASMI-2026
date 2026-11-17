"""Stream-filter full PubChem down to plausible candidates (stages 1-2, no RDKit). Rules: casmi.pubchem_filter.

Inputs (PubChem FTP Compound/Extras; MD5 checked against the official .md5 files next to them):
  <dir>/CID-Mass.gz     CID \\t formula \\t monoisotopic mass \\t exact mass   (strictly ascending CID)
  <dir>/CID-SMILES.gz   CID \\t isomeric SMILES                            (strictly ascending CID)
Outputs:
  <dir>/stage1/part-NNNN.parquet   cid, formula, mass                  + <dir>/stage1_manifest.json
  <dir>/stage2/part-NNNN.parquet   cid, smiles, formula, mass          + <dir>/stage2_manifest.json
Each stage writes to a .tmp folder that's renamed only on success, so an interrupted run leaves no partial output.
A finished stage 1 is reused when its manifest records the same input MD5, rules and limit (pass --force to redo it).
Malformed records are counted, with up to 5 examples per reason. Nothing is dropped silently.

Usage:  python scripts/filter_pubchem.py [--dir data/external/pubchem] [--chunk 500000] [--limit-lines N] [--force]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import os
import platform
import shutil
import sys
import time
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from casmi.pubchem_filter import (ALLOWED, MASS_HI, MASS_LO, merge_join, parse_mass_line,  # noqa: E402
                                  parse_smiles_line, stage1_reason, stage2_reason)

RULES = {"mass_range": [MASS_LO, MASS_HI], "allowed_elements": sorted(ALLOWED), "requires_carbon": True,
         "uncharged_formula": True, "stage2": "no '.', no isotope labels, no whitespace"}


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def peak_mb() -> float:
    try:
        from casmi.evaluation import peak_memory_mb
        return round(peak_memory_mb(), 1)
    except Exception:
        return float("nan")


def dir_bytes(d: str) -> int:
    return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) if os.path.isdir(d) else 0


class PartWriter:
    def __init__(self, folder: str, schema: pa.Schema, chunk: int):
        self.folder, self.schema, self.chunk = folder, schema, chunk
        self.buf = {n: [] for n in schema.names}
        self.n = self.part = 0

    def add(self, *vals):
        for n, v in zip(self.schema.names, vals):
            self.buf[n].append(v)
        self.n += 1
        if len(self.buf[self.schema.names[0]]) >= self.chunk:
            self.flush()

    def flush(self):
        if self.buf[self.schema.names[0]]:
            t = pa.table({n: pa.array(self.buf[n], self.schema.field(n).type) for n in self.schema.names})
            pq.write_table(t, os.path.join(self.folder, f"part-{self.part:04d}.parquet"), compression="zstd")
            self.part += 1
            self.buf = {n: [] for n in self.schema.names}


def lines(path: str, limit: int | None):
    fh = gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return fh, (itertools.islice(fh, limit) if limit else fh)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/external/pubchem")
    ap.add_argument("--chunk", type=int, default=500_000)
    ap.add_argument("--limit-lines", type=int, default=None, help="sample run: only the first N lines of each file")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    D = args.dir
    t0 = time.time()
    say = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}", flush=True)

    sums = {}
    for f in ("CID-Mass.gz", "CID-SMILES.gz"):
        expected = open(os.path.join(D, f + ".md5")).read().split()[0]
        got = md5(os.path.join(D, f))
        if got != expected:
            raise SystemExit(f"STOP: {f} MD5 {got} != official {expected}")
        sums[f] = got
    say("MD5 verified against the official .md5 files")
    suffix = f".limit{args.limit_lines}" if args.limit_lines else ""

    # ---- stage 1 ----------------------------------------------------------------------------
    s1_dir, s1_man = os.path.join(D, "stage1" + suffix), os.path.join(D, f"stage1_manifest{suffix}.json")
    reuse = (not args.force and os.path.isdir(s1_dir) and os.path.exists(s1_man)
             and (lambda m: m["md5"] == sums["CID-Mass.gz"] and m["rules"] == json.loads(json.dumps(RULES))
                  and m["limit_lines"] == args.limit_lines)(json.load(open(s1_man))))
    if reuse:
        m1 = json.load(open(s1_man))
        say(f"stage 1 reused ({m1['kept']:,} kept)")
    else:
        tmp = s1_dir + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        w = PartWriter(tmp, pa.schema([("cid", pa.int64()), ("formula", pa.string()), ("mass", pa.float64())]), args.chunk)
        rows, malformed, ex, rejected, last = 0, Counter(), defaultdict(list), Counter(), 0
        fh, it = lines(os.path.join(D, "CID-Mass.gz"), args.limit_lines)
        for line in it:
            rows += 1
            rec, why = parse_mass_line(line)
            if rec is None:
                malformed[why] += 1
                if len(ex[why]) < 5:
                    ex[why].append(line[:120])
                continue
            cid, formula, mass = rec
            if cid <= last:
                raise SystemExit(f"STOP: CID-Mass not strictly ascending at CID {cid} (previous {last})")
            last = cid
            r = stage1_reason(formula, mass)
            if r:
                rejected[r] += 1
                continue
            w.add(cid, formula, mass)
            if rows % 20_000_000 == 0:
                say(f"stage 1: {rows:,} rows, {w.n:,} kept")
        fh.close()
        w.flush()
        shutil.rmtree(s1_dir, ignore_errors=True)
        os.replace(tmp, s1_dir)
        m1 = {"md5": sums["CID-Mass.gz"], "rules": RULES, "limit_lines": args.limit_lines, "rows": rows, "kept": w.n,
              "rejected": dict(rejected), "malformed": dict(malformed), "malformed_examples": dict(ex),
              "parts": w.part, "bytes": dir_bytes(s1_dir), "seconds": round(time.time() - t0, 1)}
        json.dump(m1, open(s1_man, "w"), indent=2)
        say(f"stage 1 done: {rows:,} rows, kept {w.n:,}; rejected {dict(rejected)}; malformed {dict(malformed)}")

    # ---- stage 2 ----------------------------------------------------------------------------
    t2 = time.time()
    s2_dir = os.path.join(D, "stage2" + suffix)
    tmp = s2_dir + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)

    def left():
        for f in sorted(os.listdir(s1_dir)):
            t = pq.read_table(os.path.join(s1_dir, f))
            yield from zip(t["cid"].to_pylist(), t["formula"].to_pylist(), t["mass"].to_pylist())

    malformed, ex, rejected, rows = Counter(), defaultdict(list), Counter(), [0]
    left_only, right_only = [0], [0]
    left_only_ex = []

    def right():
        fh, it = lines(os.path.join(D, "CID-SMILES.gz"), args.limit_lines)
        for line in it:
            rows[0] += 1
            rec, why = parse_smiles_line(line)
            if rec is None:
                malformed[why] += 1
                if len(ex[why]) < 5:
                    ex[why].append(line[:120])
                continue
            yield rec
            if rows[0] % 20_000_000 == 0:
                say(f"stage 2: {rows[0]:,} SMILES rows read")
        fh.close()

    def on_left(r):
        left_only[0] += 1
        if len(left_only_ex) < 5:
            left_only_ex.append(r[0])

    def on_right(_):
        right_only[0] += 1

    w = PartWriter(tmp, pa.schema([("cid", pa.int64()), ("smiles", pa.string()), ("formula", pa.string()),
                                   ("mass", pa.float64())]), args.chunk)
    h = hashlib.sha256()
    try:
        for (cid, formula, mass), (_, smi) in merge_join(left(), right(), on_left, on_right):
            r = stage2_reason(smi)
            if r:
                rejected[r] += 1
                continue
            w.add(cid, smi, formula, mass)
            h.update(f"{cid}\t{smi}\n".encode())
    except ValueError as e:
        raise SystemExit(f"STOP: unreliable join: {e}")
    w.flush()
    shutil.rmtree(s2_dir, ignore_errors=True)
    os.replace(tmp, s2_dir)
    m2 = {"script": "scripts/filter_pubchem.py", "md5": sums, "rules": RULES, "limit_lines": args.limit_lines,
          "source": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/",
          "stage1": m1,
          "stage2": {"smiles_rows": rows[0], "joined": w.n + sum(rejected.values()), "kept": w.n, "rejected": dict(rejected),
                     "malformed": dict(malformed), "malformed_examples": dict(ex),
                     "stage1_without_smiles": left_only[0], "stage1_without_smiles_examples": left_only_ex,
                     "smiles_without_stage1_match": right_only[0], "parts": w.part, "bytes": dir_bytes(s2_dir),
                     "output_sha256": h.hexdigest(), "seconds": round(time.time() - t2, 1)},
          "versions": {"python": platform.python_version(), "pyarrow": pa.__version__},
          "peak_memory_mb": peak_mb(), "runtime_seconds": round(time.time() - t0, 1)}
    json.dump(m2, open(os.path.join(D, f"stage2_manifest{suffix}.json"), "w"), indent=2)
    say(f"stage 2 done: kept {w.n:,}; rejected {dict(rejected)}; malformed {dict(malformed)}; "
        f"stage-1 rows without SMILES {left_only[0]:,}")


if __name__ == "__main__":
    main()
