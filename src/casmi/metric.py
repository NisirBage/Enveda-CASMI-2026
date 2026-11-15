"""Local MRR@25 scorer that reproduces the official CASMI 2026 metric without pandas.

Port of `score()` from https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank (version 14).
Validation rules and error messages match the official ones. The only additions are
`reciprocal_ranks()`, which returns per-molecule results for error analysis, and `read_submission_csv()`.

Behaviour reproduced from the official scorer:
- Each molecule scores 1/rank of the first guess whose scoring IK14 is in the answer's accepted set, else 0.
- Answer SMILES may be several comma-separated alternatives.
- Empty guesses (e.g. "CCO;;CC") are dropped before ranking, so they do NOT use a rank.
- Unparseable guesses do use a rank; they just never match.
- A molecule in the solution but missing from the submission scores 0.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping

from casmi.identity import canonicalize_smiles_to_ik14, heavy_atom_composition

MAX_RANK = 25


class ParticipantVisibleError(Exception):
    pass


class HostVisibleError(Exception):
    pass


def parse_submission(
    rows: Iterable[tuple[str | None, str | None]], max_rank: int = MAX_RANK
) -> dict[str, list[str]]:
    """Validate (molecule_id, smiles) rows exactly as the official scorer does. Returns mol_id -> guesses."""
    if not isinstance(max_rank, int) or max_rank < 1:
        raise ValueError(f"max_rank must be a positive integer, got {max_rank!r}")
    rows = list(rows)
    if len(rows) == 0:
        raise ParticipantVisibleError("Submission is empty")
    if any(mid is None or smi is None for mid, smi in rows):
        raise ParticipantVisibleError("NaN in required columns")
    ids = [mid for mid, _ in rows]
    if len(set(ids)) != len(ids):
        raise ParticipantVisibleError("Each molecule_id must appear exactly once")

    guesses_by_molecule: dict[str, list[str]] = {}
    for molecule_id, raw_guesses in rows:
        parsed = [c.strip() for c in str(raw_guesses).split(";")]
        parsed = [c for c in parsed if c]
        if not parsed:
            raise ParticipantVisibleError(f"No guesses for molecule_id {molecule_id}")
        if len(parsed) > max_rank:
            raise ParticipantVisibleError(
                f"At most {max_rank} semicolon-separated guesses per molecule_id, got {len(parsed)} for {molecule_id}"
            )
        guesses_by_molecule[molecule_id] = parsed
    return guesses_by_molecule


def read_submission_csv(path: str) -> list[tuple[str | None, str | None]]:
    """Read a submission CSV into (molecule_id, smiles) rows. Empty cells become None, like pandas NaN."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = ["molecule_id", "smiles"]
        if reader.fieldnames is None or not all(c in reader.fieldnames for c in required):
            raise ParticipantVisibleError(f"Missing columns: {required}")
        return [(r["molecule_id"] or None, r["smiles"] or None) for r in reader]


def _accepted_sets(solution: Mapping[str, str]) -> dict[str, tuple[set[str], set[tuple]]]:
    sol: dict[str, tuple[set[str], set[tuple]]] = {}
    for molecule_id, accept_smiles in solution.items():
        accept_smiles = accept_smiles if isinstance(accept_smiles, str) else ""
        candidates = [s for s in accept_smiles.split(",") if s]
        if not candidates:
            raise HostVisibleError(f"Solution has no answer SMILES for molecule_id {molecule_id}")
        ik14s = {k for k in map(canonicalize_smiles_to_ik14, candidates) if k}
        keys = {k for k in map(heavy_atom_composition, candidates) if k}
        if not ik14s or not keys:
            raise HostVisibleError(
                f"Solution SMILES for molecule_id {molecule_id} could not be parsed: {accept_smiles!r}"
            )
        sol[molecule_id] = (ik14s, keys)
    return sol


def reciprocal_ranks(
    solution: Mapping[str, str],
    rows: Iterable[tuple[str | None, str | None]],
    max_rank: int = MAX_RANK,
) -> dict[str, int | None]:
    """Per-molecule rank (1-based) of the first correct guess, or None if no guess is correct."""
    guesses_by_molecule = parse_submission(rows, max_rank)
    sol = _accepted_sets(solution)

    gate_cache: dict[str, tuple | None] = {}
    canon_cache: dict[str, str | None] = {}
    out: dict[str, int | None] = {}
    for mol_id, (acceptable, accept_keys) in sol.items():
        hit = None
        for rank, guess in enumerate(guesses_by_molecule.get(mol_id, []), 1):
            if guess not in gate_cache:
                gate_cache[guess] = heavy_atom_composition(guess)
            if gate_cache[guess] not in accept_keys:
                continue
            if guess not in canon_cache:
                canon_cache[guess] = canonicalize_smiles_to_ik14(guess)
            if canon_cache[guess] in acceptable:
                hit = rank
                break
        out[mol_id] = hit
    return out


def score(
    solution: Mapping[str, str],
    rows: Iterable[tuple[str | None, str | None]],
    max_rank: int = MAX_RANK,
) -> float:
    """Official MRR@max_rank. `solution` maps molecule_id -> answer SMILES (comma-separated alternatives)."""
    ranks = reciprocal_ranks(solution, rows, max_rank)
    if not ranks:
        return float("nan")
    return sum(1.0 / r if r else 0.0 for r in ranks.values()) / len(ranks)
