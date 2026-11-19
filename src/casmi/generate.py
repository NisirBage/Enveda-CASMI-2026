"""Rule-based candidate generation: single edits of spectral-neighbour structures (exp12 prototype; needs RDKit).

Each rule is one reaction SMARTS applied once, at every matching site, to a neighbour structure. The rule set covers the
modifications exp11 found most often between class-3 analogues and their neighbours (methyl, homologation, reduction /
oxidation, dehydration, hydroxyl, acetyl, glycosides, glycine conjugates, sulfate), in both directions where a
reverse makes sense. Products are sanitized, stereochemistry is dropped (the metric ignores it), and they are deduplicated
by standard InChIKey first block. Only products within `ppm` of the query's neutral mass are kept.
"""

from __future__ import annotations

HEXOSE = "C1OC(CO)C(O)C(O)C1O"
PENTOSE = "C1OCC(O)C(O)C1O"
DEOXYHEXOSE = "C1OC(C)C(O)C(O)C1O"

RULES: dict[str, str] = {
    # methyl / homologation
    "O-methylation": "[OX2H1;!$(O-C=O):1]>>[O:1]C",
    "O-demethylation": "[OX2:1]-[CH3]>>[OH1:1]",
    "N-methylation": "[NX3;H1,H2;!$(N-C=O):1]>>[N:1]C",
    "N-demethylation": "[NX3:1]-[CH3]>>[N:1]",
    "C-methylation (aromatic)": "[cH:1]>>[c:1]C",
    "chain extension (CH3 to C2H5)": "[CH3;!$(C-[O,N,S]):1]>>[CH2:1]C",
    "chain shortening (C2H5 to CH3)": "[CH2:1]-[CH3]>>[CH3:1]",
    # reduction / oxidation / dehydration / hydroxyl
    "C=C reduction": "[C:1]=[C:2]>>[C:1][C:2]",
    "ketone reduction": "[#6:2][CX3:1](=O)[#6:3]>>[#6:2][C:1](O)[#6:3]",
    "alcohol oxidation": "[#6:2][CX4H1:1]([OH1])[#6:3]>>[#6:2][C:1](=O)[#6:3]",
    "dehydration": "[CX4;!H0:1]-[CX4:2]-[OH1]>>[C:1]=[C:2]",
    "aromatic hydroxylation": "[cH:1]>>[c:1]O",
    "aromatic dehydroxylation": "[c:1]-[OH1]>>[cH:1]",
    "aliphatic dehydroxylation": "[CX4:1]-[OH1]>>[C:1]",
    # acylation / conjugation
    "O-acetylation": "[OX2H1;!$(O-C=O):1]>>[O:1]C(C)=O",
    "O-deacetylation": "[OX2:1]-C(=O)[CH3]>>[OH1:1]",
    "glycine conjugation": "[CX3:1](=O)[OH1]>>[C:1](=O)NCC(=O)O",
    "glycine deconjugation": "[CX3:1](=O)[NH1][CH2]C(=O)[OH1]>>[C:1](=O)O",
    "O-sulfation": "[OX2H1;!$(O-C=O):1]>>[O:1]S(=O)(=O)O",
    "O-desulfation": "[OX2:1]-S(=O)(=O)[OH1]>>[OH1:1]",
    # glycosides (sugar added to / removed from an OH; stereo is ignored by the metric)
    "O-hexosylation": f"[OX2H1;!$(O-C=O):1]>>[O:1]{HEXOSE}",
    "O-pentosylation": f"[OX2H1;!$(O-C=O):1]>>[O:1]{PENTOSE}",
    "O-deoxyhexosylation": f"[OX2H1;!$(O-C=O):1]>>[O:1]{DEOXYHEXOSE}",
    "de-hexosylation": "[O;!R:1]-[CH1;R]1O[CH1;R]([CH2][OH1])[CH1;R]([OH1])[CH1;R]([OH1])[CH1;R]1[OH1]>>[OH1:1]",
    "de-pentosylation": "[O;!R:1]-[CH1;R]1O[CH2;R][CH1;R]([OH1])[CH1;R]([OH1])[CH1;R]1[OH1]>>[OH1:1]",
    "de-deoxyhexosylation": "[O;!R:1]-[CH1;R]1O[CH1;R]([CH3])[CH1;R]([OH1])[CH1;R]([OH1])[CH1;R]1[OH1]>>[OH1:1]",
}

_rxns = None


def _reactions():
    global _rxns
    if _rxns is None:
        from rdkit.Chem import AllChem
        _rxns = {name: AllChem.ReactionFromSmarts(sm) for name, sm in RULES.items()}
    return _rxns


def edit_products(smiles: str, max_products_per_rule: int = 200) -> list[tuple[str, str, float, str]]:
    """All single-edit products of one structure: [(rule, smiles, exact_mass, fast_ik14)], deduplicated by fast key."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    Chem.RemoveStereochemistry(mol)
    parent = Chem.MolToInchiKey(mol)[:14]
    out, seen = [], {parent}
    for name, rxn in _reactions().items():
        try:
            prods = rxn.RunReactants((mol,), maxProducts=max_products_per_rule)
        except Exception:
            continue
        for (p,) in prods:
            try:
                Chem.SanitizeMol(p)
                smi = Chem.MolToSmiles(p)
                m2 = Chem.MolFromSmiles(smi)
                if m2 is None or len(Chem.GetMolFrags(m2)) != 1:
                    continue
                key = Chem.MolToInchiKey(m2)[:14]
            except Exception:
                continue
            if not key or key in seen:
                continue
            seen.add(key)
            out.append((name, smi, ExactMolWt(m2), key))
    return out
