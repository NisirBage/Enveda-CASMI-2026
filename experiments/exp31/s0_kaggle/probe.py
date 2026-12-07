# exp31 S0 v2: install the RDKit wheel offline from the attached private dataset, then run the same checks as v1.
import glob, subprocess, sys
whl = glob.glob("/kaggle/input/**/rdkit-*.whl", recursive=True)
print("wheels found:", whl)
if whl:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", whl[0]], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
import numpy, PIL
print("numpy", numpy.__version__, "Pillow", PIL.__version__)
import json, sys, time, importlib, importlib.util
importlib.invalidate_caches()
out = {"wheel": whl[0] if whl else None, "numpy": numpy.__version__, "pillow": PIL.__version__, "python": sys.version, "rdkit_spec": importlib.util.find_spec("rdkit") is not None}
try:
    import rdkit
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, rdChemReactions, Descriptors
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    out["rdkit_version"] = rdkit.__version__
    m = Chem.MolFromSmiles("Oc1ccc(cc1)C=CC(=O)O")  # p-coumaric acid
    rxn = rdChemReactions.ReactionFromSmarts("[OX2H1;!$(O-C=O):1]>>[O:1]C")  # exp12 O-methylation rule
    prods = set()
    for ps in rxn.RunReactants((m,)):
        p = ps[0]; Chem.SanitizeMol(p); prods.add(Chem.MolToSmiles(p))
    out["reaction_products"] = sorted(prods)
    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
    out["morgan_on_bits"] = fp.GetNumOnBits()
    out["inchikey"] = Chem.MolToInchiKey(m)
    out["exact_mass"] = round(Descriptors.ExactMolWt(m), 5)
    t = time.time()
    for _ in range(2000):
        AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles("Oc1ccc(cc1)C=CC(=O)OC"), 2, nBits=2048)
    out["sec_per_1000_parse_fp"] = round((time.time() - t) / 2, 4)
    out["ok"] = True
except Exception as e:
    out["ok"] = False; out["error"] = repr(e)
print(json.dumps(out, indent=2))
json.dump(out, open("rdkit_probe.json", "w"), indent=2)
