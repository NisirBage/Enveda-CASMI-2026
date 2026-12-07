# exp31 S0: RDKit on Kaggle — absent from the image; works from an attached wheel (passed)

- Probe: private script kernel `nisirsanangbage/casmi26-exp31-rdkit-probe` v1 (internet off, competition source attached),
  pushed 2026-12-07 with the user's approval. Files: `s0_kaggle/probe.py`, `s0_kaggle/kernel-metadata.json`, output in `s0_kaggle/output/`.
- Result: `ModuleNotFoundError: No module named 'rdkit'`. Kaggle runs Python 3.13.18 (Linux).
- Local run of the same probe (RDKit 2026.03.3): reaction, Morgan fingerprint, InChIKey and mass all work; about 0.27 s per 1,000
  parse + fingerprint.

Per `config.json` (S0), the experiment stops unless the user approves an RDKit wheel attached as a private Kaggle dataset.
Matching wheel on PyPI: `rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl`, 37.2 MB (sha256 prefix 9a21f96d92c434c3); it
needs numpy and Pillow, which the Kaggle image is expected to provide (to be confirmed by a second probe).

## Update: S0 passed with the wheel (2026-12-07, user approved the download)
- Wheel downloaded from files.pythonhosted.org into `data/external/rdkit_wheel/` (37,187,145 bytes; sha256
  `9a21f96d92c434c32a4c0d1cc6ebde5f0e57ddbbf24cbfbfd085a3a80e1ceab3`, equal to PyPI's digest; `download_manifest.json`).
- Uploaded as the private dataset `nisirsanangbage/casmi26-rdkit-wheel` (status ready).
- Probe v2 (same kernel, version 2, internet off) installs it with `pip install --no-index --no-deps` and reruns v1's checks.
  Output in `s0_kaggle/output_v2/`: `Successfully installed rdkit-2026.3.3`; numpy 2.1.3, Pillow 13.0.0 present.
- Reaction product, Morgan on-bit count (21), InChIKey and exact mass are **identical to the local run**. Parse + fingerprint:
  0.12 s per 1,000 on Kaggle (0.27 s locally).
- **S0 passed.** The next stage, S1 (Rachel retraining of V3 and C1 with E11 blocked), needs the user's approval.
