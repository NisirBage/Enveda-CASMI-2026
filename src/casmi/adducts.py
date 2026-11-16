"""Precursor m/z <-> neutral monoisotopic mass for the ten adducts the hidden test set can contain.

All test adducts are singly charged with one molecule (M), so:
    precursor_mz = M + shift      =>      M = precursor_mz - shift

Shifts are computed from monoisotopic atomic masses and the electron mass (positive ions lose an electron,
negative ions gain one). They're verified empirically against labelled training spectra in exp01.
"""

from __future__ import annotations

import math

ELECTRON = 0.000548579909
H = 1.00782503223
PROTON = H - ELECTRON
O = 15.99491461957
C = 12.0
N = 14.00307400443
NA = 22.9897692820
K = 38.9637064864
CL = 34.968852682
H2O = 2 * H + O

ADDUCT_SHIFT: dict[str, float] = {
    "[M+H]+": PROTON,
    "[M+NH4]+": N + 4 * H - ELECTRON,
    "[M+Na]+": NA - ELECTRON,
    "[M+K]+": K - ELECTRON,
    "[M-H2O+H]+": PROTON - H2O,
    "[M-2H2O+H]+": PROTON - 2 * H2O,
    "[M-H]-": -PROTON,
    "[M-H2O-H]-": -PROTON - H2O,
    "[M+CH2O2-H]-": (C + 2 * H + 2 * O) - PROTON,
    "[M+Cl]-": CL + ELECTRON,
}

ADDUCT_MODE = {a: ("positive" if a.endswith("+") else "negative") for a in ADDUCT_SHIFT}


def neutral_mass(precursor_mz: float, adduct: str) -> float:
    """Neutral monoisotopic mass implied by precursor m/z and adduct, or NaN for an unsupported adduct."""
    shift = ADDUCT_SHIFT.get(adduct)
    if shift is None or precursor_mz is None or math.isnan(precursor_mz):
        return float("nan")
    return precursor_mz - shift


def ppm(observed: float, theoretical: float) -> float:
    return (observed - theoretical) / theoretical * 1e6
