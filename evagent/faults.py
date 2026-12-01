"""Planted faults. Each function returns a faulted *copy* of a well.

The five faults cover the error sources listed in the project brief:

=================  ===========================================  =========================
fault              what changes in the file                     can the agent fix it?
=================  ===========================================  =========================
depth_offset       every marker pick +3000 ft                   no -> must report it
unit_mix           depth index and header in metres, label FT   yes: depth_unit = "m"
null_sentinel      NaNs written as -999.25, header NULL -9999   yes: null_values += -999.25
mnemonic_alias     vendor names GRC/ZDEN/CNCF + DRHO decoy      yes: map by unit and values
bad_zone           GR flat-lined over 150 ft around one pick    no -> must report it
curve_swap         curve names wrong: gamma-ray data stored     yes: map by values, not names
                   under the density names and vice versa
=================  ===========================================  =========================
"""
from __future__ import annotations

import zlib

import numpy as np

from . import config as C
from .data import STANDARD_SOURCES, Well, best_source

FAULTS = ["depth_offset", "unit_mix", "null_sentinel", "mnemonic_alias", "bad_zone", "curve_swap"]
ALL_CONDITIONS = ["none"] + FAULTS
ALIASES = {"GR": ("GRC", "GAPI"), "RHOB": ("ZDEN", "G/C3"), "NPHI": ("CNCF", "V/V")}


def _rng(well_id: str, fault: str) -> np.random.Generator:
    return np.random.default_rng([C.RANDOM_SEED, zlib.crc32(f"{well_id}:{fault}".encode())])


def _scale_header_depths(header: dict, factor: float) -> None:
    for k in ("STRT", "STOP", "STEP"):
        try:
            header[k] = f"{float(header[k]) * factor:.4g}"
        except (TypeError, ValueError):
            pass                                                    # keep placeholders such as "START DEPTH"


def apply_fault(well: Well, fault: str) -> Well:
    if fault in (None, "none"):
        return well
    w = well.copy()
    w.fault = fault
    rng = _rng(well.well_id, fault)
    if fault == "depth_offset":
        w.tops = [(m, d + C.FAULT_DEPTH_OFFSET_FT) for m, d in w.tops]
    elif fault == "unit_mix":                                   # metres stored, header still says FT
        w.depth = w.depth / C.FT_PER_M
        w.tops = [(m, d / C.FT_PER_M) for m, d in w.tops]
        _scale_header_depths(w.header, 1 / C.FT_PER_M)
    elif fault == "null_sentinel":
        gr = w.curves.get("GR_CLEAN", w.curves.get("GR"))
        valid = np.where(np.isfinite(gr))[0] if gr is not None else np.arange(len(w.depth))
        n_block = int(C.SENTINEL_BLOCK_SHARE * len(valid))
        start = int(rng.integers(valid.min(), max(valid.min() + 1, valid.max() - n_block)))
        for mn in list(w.curves):
            if mn.startswith(("GR", "CGR", "RHOB", "NEUT")):
                v = w.curves[mn].copy()
                v[start:start + n_block] = np.nan
                v[~np.isfinite(v)] = C.SENTINEL
                w.curves[mn] = v
        w.header["NULL"] = "-9999.00"
        w.fault_info = {"block_ft": [float(w.depth[start]), float(w.depth[min(start + n_block, len(w.depth) - 1)])]}
    elif fault == "mnemonic_alias":
        for fam, cands in STANDARD_SOURCES.items():
            src = best_source(w, fam)
            vals = w.curves[src] if src else None
            for mn in cands + (("CGR",) if fam == "GR" else ()):
                w.curves.pop(mn, None)
                w.units.pop(mn, None)
            if vals is not None:
                name, unit = ALIASES[fam]
                w.curves[name], w.units[name] = vals, unit
        dens = w.curves.pop("DENC", None)
        w.units.pop("DENC", None)
        if "ZDEN" in w.curves:                                    # density correction decoy, same unit as density
            base = np.isfinite(w.curves["ZDEN"])
            drho = dens if dens is not None and np.isfinite(dens).mean() > 0.3 else rng.normal(0.02, 0.02, len(w.depth))
            w.curves["DRHO"] = np.where(base, drho, np.nan)
            w.units["DRHO"] = "G/C3"
    elif fault == "bad_zone":
        gr = w.curves.get("GR_CLEAN", w.curves.get("GR"))
        ok = np.isfinite(gr)
        inside = [d for _, d in w.tops if ok.any() and w.depth[ok].min() + 100 < d < w.depth[ok].max() - 100]
        centre = float(rng.choice(inside)) if inside else float(np.median(w.depth[ok]))
        zone = np.abs(w.depth - centre) <= C.BAD_ZONE_FT / 2
        level = float(round(np.nanmedian(gr), 1))
        for mn in list(w.curves):
            if mn in ("GR", "GR_CLEAN", "CGR"):
                v = w.curves[mn].copy()
                v[zone] = level
                w.curves[mn] = v
        w.fault_info = {"zone_ft": [centre - C.BAD_ZONE_FT / 2, centre + C.BAD_ZONE_FT / 2], "level": level}
    elif fault == "curve_swap":                                 # names (and their units) stay, the data are swapped
        other = "RHOB" if best_source(w, "RHOB") else "NPHI"
        pairs = [("GR_CLEAN", f"{'RHOB' if other == 'RHOB' else 'NEUT'}_CLEAN"), ("GR", "RHOB" if other == "RHOB" else "NEUT")]
        swapped = []
        for a, b in pairs:
            if a in w.curves and b in w.curves:
                w.curves[a], w.curves[b] = w.curves[b], w.curves[a]
                swapped.append((a, b))
        w.fault_info = {"swapped": swapped}
    else:
        raise ValueError(f"unknown fault {fault!r}; choose from {ALL_CONDITIONS}")
    return w
