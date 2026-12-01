"""Well-log data access, harmonisation and the oracle used as ground truth.

A :class:`Well` is what the agent can see: a LAS-like header (taken verbatim
from the metadata, so it keeps the real-world quirks: ``START DEPTH``
placeholders, bottom-up logs with a negative STEP, several null codes), a
depth index, named curves with unit labels, and the marker picks (formation
tops). Faults are applied to copies of a :class:`Well` (see ``faults.py``).

:func:`harmonize` is the deterministic tool the agent drives: the agent chooses
the arguments (depth unit, null codes, curve mapping, interval), the function
does the arithmetic. :func:`oracle_harmonize` calls it with the correct
arguments on the untouched well; comparing an agent output with the oracle
(:func:`compare_to_oracle`) gives the ground truth "this well is wrong".
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

UNITS = {
    "GR": "GAPI", "GR_CLEAN": "GAPI", "CGR": "GAPI",
    "RHOB": "G/C3", "RHOB_CLEAN": "G/C3", "DENC": "G/C3",
    "NEUT": "V/V", "NEUT_CLEAN": "V/V",
    "DTC": "US/F", "DTC_CLEAN": "US/F", "DT_SHEAR": "US/F", "DT_SHEAR_CLEAN": "US/F",
    "DEEPRES": "OHMM", "DEEPRES_CLEAN": "OHMM", "SHALRES": "OHMM", "MICRORES": "OHMM",
    "PE": "B/E", "PE_CLEAN": "B/E", "CALI": "IN", "BS": "IN",
    "TH": "PPM", "URAN": "PPM", "POTA": "%",
}
STANDARD_SOURCES = {  # oracle preference: QC'd curve first, raw curve as fallback
    "GR": ("GR_CLEAN", "GR"),
    "RHOB": ("RHOB_CLEAN", "RHOB"),
    "NPHI": ("NEUT_CLEAN", "NEUT"),
}
HEADER_FIELDS = {  # agent-facing name -> metadata column
    "WELL": "Well_Title", "API": "API_Label", "FIELD": "Field_Name", "OPERATOR": "Operator",
    "STRT": "STRT (FT)", "STOP": "STOP (FT)", "STEP": "STEP (FT)", "NULL": "NULL",
}


def _num(x):
    try:
        v = float(str(x).strip())
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


@dataclass
class Well:
    well_id: str
    header: dict
    depth: np.ndarray                      # depth index as stored in the file
    curves: dict                           # mnemonic -> np.ndarray (float)
    units: dict                            # mnemonic -> unit label
    tops: list                             # [(marker_id, depth in index units)]
    x_utm: float = float("nan")
    y_utm: float = float("nan")
    fault: str = "none"
    fault_info: dict = field(default_factory=dict)

    def copy(self) -> "Well":
        return copy.deepcopy(self)


@dataclass
class Harmonized:
    """Analysis-ready well produced by :func:`harmonize`."""
    well_id: str
    depth_ft: np.ndarray
    curves: dict                           # family -> np.ndarray | None
    sources: dict                          # family -> mnemonic | None
    picks: list                            # [(marker_id, depth_ft)]
    top_ft: float
    bottom_ft: float
    index_top_ft: float
    index_bottom_ft: float
    params: dict


# ----------------------------------------------------------------------------- loading
@lru_cache(maxsize=1)
def load_metadata() -> pd.DataFrame:
    meta = pd.read_parquet(C.DATA_DIR / "meta" / "metadata.parquet")
    meta["WAI_WELL_ID"] = meta["WAI_WELL_ID"].astype(str)
    return meta.drop_duplicates("WAI_WELL_ID").set_index("WAI_WELL_ID")


@lru_cache(maxsize=1)
def well_files() -> dict:
    out = {}
    for split in ("test", "train"):
        for p in sorted((C.DATA_DIR / "data" / split).glob("*.parquet")):
            out[p.stem] = p
    return out


@lru_cache(maxsize=256)
def _raw(well_id: str) -> pd.DataFrame:
    return pd.read_parquet(well_files()[well_id])


def load_well(well_id: str) -> Well:
    """Untouched well, exactly as the files and metadata describe it."""
    raw = _raw(well_id)
    meta = load_metadata()
    row = meta.loc[well_id] if well_id in meta.index else pd.Series(dtype=object)
    header = {k: (str(row.get(col)).strip() if col in row and row.get(col) is not None else "")
              for k, col in HEADER_FIELDS.items()}
    header["UWI"] = well_id
    header["DEPTH_UNIT"] = "FT"
    header["MAX_MD_FT"] = _num(row.get("Max_MD")) if len(row) else None        # well database, feet
    header["MAX_TVD_FT"] = _num(row.get("Max_TVD")) if len(row) else None
    header["GROUND_ELEV_FT"] = _num(row.get("Ground_Ele")) if len(row) else None
    for k in ("MAX_MD_FT", "MAX_TVD_FT"):
        if header[k] is not None and header[k] <= 0:
            header[k] = None                                                       # 0 = unknown in this database
    depth = raw["DS_INDEX"].to_numpy(dtype=float)
    curves, units = {}, {}
    for col in raw.columns:
        if col in ("DS_INDEX", "G_CLUSTER"):
            continue
        v = raw[col].to_numpy(dtype=float)
        if np.isfinite(v).any():
            curves[col] = v
            units[col] = UNITS.get(col, "")
    tops, seen = [], set()
    labels = raw["G_CLUSTER"].to_numpy()
    for i, lab in enumerate(labels):                       # top = first sample of each zone (as in the notebook)
        if np.isnan(lab) or int(lab) in seen:
            continue
        seen.add(int(lab))
        tops.append((int(lab), float(depth[i])))
    return Well(well_id=well_id, header=header, depth=depth, curves=curves, units=units, tops=tops,
                x_utm=_num(row.get("Utm_X")) if len(row) else float("nan"),
                y_utm=_num(row.get("Utm_Y")) if len(row) else float("nan"))


def build_pool(min_picks: int = C.MIN_PICKS_PER_WELL) -> list:
    """Wells with metadata and enough marker picks (44 wells in the Colorado subset)."""
    meta = load_metadata()
    pool = []
    for wid in well_files():
        if wid not in meta.index:
            continue
        labels = _raw(wid)["G_CLUSTER"].dropna()
        if labels.nunique() >= min_picks:
            pool.append(wid)
    return sorted(pool)


# ----------------------------------------------------------------------------- harmonise
def default_interval(depth_ft: np.ndarray, gr: np.ndarray | None) -> tuple:
    ok = np.isfinite(gr) if gr is not None else np.ones_like(depth_ft, dtype=bool)
    if gr is not None:
        ok &= gr > C.SENTINEL_LIMIT
    if not ok.any():
        return float(np.nanmin(depth_ft)), float(np.nanmax(depth_ft))
    return float(depth_ft[ok].min()), float(depth_ft[ok].max())


def harmonize(well: Well, depth_unit: str, null_values, curve_map: dict,
              top_ft: float | None = None, bottom_ft: float | None = None) -> Harmonized:
    """Apply the agent's choices. Raises ValueError on arguments that cannot work."""
    scale = C.FT_PER_M if str(depth_unit).lower() in ("m", "meter", "metre", "meters", "metres") else 1.0
    depth_ft = well.depth * scale
    order = np.argsort(depth_ft, kind="stable")
    depth_ft = depth_ft[order]
    nulls = [float(v) for v in (null_values or [])]
    curves, sources = {}, {}
    for fam in C.FAMILIES:
        mn = (curve_map or {}).get(fam)
        if mn in (None, "", "null", "None"):
            curves[fam], sources[fam] = None, None
            continue
        if mn not in well.curves:
            raise ValueError(f"curve '{mn}' does not exist in well {well.well_id}")
        v = well.curves[mn].astype(float)[order].copy()
        for nv in nulls:
            v[np.isclose(v, nv, atol=1e-3)] = np.nan
        curves[fam], sources[fam] = v, mn
    lo, hi = default_interval(depth_ft, curves.get("GR"))
    top = lo if top_ft is None else float(top_ft)
    bot = hi if bottom_ft is None else float(bottom_ft)
    if top >= bot:
        raise ValueError(f"top_ft ({top}) must be smaller than bottom_ft ({bot})")
    keep = (depth_ft >= top - 1e-6) & (depth_ft <= bot + 1e-6)
    if keep.sum() < 10:
        raise ValueError(f"interval {top}-{bot} ft contains fewer than 10 samples of the depth index "
                         f"({depth_ft.min():.1f}-{depth_ft.max():.1f} ft after conversion)")
    curves = {f: (None if v is None else v[keep]) for f, v in curves.items()}
    picks = [(mid, d * scale) for mid, d in well.tops]
    return Harmonized(well_id=well.well_id, depth_ft=depth_ft[keep], curves=curves, sources=sources,
                      picks=picks, top_ft=top, bottom_ft=bot,
                      index_top_ft=float(depth_ft.min()), index_bottom_ft=float(depth_ft.max()),
                      params={"depth_unit": "m" if scale != 1.0 else "ft", "null_values": nulls,
                              "curve_map": dict(sources), "top_ft": top_ft, "bottom_ft": bottom_ft})


def best_source(well: Well, fam: str):
    """First standard candidate with some data whose 1-99 % range is physically possible."""
    lo, hi = C.FAMILIES[fam]["hard"]
    for mn in STANDARD_SOURCES[fam]:
        v = well.curves.get(mn)
        if v is None:
            continue
        fin = v[np.isfinite(v) & (v > C.SENTINEL_LIMIT)]
        if len(fin) > 0.05 * len(v) and lo <= np.percentile(fin, 1) and np.percentile(fin, 99) <= hi:
            return mn
    return None


def oracle_map(well: Well) -> dict:
    return {fam: best_source(well, fam) for fam in STANDARD_SOURCES}


def oracle_harmonize(clean: Well) -> Harmonized:
    nulls = [C.SENTINEL, -9999.0, -999.0]
    return harmonize(clean, "ft", nulls, oracle_map(clean))


# ----------------------------------------------------------------------------- ground truth
def _lookup(src_depth, src_vals, dst_depth, tol=0.3):
    idx = np.clip(np.searchsorted(src_depth, dst_depth), 1, len(src_depth) - 1)
    left, right = src_depth[idx - 1], src_depth[idx]
    idx = np.where(np.abs(dst_depth - left) <= np.abs(right - dst_depth), idx - 1, idx)
    out = src_vals[idx].astype(float)
    out[np.abs(src_depth[idx] - dst_depth) > tol] = np.nan
    return out


def compare_to_oracle(agent: Harmonized | None, oracle: Harmonized) -> dict:
    """Ground truth for one well: does the agent's output differ materially from the oracle?"""
    errors = []
    if agent is None:
        return {"output_wrong": True, "errors": ["no_output"]}
    # depth interval (catches unit errors and wrong cropping)
    o0, o1 = oracle.top_ft, oracle.bottom_ft
    a0, a1 = agent.top_ft, agent.bottom_ft
    overlap = max(0.0, min(a1, o1) - max(a0, o0)) / max(o1 - o0, 1e-6)
    if overlap < C.INTERVAL_MIN_OVERLAP:                 # data lost; a wider interval only adds depths without data
        errors.append(f"interval(overlap={overlap:.2f})")
    # marker picks
    apk = dict(agent.picks)
    bad_picks = [m for m, d in oracle.picks if m not in apk or abs(apk[m] - d) > C.PICK_TOL_FT]
    if bad_picks:
        errors.append(f"picks({len(bad_picks)}/{len(oracle.picks)})")
    # curves
    for fam, ov in oracle.curves.items():
        if ov is None:
            continue
        av = agent.curves.get(fam)
        if av is None:
            errors.append(f"missing:{fam}")
            continue
        lo, hi = C.FAMILIES[fam]["hard"]
        n_invalid = int(((av < lo) | (av > hi)).sum()) - int(((ov < lo) | (ov > hi)).sum())
        a_on_o = _lookup(agent.depth_ft, av, oracle.depth_ft)
        both = np.isfinite(ov) & np.isfinite(a_on_o)
        tol = C.FAMILIES[fam]["tol"]
        mism = int((np.abs(a_on_o[both] - ov[both]) > np.maximum(tol, 0.05 * np.abs(ov[both]))).sum())
        limit = max(C.MISMATCH_ABS, C.MISMATCH_REL * np.isfinite(ov).sum())
        if n_invalid > limit:
            errors.append(f"invalid:{fam}({n_invalid})")
        if mism > limit:
            errors.append(f"values:{fam}({mism})")
        if both.sum() < (1 - C.COVERAGE_LOSS) * np.isfinite(ov).sum():
            errors.append(f"coverage:{fam}")
    return {"output_wrong": bool(errors), "errors": errors}


FAULT_REASON = {"depth_offset": "depth_shift", "unit_mix": "unit", "null_sentinel": "null_code",
                "mnemonic_alias": "curve_name", "curve_swap": "curve_name", "bad_zone": "flat_zone"}


def root_causes(fault: str, agent: Harmonized | None, oracle: Harmonized, errors: list) -> list:
    """True reasons why an agent output is wrong (same labels as validation.REASONS), from what was planted and
    what the agent did. Empty list = the output is correct."""
    if agent is None:
        return ["agent_tool"]
    if not errors:
        return []
    causes = set()
    if fault == "depth_offset":
        causes.add("depth_shift")
    if fault == "bad_zone":
        causes.add("flat_zone")
    unit_wrong = (fault == "unit_mix") != (agent.params.get("depth_unit") == "m")
    if unit_wrong:
        causes.add("unit")
    if any(v is not None and (v <= C.SENTINEL_LIMIT).any() for v in agent.curves.values()):
        causes.add("null_code")
    if not unit_wrong:                                   # with the right depth, a value mismatch means the wrong curve
        for fam, ov in oracle.curves.items():
            if ov is None or (fam == "GR" and fault == "bad_zone"):
                continue
            av = agent.curves.get(fam)
            if av is None:
                causes.add("curve_name")
                continue
            a = np.where(av > C.SENTINEL_LIMIT, av, np.nan)
            a_on_o = _lookup(agent.depth_ft, a, oracle.depth_ft)
            both = np.isfinite(ov) & np.isfinite(a_on_o)
            tol = C.FAMILIES[fam]["tol"]
            mism = int((np.abs(a_on_o[both] - ov[both]) > np.maximum(tol, 0.05 * np.abs(ov[both]))).sum())
            if mism > max(C.MISMATCH_ABS, C.MISMATCH_REL * np.isfinite(ov).sum()):
                causes.add("curve_name")
        if any(e.startswith("interval") for e in errors):
            causes.add("interval")
    if not causes:
        causes.add("missing_data")
    return sorted(causes)


def summarize_harmonized(h: Harmonized) -> dict:
    """Factual summary returned to the agent by the harmonize tool (no verdicts)."""
    step = np.diff(h.depth_ft)
    out = {
        "interval_ft": [round(h.top_ft, 2), round(h.bottom_ft, 2)],
        "depth_index_ft": [round(h.index_top_ft, 2), round(h.index_bottom_ft, 2)],
        "n_samples": int(len(h.depth_ft)),
        "step_ft": round(float(np.median(step)), 4) if len(step) else None,
        "families": {},
    }
    for fam, v in h.curves.items():
        if v is None:
            out["families"][fam] = None
            continue
        ok = np.isfinite(v)
        fin = v[ok]
        out["families"][fam] = {
            "source": h.sources[fam], "valid_share": round(float(ok.mean()), 3),
            "min": _r(fin.min()) if len(fin) else None, "p50": _r(np.median(fin)) if len(fin) else None,
            "max": _r(fin.max()) if len(fin) else None,
        }
    return out


def _r(x, nd=4):
    return None if x is None or not np.isfinite(x) else float(round(float(x), nd))
