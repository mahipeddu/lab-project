"""The validation layer.

Three levels, all deterministic (no LLM):

* :func:`check_tool_args` - every tool call is checked before it runs
  ("tool availability and argument validity").
* :func:`validate_well` - the agent's output for one well is checked against
  the brief's categories (schema, mnemonics/families, units, depth index,
  missing values, intermediate outputs, domain rules).
* :func:`gate` - the sample-level decision: go to the full run or stop.

:func:`cheap_profile` computes the cheap per-well statistics that need no
agent at all (hypothesis H4). They feed the anomaly-aware sampler and the
"cheap check on every well" baseline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from . import config as C
from .data import Harmonized, Well, _num

# category names follow the bullet list of the project brief
CATEGORIES = {
    "tool_calls": "tool availability and argument validity",
    "schema": "schema and metadata consistency",
    "curve_family": "curve mnemonics and semantic families",
    "depth_unit": "measurement units and unit conversions",
    "depth_index": "depth ranges, ordering and sampling intervals",
    "missing_values": "missing values and abnormal observations",
    "marker_picks": "consistency of intermediate outputs",
    "regional": "compliance with domain rules",
}


@dataclass
class Check:
    check: str
    category: str
    status: str          # pass | warn | fail
    blocking: bool
    detail: str


_UNIT_FAMILY = {"GAPI": "GR", "API": "GR", "G/C3": "RHOB", "G/CC": "RHOB", "V/V": "NPHI", "PU": "NPHI", "DEC": "NPHI"}


def _unit_family(unit: str):
    return _UNIT_FAMILY.get(str(unit).upper().replace(" ", ""))


def _ck(check, status, detail, blocking=None):
    return Check(check, CATEGORIES[check], status, status == "fail" if blocking is None else blocking, detail)


# ------------------------------------------------------------------------ tool arguments
def check_tool_args(name: str, args: dict, well: Well, known_tools: set) -> list:
    """Return a list of problems (empty = valid)."""
    if name not in known_tools:
        return [f"unknown tool '{name}'; available: {sorted(known_tools)}"]
    if not isinstance(args, dict):
        return ["arguments must be a JSON object"]
    errs = []
    wid = args.get("well_id")
    if wid is not None and str(wid) != well.well_id:
        errs.append(f"well_id '{wid}' is not the well of this task ({well.well_id})")
    if name == "get_curve_summary":
        mn = args.get("mnemonic")
        if not isinstance(mn, str) or mn not in well.curves:
            errs.append(f"mnemonic '{mn}' not in this well (one mnemonic string); curves: {sorted(well.curves)}")
    if name == "harmonize_well":
        if str(args.get("depth_unit", "")).lower() not in ("ft", "m"):
            errs.append("depth_unit must be 'ft' or 'm'")
        nv = args.get("null_values", [])
        if not isinstance(nv, list) or not all(isinstance(v, (int, float)) for v in nv):
            errs.append("null_values must be a list of numbers")
        cmap = args.get("curve_map")
        if not isinstance(cmap, dict):
            errs.append("curve_map must be an object with keys GR, RHOB, NPHI")
        else:
            for fam, mn in cmap.items():
                if fam not in C.FAMILIES:
                    errs.append(f"curve_map key '{fam}' is not one of {list(C.FAMILIES)}")
                elif mn is not None and not isinstance(mn, str):
                    errs.append(f"curve_map[{fam}] must be one mnemonic string or null, got {type(mn).__name__} {mn!r}")
                elif mn not in (None, "", "null") and mn not in well.curves:
                    errs.append(f"curve_map[{fam}] = '{mn}' does not exist; curves: {sorted(well.curves)}")
            if not cmap.get("GR"):
                errs.append("curve_map must map GR (gamma ray is required)")
        for k in ("top_ft", "bottom_ft"):
            if args.get(k) is not None and not isinstance(args.get(k), (int, float)):
                errs.append(f"{k} must be a number or omitted")
    if name == "submit_well":
        if args.get("verdict") not in ("ok", "problem"):
            errs.append("verdict must be 'ok' or 'problem'")
    return errs


# ------------------------------------------------------------------------ per-well checks
def _longest_flat_ft(v: np.ndarray, step: float) -> float:
    """Longest run of identical consecutive measurements. Null codes are not measurements: a block of -999.25 is
    missing data (reported by the null-code checks), not a flat-lined tool."""
    ok = np.isfinite(v) & (v > C.SENTINEL_LIMIT)
    if ok.sum() < 2:
        return 0.0
    same = np.r_[False, (np.diff(v) == 0) & ok[1:] & ok[:-1]]
    best = cur = 0
    for s in same:
        cur = cur + 1 if s else 0
        best = max(best, cur)
    return best * step


def validate_well(well: Well, h: Harmonized | None, *, n_invalid_calls: int = 0, submitted: bool = True,
                  regional_ref: dict | None = None) -> dict:
    checks = []
    # 1. tool calls
    if h is None:
        checks.append(_ck("tool_calls", "fail", "harmonize_well never succeeded: no output for this well"))
        return _report(checks)
    detail = f"{n_invalid_calls} invalid call(s); submitted={submitted}"
    checks.append(_ck("tool_calls", "warn" if (n_invalid_calls or not submitted) else "pass", detail))
    # 2. schema: GR is required; a family may stay unmapped only if no curve of its unit looks like it
    mapped = [f for f, s in h.sources.items() if s]
    probs = [] if "GR" in mapped else ["GR not mapped"]
    for fam, spec in C.FAMILIES.items():
        if fam in mapped:
            continue
        lo, hi = spec["typical"]
        for mn, v in well.curves.items():
            fin = v[np.isfinite(v) & (v > C.SENTINEL_LIMIT)]
            if (_unit_family(well.units.get(mn, "")) == fam and len(fin) > 0.05 * len(v)
                    and lo <= np.median(fin) <= hi):
                probs.append(f"{fam} left unmapped although '{mn}' ({well.units.get(mn)}) looks like {spec['desc']}")
                break
    checks.append(_ck("schema", "fail" if probs else "pass", "; ".join(probs) or f"families mapped: {mapped}"))
    # 3. curve families: values must look like the family they claim to be
    probs = []
    for fam, v in h.curves.items():
        if v is None:
            continue
        fin = v[np.isfinite(v) & (v > C.SENTINEL_LIMIT)]
        if len(fin) == 0:
            probs.append(f"{fam}<-{h.sources[fam]}: no valid value")
            continue
        med = float(np.median(fin))
        lo, hi = C.FAMILIES[fam]["typical"]
        if not lo <= med <= hi:
            probs.append(f"{fam}<-{h.sources[fam]}: median {med:.3g} outside {lo}-{hi} {C.FAMILIES[fam]['unit']}")
    checks.append(_ck("curve_family", "fail" if probs else "pass", "; ".join(probs) or "values match their families"))
    # 4. depth unit: harmonised bottom against the well database (feet), and the sampling step
    probs = []
    md = well.header.get("MAX_MD_FT")
    if md:
        ratio = h.index_bottom_ft / md
        if not C.MD_RATIO_RANGE[0] <= ratio <= C.MD_RATIO_RANGE[1]:
            probs.append(f"index bottom {h.index_bottom_ft:.0f} ft vs MAX_MD {md:.0f} ft (ratio {ratio:.2f})")
    step = float(np.median(np.diff(h.depth_ft))) if len(h.depth_ft) > 1 else float("nan")
    if not any(abs(step - s) <= C.STEP_REL_TOL * s for s in C.ALLOWED_STEPS_FT):
        probs.append(f"step {step:.4g} ft is not a standard logging step")
    checks.append(_ck("depth_unit", "fail" if probs else "pass", "; ".join(probs) or f"step {step:g} ft, bottom consistent with MAX_MD"))
    # 5. depth index: ordering, range, interval share
    probs = []
    if len(h.depth_ft) > 1 and not np.all(np.diff(h.depth_ft) > 0):
        probs.append("depth not strictly increasing")
    if h.index_top_ft < -100 or h.index_bottom_ft > 30000:
        probs.append(f"depth index {h.index_top_ft:.0f}-{h.index_bottom_ft:.0f} ft is implausible")
    share = (h.bottom_ft - h.top_ft) / max(h.index_bottom_ft - h.index_top_ft, 1e-6)
    if share < C.MIN_INTERVAL_SHARE:
        probs.append(f"interval {h.top_ft:.0f}-{h.bottom_ft:.0f} ft keeps only {share:.0%} of the depth index")
    checks.append(_ck("depth_index", "fail" if probs else "pass", "; ".join(probs) or f"interval {h.top_ft:.0f}-{h.bottom_ft:.0f} ft"))
    # 6. missing values and abnormal observations
    probs = []
    hdr_null = _num(well.header.get("NULL"))
    for fam, v in h.curves.items():
        if v is None:
            continue
        n_sent = int((v <= C.SENTINEL_LIMIT).sum() + (np.isclose(v, hdr_null, atol=1e-3).sum() if hdr_null else 0))
        if n_sent:
            probs.append(f"{fam}: {n_sent} null-code values left in the data")
        flat = _longest_flat_ft(v, step if np.isfinite(step) else C.DATA_STEP_FT)
        if fam == "GR" and flat > C.MAX_FLAT_RUN_FT:
            probs.append(f"GR flat for {flat:.0f} ft (tool failure?)")
    gr = h.curves.get("GR")
    if gr is not None and np.isfinite(gr).mean() < C.MIN_GR_COVERAGE:
        probs.append(f"GR valid on {np.isfinite(gr).mean():.0%} of the interval")
    checks.append(_ck("missing_values", "fail" if probs else "pass", "; ".join(probs) or "no null code, no flat zone"))
    # 7. marker picks against the harmonised log interval (the pilot's check)
    n = len(h.picks)
    below = sum(d > h.bottom_ft + C.DEPTH_TOL_FT for _, d in h.picks)
    above = sum(d < h.top_ft - C.DEPTH_TOL_FT for _, d in h.picks)
    frac = below / max(n, 1)
    status = "fail" if frac > C.MAX_PICKS_BELOW_FRAC else ("warn" if n < C.MIN_PICKS_PER_WELL or above else "pass")
    checks.append(_ck("marker_picks", status, f"{below}/{n} picks below the log bottom ({frac:.0%}, limit {C.MAX_PICKS_BELOW_FRAC:.0%}), {above} above the top"))
    # 8. regional consistency (advisory only: the basin is large and markers move a lot)
    if regional_ref:
        dev = [abs(d - regional_ref[m]) for m, d in h.picks if m in regional_ref]
        med = float(np.median(dev)) if dev else 0.0
        checks.append(_ck("regional", "warn" if med > C.REGIONAL_DEV_FT else "pass",
                          f"median distance to regional depth {med:.0f} ft", blocking=False))
    return _report(checks)


def _report(checks):
    blocked = any(c.blocking and c.status == "fail" for c in checks)
    return {"blocked": blocked, "failed": [c.check for c in checks if c.status == "fail"],
            "checks": [asdict(c) for c in checks]}


# ------------------------------------------------------------------------ sample gate
def gate(reports: list, max_blocked_share: float = 0.0) -> dict:
    """Go/stop for the full run. Default: stop if any sampled well has a blocking failure."""
    n = len(reports)
    blocked = [r for r in reports if r["blocked"]]
    share = len(blocked) / max(n, 1)
    go = n > 0 and share <= max_blocked_share
    reasons = sorted({c for r in blocked for c in r["failed"]})
    return {"go": go, "n_checked": n, "n_blocked": len(blocked), "blocked_share": share, "reasons": reasons}


# ------------------------------------------------------------------------ plan validation
REQUIRED_ORDER = ["get_well_header", "harmonize_well", "get_marker_picks", "submit_well"]
INSPECTION_STEPS = {"get_depth_summary", "get_curve_summary"}


def validate_plan(plan: dict, known_tools: set, strategies: set, n_wells: int, budget_wells: int) -> list:
    checks = []
    steps = plan.get("per_well_steps") or []
    unknown = [s for s in steps if s not in known_tools]
    checks.append(_ck("tool_calls", "fail" if unknown else "pass", f"unknown tools in plan: {unknown}" if unknown else "all planned tools exist"))
    pos = [steps.index(s) if s in steps else -1 for s in REQUIRED_ORDER]
    ordered = all(p >= 0 for p in pos) and pos == sorted(pos)
    checks.append(_ck("schema", "pass" if ordered else "fail", f"required order {REQUIRED_ORDER}: {'ok' if ordered else 'violated'}"))
    # harmonisation choices (unit, nulls, mnemonics) must rest on inspected data, not on the header alone
    h = steps.index("harmonize_well") if "harmonize_well" in steps else len(steps)
    inspected = [s for s in steps[:h] if s in INSPECTION_STEPS]
    checks.append(_ck("depth_unit", "pass" if inspected else "fail",
                      f"data inspected before harmonize_well: {inspected}" if inspected else
                      f"no inspection step ({sorted(INSPECTION_STEPS)}) before harmonize_well: unit, null codes and mnemonics would be guessed"))
    strat_ok = plan.get("sampling_strategy") in strategies
    n = plan.get("sample_size")
    size_ok = isinstance(n, int) and 1 <= n <= min(budget_wells, n_wells)
    checks.append(_ck("regional", "pass" if strat_ok and size_ok else "fail",
                      f"strategy={plan.get('sampling_strategy')!r} size={n!r} (budget {budget_wells} of {n_wells} wells)"))
    return [asdict(c) for c in checks]


# ------------------------------------------------------------------------ cheap profile (no LLM)
def cheap_profile(well: Well, regional_ref: dict | None = None) -> dict:
    """Statistics that cost milliseconds per well and need no agent (H4)."""
    gr_name = next((m for m in ("GR_CLEAN", "GR") if m in well.curves and np.isfinite(well.curves[m]).mean() > 0.3), None)
    gr = well.curves.get(gr_name) if gr_name else None
    ok = np.isfinite(gr) & (gr > C.SENTINEL_LIMIT) if gr is not None else np.isfinite(well.depth)
    top = float(well.depth[ok].min()) if ok.any() else float(well.depth.min())
    bot = float(well.depth[ok].max()) if ok.any() else float(well.depth.max())
    md = well.header.get("MAX_MD_FT")
    strt, stop, step = (_num(well.header.get(k)) for k in ("STRT", "STOP", "STEP"))
    # null codes only matter in the curves the analysis uses (some clean wells have one in CALI or DENC)
    n_sent = int(sum((v <= C.SENTINEL_LIMIT).sum() for m, v in well.curves.items()
                     if _unit_family(well.units.get(m, "")) in C.FAMILIES and m != "DENC" and m != "DRHO"))
    flat = _longest_flat_ft(gr, C.DATA_STEP_FT) if gr is not None else 0.0
    picks = [d for _, d in well.tops]
    below_idx = float(np.mean([d > bot + C.DEPTH_TOL_FT for d in picks])) if picks else 0.0
    below_hdr = float(np.mean([d > stop + C.DEPTH_TOL_FT for d in picks])) if picks and stop is not None else 0.0
    dev = [abs(d - regional_ref[m]) for m, d in well.tops if regional_ref and m in regional_ref]
    std_present = sum(any(m in well.curves for m in c) for c in (("GR_CLEAN", "GR"), ("RHOB_CLEAN", "RHOB"), ("NEUT_CLEAN", "NEUT")))
    # curve names that do not match their values: a curve whose unit says gamma ray / density / neutron must have a
    # median in that family's range (density corrections DENC/DRHO share the density unit but are not densities)
    mismatched = []
    for m, v in well.curves.items():
        fam = _unit_family(well.units.get(m, ""))
        if fam is None or m in CORRECTION_CURVES:
            continue
        fin = v[np.isfinite(v) & (v > C.SENTINEL_LIMIT)]
        lo, hi = C.FAMILIES[fam]["typical"]
        if len(fin) > 0.05 * len(v) and not lo <= float(np.median(fin)) <= hi:
            mismatched.append(m)
    prof = {
        "well_id": well.well_id, "x_utm": well.x_utm, "y_utm": well.y_utm,
        "idx_top_ft": top, "idx_bottom_ft": bot, "n_picks": len(picks),
        "md_ratio": bot / md if md else np.nan,
        "hdr_placeholder": strt is None, "hdr_reversed": bool(step is not None and step < 0),
        "hdr_null": well.header.get("NULL", ""), "hdr_step": step,
        "n_sentinel": n_sent, "gr_flat_ft": flat, "std_families": std_present,
        "picks_below_idx": below_idx, "picks_below_hdr": below_hdr,
        "pick_dev_ft": float(np.median(dev)) if dev else 0.0,
        "name_value_mismatch": len(mismatched), "mismatched_curves": ",".join(mismatched),
        "curve_set": ",".join(sorted(m for m in well.curves if not m.endswith("_CLEAN"))),
    }
    prof["cheap_flag_pilot"] = below_hdr > C.MAX_PICKS_BELOW_FRAC             # exact rule of pilot v2
    prof["preflight_reasons"] = preflight_reasons(prof)
    prof["cheap_flag"] = bool(prof["preflight_reasons"])                      # extended cheap check, before the workflow
    return prof


CORRECTION_CURVES = {"DENC", "DRHO"}

# Reasons attached to every detection, before the workflow (pre-flight) and after the agent (validation layer).
REASONS = {
    "depth_shift": "marker picks below the bottom of the log: picks shifted in depth?",
    "unit": "log bottom disagrees with MAX_MD or non-standard step: depth stored in metres but read as feet?",
    "null_code": "null codes (e.g. -999.25) left in the data: header NULL does not match the data?",
    "flat_zone": "gamma ray constant over a long interval: tool failure / bad zone?",
    "curve_name": "curve names do not match their values, or a standard curve is missing/mismapped",
    "interval": "the chosen depth interval drops most of the log",
    "missing_data": "too little valid data in the interval",
    "agent_tool": "the agent produced no usable output (tool calls failed)",
}


def preflight_reasons(prof: dict) -> list:
    """Errors visible in the raw file before the workflow starts (no LLM)."""
    r = []
    if prof["picks_below_idx"] > C.MAX_PICKS_BELOW_FRAC:
        r.append("depth_shift")
    md = prof["md_ratio"]
    if np.isfinite(md) and not C.MD_RATIO_RANGE[0] <= md <= C.MD_RATIO_RANGE[1]:
        r.append("unit")
    if prof["n_sentinel"] > 0:
        r.append("null_code")
    if prof["gr_flat_ft"] > C.MAX_FLAT_RUN_FT:
        r.append("flat_zone")
    if prof["std_families"] == 0 or prof["name_value_mismatch"] > 0:
        r.append("curve_name")
    return r


def diagnose(checks: list) -> list:
    """Reasons for a blocked agent output, read from the failed checks of the validation layer."""
    r = []
    for c in checks:
        if c["status"] != "fail":
            continue
        name, detail = c["check"], c["detail"]
        if name == "depth_unit":
            r.append("unit")
        elif name == "marker_picks":
            r.append("depth_shift")
        elif name in ("curve_family", "schema"):
            r.append("curve_name")
        elif name == "depth_index":
            r.append("interval")
        elif name == "tool_calls":
            r.append("agent_tool")
        elif name == "missing_values":
            if "null-code" in detail:
                r.append("null_code")
            if "flat" in detail:
                r.append("flat_zone")
            if "valid on" in detail:
                r.append("missing_data")
    return sorted(set(r))


ANOMALY_FEATURES = ["md_ratio", "sentinel", "gr_flat", "picks_below", "pick_dev", "missing_families", "header_odd",
                    "name_mismatch"]


def anomaly_features(prof: dict) -> np.ndarray:
    md = prof["md_ratio"] if np.isfinite(prof["md_ratio"]) else 1.0
    return np.array([abs(np.log(max(md, 1e-3))), float(prof["n_sentinel"] > 0), prof["gr_flat_ft"], prof["picks_below_idx"],
                     prof["pick_dev_ft"], 3 - prof["std_families"], float(prof["hdr_placeholder"]) + float(prof["hdr_reversed"]),
                     float(prof.get("name_value_mismatch", 0))])


# smallest meaningful spread of each feature, so that a feature that is constant in most wells
# still gives a large score to the one well where it moves
ANOMALY_MIN_SCALE = np.array([0.05, 0.5, 10.0, 0.05, 500.0, 0.5, 0.5, 0.5])


def scores_from_features(F: np.ndarray) -> np.ndarray:
    """Oddness score for anomaly-aware sampling: sum over features of the robust z-score
    (distance above the median in MAD units, clipped to [0, 10])."""
    med = np.median(F, axis=0)
    mad = 1.4826 * np.median(np.abs(F - med), axis=0)
    z = (F - med) / np.maximum(mad, ANOMALY_MIN_SCALE)
    return np.clip(z, 0, 10).sum(axis=1)


def anomaly_scores(profiles) -> np.ndarray:
    return scores_from_features(np.array([anomaly_features(p) for p in profiles]))
