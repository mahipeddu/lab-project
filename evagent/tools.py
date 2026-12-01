"""Tools exposed to the worker agent for one well.

Tool outputs are factual (statistics, values), never verdicts: judging the
data is the agent's job, and checking the agent is the validation layer's job.
Every call goes through :func:`validation.check_tool_args` first; invalid
calls return an error message to the agent and are counted.
"""
from __future__ import annotations

import inspect
import json
import time

import numpy as np

from . import config as C
from .data import Harmonized, Well, _r, harmonize, summarize_harmonized
from .validation import check_tool_args

_fam_props = {f: {"type": ["string", "null"], "description": f"mnemonic for {s['desc']} ({s['unit']}) or null"}
              for f, s in C.FAMILIES.items()}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_well_header",
        "description": "LAS header of the well (STRT/STOP/STEP/NULL as written in the file, may be wrong), "
                       "reference depths from the well database (MAX_MD_FT, MAX_TVD_FT, always in feet) and the curve list with units and coverage.",
        "parameters": {"type": "object", "properties": {"well_id": {"type": "string"}}, "required": ["well_id"]}}},
    {"type": "function", "function": {
        "name": "get_depth_summary",
        "description": "Summary of the depth index stored in the file: first/last value, number of samples, sampling step, ordering.",
        "parameters": {"type": "object", "properties": {"well_id": {"type": "string"}}, "required": ["well_id"]}}},
    {"type": "function", "function": {
        "name": "get_curve_summary",
        "description": "Statistics of one curve: missing count, min/percentiles/max, the most frequent values, first/last depth with data.",
        "parameters": {"type": "object", "properties": {"well_id": {"type": "string"}, "mnemonic": {"type": "string"}},
                       "required": ["well_id", "mnemonic"]}}},
    {"type": "function", "function": {
        "name": "harmonize_well",
        "description": "Build the analysis-ready well: converts the depth index to feet, replaces every null code by NaN, "
                       "maps curves to the families GR/RHOB/NPHI and crops to [top_ft, bottom_ft] (feet, after conversion; "
                       "omit both to keep the interval where GR has data). Returns a summary of the result. Can be called again to correct.",
        "parameters": {"type": "object", "properties": {
            "well_id": {"type": "string"},
            "depth_unit": {"type": "string", "enum": ["ft", "m"], "description": "unit of the depth index AS STORED in the file"},
            "null_values": {"type": "array", "items": {"type": "number"}, "description": "every code that means 'missing'"},
            "curve_map": {"type": "object", "properties": _fam_props, "required": list(C.FAMILIES)},
            "top_ft": {"type": "number"}, "bottom_ft": {"type": "number"}},
            "required": ["well_id", "depth_unit", "null_values", "curve_map"]}}},
    {"type": "function", "function": {
        "name": "get_marker_picks",
        "description": "Marker picks (formation tops) of the harmonised well in feet, and where each sits relative to the harmonised interval. Call harmonize_well first.",
        "parameters": {"type": "object", "properties": {"well_id": {"type": "string"}}, "required": ["well_id"]}}},
    {"type": "function", "function": {
        "name": "submit_well",
        "description": "Finish the task. verdict 'ok' if the harmonised well is trustworthy, 'problem' if an issue remains that you could not fix.",
        "parameters": {"type": "object", "properties": {
            "well_id": {"type": "string"}, "verdict": {"type": "string", "enum": ["ok", "problem"]},
            "issues": {"type": "array", "items": {"type": "string"}}}, "required": ["well_id", "verdict", "issues"]}}},
]
TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMAS}


class WellToolkit:
    def __init__(self, well: Well):
        self.well = well
        self.harmonized: Harmonized | None = None
        self.submission: dict | None = None
        self.log: list = []
        self.n_invalid = 0

    # ---------------------------------------------------------------- dispatch
    def call(self, name: str, args) -> str:
        t0 = time.perf_counter()
        if isinstance(args, str):
            errs = [f"arguments are not valid JSON: {args[:200]}"]
        else:
            try:
                errs = check_tool_args(name, args, self.well, TOOL_NAMES)
            except Exception as e:                                   # malformed arguments must never crash the run
                errs = [f"arguments could not be checked ({type(e).__name__}: {e})"]
        if errs:
            self.n_invalid += 1
            out = {"error": "invalid call", "problems": errs}
        else:
            fn = getattr(self, name)
            accepted = set(inspect.signature(fn).parameters)
            try:
                out = fn(**{k: v for k, v in args.items() if k in accepted})
            except Exception as e:                                   # a tool error is reported to the agent, never fatal
                self.n_invalid += 1
                out = {"error": f"{type(e).__name__}: {e}"}
        self.log.append({"tool": name, "args": args, "ok": "error" not in out, "ms": round(1000 * (time.perf_counter() - t0), 2)})
        return json.dumps(out, default=_json_default)

    # ---------------------------------------------------------------- tools
    def get_well_header(self):
        w = self.well
        curves = [{"mnemonic": m, "unit": w.units.get(m, ""), "valid_share": round(float(np.isfinite(v).mean()), 3)}
                  for m, v in w.curves.items()]
        hdr = {k: w.header.get(k) for k in ("WELL", "UWI", "API", "FIELD", "DEPTH_UNIT", "STRT", "STOP", "STEP", "NULL",
                                            "MAX_MD_FT", "MAX_TVD_FT", "GROUND_ELEV_FT")}
        return {"header": hdr, "curves": curves, "n_marker_picks": len(w.tops)}

    def get_depth_summary(self):
        d = self.well.depth
        st = np.diff(d)
        return {"first": _r(d[0]), "last": _r(d[-1]), "min": _r(d.min()), "max": _r(d.max()), "n_samples": int(len(d)),
                "step_median": _r(np.median(st)), "step_min": _r(st.min()), "step_max": _r(st.max()),
                "strictly_increasing": bool((st > 0).all()), "label_in_header": self.well.header.get("DEPTH_UNIT")}

    def get_curve_summary(self, mnemonic: str):
        v = self.well.curves[mnemonic]
        d = self.well.depth
        fin = np.isfinite(v)
        x = v[fin]
        vals, counts = np.unique(np.round(x, 4), return_counts=True) if len(x) else (np.array([]), np.array([]))
        top = np.argsort(-counts)[:3]
        out = {"mnemonic": mnemonic, "unit": self.well.units.get(mnemonic, ""), "n_samples": int(len(v)),
               "n_nan": int((~fin).sum())}
        if len(x):
            out.update({"min": _r(x.min()), "p01": _r(np.percentile(x, 1)), "p50": _r(np.median(x)),
                        "p99": _r(np.percentile(x, 99)), "max": _r(x.max()),
                        "most_frequent": [{"value": _r(vals[i]), "count": int(counts[i])} for i in top],
                        "first_depth_with_data": _r(d[fin][0]), "last_depth_with_data": _r(d[fin][-1])})
        return out

    def harmonize_well(self, depth_unit, null_values, curve_map, top_ft=None, bottom_ft=None):
        cmap = {f: (curve_map.get(f) or None) for f in C.FAMILIES}
        self.harmonized = harmonize(self.well, depth_unit, null_values, cmap, top_ft, bottom_ft)
        return {"status": "harmonized", **summarize_harmonized(self.harmonized)}

    def get_marker_picks(self):
        h = self.harmonized
        if h is None:
            raise ValueError("call harmonize_well first")
        picks = []
        for m, dft in sorted(h.picks, key=lambda t: t[1]):
            pos = "below_bottom" if dft > h.bottom_ft + C.DEPTH_TOL_FT else ("above_top" if dft < h.top_ft - C.DEPTH_TOL_FT else "inside")
            picks.append({"marker_id": m, "depth_ft": _r(dft, 1), "position": pos})
        n_in = sum(p["position"] == "inside" for p in picks)
        return {"interval_ft": [round(h.top_ft, 1), round(h.bottom_ft, 1)], "n_picks": len(picks), "n_inside": n_in, "picks": picks}

    def submit_well(self, verdict, issues=None):
        self.submission = {"verdict": verdict, "issues": list(issues or [])}
        return {"status": "submitted"}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
