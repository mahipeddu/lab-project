"""Checks of the deterministic core (no LLM). Run: python tests/test_core.py  (or pytest).

Two scripted "agents" bound what the LLM agent can do:
* perfect: fixes every fixable fault -> output must be correct and must pass validation;
  for the unfixable faults (depth_offset, bad_zone) the output is wrong and must be blocked.
* naive: trusts the header and the standard mnemonics -> every fault must give a wrong, blocked output.
On clean wells both must be correct and pass (no false alarm).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from evagent.data import FAULT_REASON, _num, compare_to_oracle, harmonize, oracle_map, root_causes  # noqa: E402
from evagent.experiment import clean_well, oracle, pool, regional_reference, world_well  # noqa: E402
from evagent.faults import ALIASES, FAULTS  # noqa: E402
from evagent.sampling import SAMPLERS, build_context, hyper_baseline  # noqa: E402
from evagent.tools import WellToolkit  # noqa: E402
from evagent.validation import anomaly_scores, cheap_profile, diagnose, validate_well  # noqa: E402

FIXABLE = {"unit_mix", "null_sentinel", "mnemonic_alias", "curve_swap"}


def perfect(w):
    cmap = oracle_map(clean_well(w.well_id))
    if w.fault == "mnemonic_alias":
        cmap = {f: (ALIASES[f][0] if cmap[f] else None) for f in cmap}
    if w.fault == "curve_swap":                               # the data of a sit under the name b, and vice versa
        sw = {a: b for a, b in w.fault_info["swapped"]} | {b: a for a, b in w.fault_info["swapped"]}
        cmap = {f: sw.get(m, m) for f, m in cmap.items()}
    unit = "m" if w.fault == "unit_mix" else "ft"
    return harmonize(w, unit, [-999.25, -9999.0], cmap)


def naive(w):
    std = {"GR": "GR_CLEAN", "RHOB": "RHOB_CLEAN", "NPHI": "NEUT_CLEAN"}
    cmap = {f: (m if m in w.curves else None) for f, m in std.items()}
    if cmap["GR"] is None:                                    # take the first gamma-ray-looking name, else the first curve
        cmap["GR"] = next((m for m in w.curves if "GR" in m), next(iter(w.curves)))
    nv = _num(w.header.get("NULL"))
    return harmonize(w, "ft", [nv] if nv is not None else [], cmap)


def run(agent):
    rows = []
    for wid in pool():
        for cond in ["none"] + FAULTS:
            w = world_well(wid, cond)
            h = agent(w)
            rep = validate_well(w, h, regional_ref=regional_reference())
            truth = compare_to_oracle(h, oracle(wid))
            rows.append((wid, cond, truth["output_wrong"], rep["blocked"], truth["errors"], rep["failed"],
                         root_causes(cond, h, oracle(wid), truth["errors"]), diagnose(rep["checks"])))
    return rows


def _rates(rows, cond):
    r = [x for x in rows if x[1] == cond]
    return np.mean([x[2] for x in r]), np.mean([x[3] for x in r]), r


def test_pool():
    assert len(pool()) == 44


def test_perfect_agent():
    rows = run(perfect)
    for cond in ["none"] + FAULTS:
        wrong, blocked, r = _rates(rows, cond)
        print(f"perfect {cond:15s} wrong={wrong:.2f} blocked={blocked:.2f}")
        if cond == "none" or cond in FIXABLE:
            assert wrong == 0, [x for x in r if x[2]][:3]
            assert blocked == 0, [x for x in r if x[3]][:3]
        else:
            assert wrong == 1, [x for x in r if not x[2]][:3]


def test_naive_agent():
    rows = run(naive)
    for cond in ["none"] + FAULTS:
        wrong, blocked, r = _rates(rows, cond)
        print(f"naive   {cond:15s} wrong={wrong:.2f} blocked={blocked:.2f}")
        if cond == "none":                                    # naive errors on clean wells must not be silent
            assert all(x[2] == x[3] for x in r), [x for x in r if x[2] != x[3]][:3]
        else:                                                 # the GR-name heuristic is right by luck in GR-only wells
            assert wrong >= 0.95, [x for x in r if not x[2]][:3]
    # validation sensitivity and reason accuracy on wrong outputs, reported per fault; the true reason must be found
    for cond in FAULTS:
        r = [x for x in rows if x[1] == cond and x[2]]
        caught = [x for x in r if x[3]]
        right = np.mean([FAULT_REASON[cond] in x[7] for x in caught]) if caught else float("nan")
        print(f"  validation catches {np.mean([x[3] for x in r]):.0%} of naive wrong outputs for {cond}; "
              f"reason right in {right:.0%} of the caught ones")
        assert all(FAULT_REASON[cond] in x[6] for x in r), [x for x in r if FAULT_REASON[cond] not in x[6]][:2]
        assert not caught or right >= 0.95, cond


def test_samplers():
    profs = [cheap_profile(clean_well(w), regional_reference()) for w in pool()]
    import pandas as pd
    ctx = build_context(pd.DataFrame(profs))
    score = anomaly_scores(profs)
    rng = np.random.default_rng(0)
    for name, fn in SAMPLERS.items():
        for n in (1, 3, 5, 10, 14):
            S = fn(rng, n, ctx, score)
            assert len(S) == n and len(set(S)) == n, (name, n, S)
    assert abs(hyper_baseline(31, 5, 10) - 0.88) < 0.01      # value quoted in the November update


def test_malformed_tool_calls():
    """Bad arguments from the model must come back as an error message, never crash the run
    (gpt-oss once sent a list as a curve name and stopped a 308-episode run)."""
    w = clean_well(pool()[0])
    tk = WellToolkit(w)
    bad = [
        ("harmonize_well", {"well_id": w.well_id, "depth_unit": "ft", "null_values": [-999.25],
                            "curve_map": {"GR": ["GR", "GR_CLEAN"], "RHOB": None, "NPHI": None}}),
        ("get_curve_summary", {"well_id": w.well_id, "mnemonic": ["GR"]}),
        ("get_curve_summary", {"well_id": w.well_id, "mnemonic": "NOT_A_CURVE"}),
        ("get_marker_picks", {"well_id": w.well_id}),            # before harmonize_well
        ("no_such_tool", {}),
        ("get_well_header", '{"well_id": broken json'),
    ]
    for name, args in bad:
        out = json.loads(tk.call(name, args))
        assert "error" in out, (name, args, out)
    assert tk.n_invalid == len(bad)
    assert all(not e["ok"] for e in tk.log)
    assert tk.harmonized is None and tk.submission is None


if __name__ == "__main__":
    test_pool()
    test_malformed_tool_calls()
    test_samplers()
    test_perfect_agent()
    test_naive_agent()
    print("all core checks passed")
