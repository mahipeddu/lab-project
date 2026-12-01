"""Episode log of a scripted, rule-based "agent" (no LLM), as a baseline for the LLM agents.

The naive script trusts the LAS header (unit FT, header NULL) and the standard
mnemonics; it is what a hard-coded pipeline would do. Token cost is set to 1
per well so that cost shares stay defined.

    python scripts/scripted_baseline.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evagent import config as C  # noqa: E402
from evagent.data import _num, harmonize  # noqa: E402
from evagent.experiment import EpisodeStore, evaluate, pool, world_well  # noqa: E402
from evagent.faults import ALL_CONDITIONS  # noqa: E402


def naive_episode(w):
    std = {"GR": "GR_CLEAN", "RHOB": "RHOB_CLEAN", "NPHI": "NEUT_CLEAN"}
    cmap = {f: (m if m in w.curves else None) for f, m in std.items()}
    cmap["GR"] = cmap["GR"] or ("GR" if "GR" in w.curves else next(iter(w.curves)))
    nv = _num(w.header.get("NULL"))
    try:
        h = harmonize(w, "ft", [nv] if nv is not None else [], cmap)
    except ValueError:
        h = None
    return {"well_id": w.well_id, "fault": w.fault, "model": "scripted-naive", "prompt_version": C.PROMPT_VERSION,
            "n_llm_calls": 0, "n_tool_calls": 1, "prompt_tokens": 1, "completion_tokens": 0, "llm_seconds": 0.0,
            "termination": "submitted", "n_nudges": 0, "n_format_repairs": 0, "wall_seconds": 0.0, "n_invalid_calls": 0,
            "tool_sequence": ["harmonize_well"], "tool_log": [], "params": h.params if h else None,
            "submission": {"verdict": "ok", "issues": []}, "agent_verdict": "ok", "_harmonized": h}


def main():
    store = EpisodeStore(C.RESULTS_DIR / "episodes_scripted-naive.jsonl")
    if store.path.exists():
        store.path.unlink()
    for cond in ALL_CONDITIONS:
        for wid in pool():
            w = world_well(wid, cond)
            rec = evaluate(naive_episode(w), w)
            rec["rep"] = 0
            store.append(rec)
    print(f"wrote {store.path}")


if __name__ == "__main__":
    main()
