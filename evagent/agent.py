"""The LLM agents: a generic tool-calling loop, the per-well worker and the planner."""
from __future__ import annotations

import json
import time

from . import config as C
from .data import Well
from .tools import TOOL_NAMES, TOOL_SCHEMAS, WellToolkit

WORKER_SYSTEM = """You are a petrophysics data-preparation agent working on Colorado well logs.
Your task: turn ONE raw well into an analysis-ready well for a marker-propagation study, using the tools.

The analysis-ready well must have:
- depth in feet: call harmonize_well with the unit in which the depth index is STORED in the file; the tool converts.
- the curve families GR (gamma ray, API), RHOB (bulk density, g/cm3) and NPHI (neutron porosity, v/v); map a family to null if the well has no such curve.
- every null / missing-value code replaced by NaN: list all codes in null_values.
- the interval where the logs contain data: omit top_ft/bottom_ft to keep the interval where GR has data, or give them in feet.

Things that go wrong in real files:
- LAS header values (STRT, STOP, STEP, NULL, DEPTH_UNIT) can be placeholders, swapped (logs recorded bottom-up have a negative STEP) or wrong. MAX_MD_FT and MAX_TVD_FT come from the state well database and are in feet.
- The null code used in the data can differ from the header NULL. Look at minima and most frequent values.
- Curve names differ between service companies. Decide by unit and by values: typical medians are GR 30-200 API, RHOB 2.0-2.8 g/cm3, NPHI 0.0-0.5 v/v. Prefer a *_CLEAN curve over its raw twin.
- Tools and data can fail: long constant stretches, picks outside the logged interval.

Procedure: get_well_header -> get_depth_summary -> get_curve_summary for the candidate curves -> harmonize_well -> get_marker_picks -> submit_well.
Base every decision on tool outputs. If the harmonized summary or the picks reveal a mistake you can fix, call harmonize_well again.
Finish with submit_well: verdict "ok" if the well is trustworthy, otherwise "problem" with the issues you could not fix. Keep your messages short."""

NUDGE = "Continue the task with a tool call. When you are done, call submit_well."


def run_tool_loop(backend, messages: list, tools: list, call_tool, is_done, max_turns: int = C.MAX_AGENT_TURNS) -> dict:
    """ReAct-style loop. Returns usage counters and the termination reason."""
    st = {"n_llm_calls": 0, "n_tool_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "llm_seconds": 0.0,
          "termination": "max_turns", "n_nudges": 0, "n_format_repairs": 0}
    for _ in range(max_turns):
        resp = backend.chat(messages, tools)
        st["n_llm_calls"] += 1
        st["prompt_tokens"] += resp.prompt_tokens
        st["completion_tokens"] += resp.completion_tokens
        st["llm_seconds"] += resp.latency_s
        if not resp.tool_calls:
            messages.append({"role": "assistant", "content": resp.content})
            if st["n_nudges"] >= 1:
                st["termination"] = "no_tool_call"
                break
            st["n_nudges"] += 1
            messages.append({"role": "user", "content": NUDGE})
            continue
        st["n_format_repairs"] += sum(bool(tc.get("repaired")) for tc in resp.tool_calls)
        messages.append({"role": "assistant", "content": resp.content, "tool_calls": resp.tool_calls})
        for tc in resp.tool_calls:
            out = call_tool(tc["name"], tc["arguments"])
            st["n_tool_calls"] += 1
            messages.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["name"], "content": out})
        if is_done():
            st["termination"] = "submitted"
            break
    return st


def run_well_episode(backend, well: Well, plan_steps: list | None = None, keep_transcript: bool = False) -> dict:
    """One worker episode on one well. Returns decisions, usage and (optionally) the transcript."""
    kit = WellToolkit(well)
    user = f"Prepare well {well.well_id} for the marker-propagation study."
    if plan_steps:
        user += " Follow this plan: " + " -> ".join(plan_steps) + "."
    messages = [{"role": "system", "content": WORKER_SYSTEM}, {"role": "user", "content": user}]
    t0 = time.perf_counter()
    st = run_tool_loop(backend, messages, TOOL_SCHEMAS, kit.call, lambda: kit.submission is not None)
    h = kit.harmonized
    res = {
        "well_id": well.well_id, "fault": well.fault, "model": backend.name, "prompt_version": C.PROMPT_VERSION,
        **st, "wall_seconds": time.perf_counter() - t0, "n_invalid_calls": kit.n_invalid,
        "tool_sequence": [c["tool"] for c in kit.log], "tool_log": kit.log,
        "params": h.params if h is not None else None,
        "submission": kit.submission,
        "agent_verdict": (kit.submission or {}).get("verdict", "none"),
    }
    if keep_transcript:
        res["transcript"] = messages
    res["_harmonized"] = h                    # in-memory only (not serialised)
    return res


# ---------------------------------------------------------------------------- planner
PLANNER_SYSTEM = """You plan the early validation of an LLM-agent workflow on a well-log dataset.
A worker agent will prepare every well (inspect header and curves, harmonise units/nulls/mnemonics, read marker picks).
Each worker run costs LLM calls, so before the full run the worker is executed on a SAMPLE of wells and a validation layer checks its outputs; if any sampled well fails a blocking check, the full run is stopped.
Choose the sampling strategy and sample size so that likely problems show up in the sample while staying within the budget.
Strategies: random (uniform), stratified (proportional over geographic areas), systematic (evenly spaced along well depth), boundary (extremes of location and depth), anomaly (wells with the highest cheap oddness score), mixed (half anomaly, half random).
Also give the ordered list of worker tools each well must go through. Answer by calling submit_plan once."""

PLAN_TOOL = [{"type": "function", "function": {
    "name": "submit_plan",
    "description": "Submit the early-validation plan.",
    "parameters": {"type": "object", "properties": {
        "sampling_strategy": {"type": "string", "enum": ["random", "stratified", "systematic", "boundary", "anomaly", "mixed"]},
        "sample_size": {"type": "integer"},
        "per_well_steps": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"}},
        "required": ["sampling_strategy", "sample_size", "per_well_steps", "rationale"]}}}]


def run_planner(backend, dataset_summary: dict, budget_wells: int, validate=None, max_attempts: int = 3) -> dict:
    """Planner agent. If ``validate(plan) -> list of check dicts`` is given, a plan with a failed check is
    rejected and the failures are sent back to the planner, which may resubmit (plan repair)."""
    attempts, accepted = [], {}

    def call(name, args):
        if name != "submit_plan" or not isinstance(args, dict):
            return json.dumps({"error": "only submit_plan is available"})
        checks = validate(args) if validate else []
        failed = [c for c in checks if c["status"] == "fail"]
        attempts.append({"plan": dict(args), "checks": checks, "accepted": not failed})
        if failed:
            return json.dumps({"status": "rejected by the validation layer", "problems": [c["detail"] for c in failed],
                               "instruction": "fix the problems and call submit_plan again"})
        accepted.update(args)
        return json.dumps({"status": "plan accepted"})

    user = (f"Dataset profile (cheap statistics, no LLM):\n{json.dumps(dataset_summary, indent=1, default=str)}\n"
            f"Budget: at most {budget_wells} wells may be checked before the full run.\n"
            f"Worker tools: {sorted(TOOL_NAMES)}")
    messages = [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": user}]
    st = run_tool_loop(backend, messages, PLAN_TOOL, call,
                       lambda: bool(accepted) or len(attempts) >= max_attempts, max_turns=max_attempts + 2)
    return {"plan": accepted or (attempts[-1]["plan"] if attempts else {}), "accepted": bool(accepted),
            "attempts": attempts, **st, "transcript": messages}
