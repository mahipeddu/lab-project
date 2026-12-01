"""Write agentic_early_validation.ipynb (cells only; run it in Jupyter or with scripts/run_notebook.py)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md(r"""
# Early validation of an LLM-agent workflow via sampling

**What is evaluated: the workflow validation** (not the analysis model; GeoTS is a reference, not the baseline).
An LLM agent prepares every well of a well-log dataset with tools. Before the full run:

1. **pre-flight** (before the workflow begins): cheap checks on every raw file, no LLM, milliseconds per well; each flag
   comes with a reason;
2. **sample check**: the agent prepares a sample of wells, a validation layer checks each output as it is produced (8 check
   families, each failure with a reason), and the run **stops at the first failure**;
3. otherwise the full run goes on.

**Metrics** (sections 1-5): (1) **wells sampled vs chance of catching the error**, main metric; (2) **time wasted** on a faulty
run when the sample is small; (3) errors found **before the workflow begins**, with reasons; (4) are the **reasons** the true ones;
(5) **which errors are easy to miss**. Baselines: no validation (chance 0, whole run wasted), random sampling with a perfect check
(the theory curve `1 - C(N-K, n) / C(N, n)`), and checking every well.

**Errors** (planted in copies of the 44 Colorado wells): marker picks shifted by 3000 ft, metres read as feet, a null code in the
data that differs from the header, vendor curve names with a decoy curve, **curve names swapped** (gamma-ray data under the
density name and vice versa), a flat-lined gamma-ray zone, and **several error types at once**. Plus the agent's own errors on
clean files.

Everything is replayed from the stored episode logs (`results/episodes_<model>.jsonl`) and the analysis tables of
`scripts/analyze.py`; set `RUN_LIVE = True` to call the LLM again.
""")

code(r"""
%matplotlib inline
import json, os, warnings
import numpy as np, pandas as pd
from IPython.display import display, Markdown
warnings.filterwarnings("ignore")

from evagent import config as C, report
from evagent.experiment import (EpisodeStore, MIXED, episodes_frame, monte_carlo, reevaluate, run_protocol, pool, world_well,
                                clean_well, regional_reference, dataset_summary, demo_world, fixed_costs)
from evagent.faults import FAULTS
from evagent.validation import cheap_profile, validate_plan
from evagent.sampling import SAMPLERS
from evagent.tools import TOOL_NAMES

LOGS = sorted(p for p in C.RESULTS_DIR.glob("episodes_*.jsonl") if "_T0." not in p.name and "scripted" not in p.name)
MODEL_SPEC = os.environ.get("EVAGENT_MODEL", "transformers:Qwen/Qwen3-4B-Instruct-2507")
EPISODES = os.environ.get("EVAGENT_EPISODES", C.RESULTS_DIR / "episodes_Qwen3-4B-Instruct-2507.jsonl")
RUN_LIVE = False        # True: call the LLM in sections 6 and 8
REPS = 500              # Monte Carlo repetitions per setting (only used when the analysis CSVs are missing)
DESIGNS = (("random", 5), ("stratified", 5), ("anomaly", 5), ("mixed", 5), ("mixed", 10))

backend = None
if RUN_LIVE:
    from evagent.llm import make_backend
    backend = make_backend(MODEL_SPEC)
store = EpisodeStore(EPISODES)
records = reevaluate(store.load())        # re-score the stored agent outputs with the current validation layer (no LLM call)
ep = episodes_frame(records)
MODEL = ep.model.iloc[0]
OUT = C.RESULTS_DIR / C.model_tag(MODEL)


def mc(name, **kw):
    # analysis CSV from scripts/analyze.py if present, else compute (a few minutes)
    f = OUT / f"montecarlo_{name}.csv"
    if f.exists():
        return pd.read_csv(f)
    r, _ = monte_carlo(ep, reps=REPS, faults=FAULTS + [MIXED], **kw)
    return r


res_p = mc("planted", exclude_natural=True)
res_a = mc("all_errors", exclude_natural=False)
fine = mc("fine", exclude_natural=True, n_bad=(1, 2), placements=("random",), with_coverage=False,
          sizes=(1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 17, 20, 25, 30, 35))
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 200)
print(f"model: {MODEL}; {len(ep)} episodes ({ep.well_id.nunique()} wells x {ep.fault.nunique()} conditions); "
      f"one well takes {ep.wall_seconds.mean():.1f} s; episode logs: {[p.name for p in LOGS]}")
""")

md(r"""
## 1. Main metric: wells sampled vs chance of catching the error

Chance that the sample check stops a run whose output would be wrong, for each sampling strategy and number of wells sampled
(mean over the error types; the planted population leaves out wells where the agent already fails on clean data).
""")

code(r"""
fig = report.plot_catch_vs_samples(res_p, "random")
for K in (1, 2):
    print(f"{K} bad well(s) among {int(res_p.N.max())}")
    display(report.metric_by_n(res_p, K))
print("Per error type, 1 bad well, 5 wells sampled ('run wrong' = share of worlds where the agent's output is wrong):")
display(report.per_error_at(res_p, 5))
""")

code(r"""
fig = report.plot_detection(res_p, "random", faults=FAULTS + [MIXED])
""")

md(r"""
## 2. Time wasted when we take fewer samples

On a faulty run, the time spent is wasted: until the stop when the error is caught, the whole run when the sample misses it.
""")

code(r"""
fig = report.plot_time_wasted(res_p, "random")
display(report.metric_by_n(res_p, 1, "time_wasted_s"))
""")

md(r"""
### Live check with a stopwatch, and scenarios A-D

`scripts/run_live_protocol.py` runs one faulty world for real (9 of 44 wells with planted errors): every well without check (C)
vs a sample check with stop at the first failure (D). The replayed estimate from the stored per-well times is shown next to it.
""")

code(r"""
live_file = OUT / "live_protocol.json"
if live_file.exists():
    live = json.loads(live_file.read_text())
    display(pd.DataFrame(live["summary"]).set_index("run"))
    first_d = next(k for k in live["runs"] if k.startswith("D"))
    fig = report.plot_timeline(live["runs"]["C: no check"], live["runs"][first_d], f"{MODEL}, live: run every well vs {first_d[3:]}")
f = OUT / "table_protocol.csv"
fx_sum = pd.read_csv(f, index_col=[0, 1, 2]) if f.exists() else report.factorial_summary(
    report.protocol_factorial(store, MODEL, seeds=range(20), designs=DESIGNS))
print("Scenarios A-D, 20 random worlds (faulty = 20 % of wells with a random planted error):")
display(fx_sum)
""")

md(r"""
## 3. Errors found before the workflow begins, and their reasons

The pre-flight checks read the raw files only (no LLM): picks below the bottom of the log, log bottom vs the well-database
depth, null codes in the data, flat-lined gamma ray, curve names that do not match their values or missing standard curves.
""")

code(r"""
display(report.preflight_table(ep))
d = res_p[(res_p.placement == "random") & (res_p.n_bad == 1) & (res_p.n_wells == 5) & (res_p.fault != "none")]
gate = d[d.strategy == "mixed"].set_index("fault")[["p_caught_before_workflow", "detection_rate", "detection_rate_preflight",
                                                    "time_wasted_s", "time_wasted_preflight_s", "time_full_s"]]
gate.index = [report.LABEL[i] for i in gate.index]
gate.columns = ["caught before the workflow", "P(catch) sample only (mixed 5)", "P(catch) pre-flight + mixed 5",
                "time wasted s, sample only", "time wasted s, pre-flight + sample", "time wasted s, no validation"]
print("Sample check alone vs pre-flight gate + sample check (1 bad well):")
display(gate.round(2))
""")

md(r"""
## 4. After the agent: is the reason given the true reason?

Every blocked output comes with the failed checks. Their reasons are compared with the true causes of the error (what was
planted and what the agent did: wrong unit, null code left, wrong curve, shifted picks, flat zone, cropped interval).
""")

code(r"""
display(report.reason_table(ep))
""")

md(r"""
## 5. Which errors matter most: the easy-to-miss ones

For one bad well among the population: how often the error makes the agent's output wrong, whether it is visible before the
workflow, whether the validation layer sees it, and how many wells must be sampled for a 90 % chance of catching it.
""")

code(r"""
display(report.easy_to_miss(fine, ep))
print("Wells needed for a 90 % chance of catching 1 bad well ('never' = the check misses some outputs of this error):")
display(report.samples_needed(fine, 0.9, 1))
""")

md(r"""
## 6. The agent on one well, and over all episodes

Tools (each call is checked before it runs): `get_well_header`, `get_depth_summary`, `get_curve_summary`, `harmonize_well`,
`get_marker_picks`, `submit_well`. The agent chooses the depth unit, the null codes, the curve mapping and the interval.
""")

code(r"""
WELL, FAULT = "0504510170", "curve_swap" if (ep.fault == "curve_swap").any() else "unit_mix"
if RUN_LIVE:
    from evagent.agent import run_well_episode
    from evagent.experiment import evaluate
    res = run_well_episode(backend, world_well(WELL, FAULT), keep_transcript=True)
    rec = evaluate(res, world_well(WELL, FAULT))
else:
    rec = next(r for r in records if r["well_id"] == WELL and r["fault"] == FAULT)
print(f"{WELL} with error '{FAULT}'")
print("tool sequence:", " -> ".join(rec["tool_sequence"]))
print("agent arguments:", json.dumps(rec["params"]))
print("agent verdict:", rec["agent_verdict"], rec["submission"])
print("ground truth:", ("WRONG, true reasons " + str(rec["root_causes"])) if rec["output_wrong"] else "correct")
print("validation:", "BLOCKED, reasons given " + str(rec["diagnosed"]) if rec["blocked"] else "passed")
display(pd.DataFrame(rec["checks"])[["check", "category", "status", "blocking", "detail"]])
display(report.agent_table(ep).round(2).T)
""")

md(r"""
## 7. Model comparison

Every episode log in `results/` (one per model) on the main metric and on the agent's behaviour.
""")

code(r"""
if len(LOGS) < 2:
    print("only one model so far:", [p.name for p in LOGS])
else:
    comp, agent = {}, {}
    for p in LOGS:
        e = episodes_frame(reevaluate(EpisodeStore(p).load()))
        m = e.model.iloc[0]
        f = C.RESULTS_DIR / C.model_tag(m) / "montecarlo_planted.csv"
        r = pd.read_csv(f) if f.exists() else monte_carlo(e, reps=200, faults=FAULTS + [MIXED])[0]
        comp[m] = report.metric_by_n(r, 1).loc[["random", "anomaly", "mixed", "theory: random, perfect check"]]
        agent[m] = report.agent_table(e)[["agent output correct", "validation sensitivity", "agent self-report sensitivity",
                                          "LLM calls / well", "LLM s / well", "submitted"]].T
    print("Chance of catching the error vs wells sampled (1 bad well), per model:")
    display(pd.concat(comp))
    display(pd.concat(agent, axis=1).round(2))
""")

md(r"""
## 8. Planner agent: the LLM chooses the sample, the validation layer checks the plan

A rejected plan goes back to the planner with the failed checks (up to 3 attempts); the accepted plan drives the protocol.
""")

code(r"""
wells = list(pool())
faulty_world = demo_world()
plan_file = C.RESULTS_DIR / f"planner_{C.model_tag(MODEL)}.json"
check = lambda p: validate_plan(p, TOOL_NAMES, set(SAMPLERS), len(wells), 10)
if RUN_LIVE:
    from evagent.agent import run_planner
    cost = {"LLM calls": round(ep.n_llm_calls.mean(), 1), "seconds": round(ep.wall_seconds.mean(), 1)}
    out = run_planner(backend, dataset_summary(faulty_world, cost), budget_wells=10, validate=check)
    plan_file.write_text(json.dumps({k: v for k, v in out.items() if k != "transcript"}, indent=1))
if plan_file.exists():
    out = json.loads(plan_file.read_text())
    display(pd.DataFrame([{"attempt": i + 1, "accepted": a["accepted"], "strategy": a["plan"]["sampling_strategy"],
                           "size": a["plan"]["sample_size"], "per-well steps": " -> ".join(a["plan"]["per_well_steps"]),
                           "failed checks": "; ".join(c["detail"] for c in a["checks"] if c["status"] == "fail")}
                          for i, a in enumerate(out["attempts"])]))
else:
    print("no stored plan; run scripts/run_planner.py")
""")

md(r"""
## 9. Reproducibility (temperature 0.7, two seeds, 15 wells x 4 conditions)
""")

code(r"""
rep_file = C.RESULTS_DIR / f"episodes_{C.model_tag(MODEL)}_T0.7.jsonl"
if rep_file.exists():
    display(report.reproducibility_table(ep, episodes_frame(reevaluate(EpisodeStore(rep_file).load()))).round(2))
else:
    print("no repeated run stored for", MODEL)
""")

md(r"""
## 10. Findings

See `README.md` (section *Results*); every table and figure is in `results/<model>/` (`results.md` collects them).
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "agentic_early_validation.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(f"wrote {out}")
