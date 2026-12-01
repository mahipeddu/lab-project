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
# Early validation of an LLM-agent workflow via sampling, with a real agent

Follow-up to `Context/early_validation_agent_workflow_pilot_v2.ipynb`. The November update listed what was missing:
*no LLM agent in the experiment*, *the plan is only logged and does not drive the run*, *one fault type at a time on whole wells*.
This notebook closes those gaps.

| | pilot v2 | this notebook |
|---|---|---|
| agent | none (the Gemini plan was only logged) | an open-weight LLM calls tools to prepare **every well**; a planner LLM picks the sample |
| what is validated | marker picks against the header STOP | the agent's **output**, with the 8 check families of the brief |
| faults | +3000 ft depth shift, metres read as feet | + null code in the data, vendor mnemonics with a decoy curve, flat-lined GR zone |
| sampling | random, stratified, anomaly | + systematic (interval-based), boundary-focused, and mixed (half anomaly, half random) |
| ground truth | "the well carries the fault" | the agent's output compared with an **oracle** harmonisation |
| cost | seconds | LLM calls, tokens and GPU seconds per well |

The code is in the `evagent/` package; this notebook only calls it. By default everything below is replayed from the stored
episode log (`results/episodes_<model>.jsonl`, about a minute to run). Set `RUN_LIVE = True` to call the LLM again.
""")

md(r"""
## 0. Model and backend

The worker agent must call tools reliably over about 10 turns per well, on a 16 GB GPU (RTX 5080).

| model | size on GPU | why |
|---|---|---|
| **gpt-oss-20b** (OpenAI, Apache-2.0) | ~13 GB (native MXFP4, 21 B MoE, 3.6 B active) | trained for function calling, adjustable reasoning effort, fits with a 16k context. **Recommended.** |
| Qwen3.5-9B or Qwen3-14B (4-bit) | 6-10 GB | second model for a model comparison |
| Qwen3-4B-Instruct-2507 (BF16) | 8 GB | runs in-process with `transformers`, no server; **the model of the stored results** |

gpt-oss-20b: run `bash scripts/setup_gpt_oss.sh` (Ollama in user space), then
`python scripts/run_episodes.py --backend "openai:http://localhost:11434/v1|gpt-oss:20b" --reasoning-effort low`
and point `EPISODES` below at the new log. Any OpenAI-compatible server works (Ollama, llama.cpp `llama-server`, vLLM).
""")

code(r"""
%matplotlib inline
import json, os, warnings
import numpy as np, pandas as pd
from IPython.display import display, Markdown
warnings.filterwarnings("ignore")

from evagent import config as C, report
from evagent.experiment import (EpisodeStore, episodes_frame, monte_carlo, reevaluate, rebuild_harmonized, run_protocol,
                                pool, world_well, clean_well, regional_reference, dataset_summary, demo_world)
from evagent.validation import cheap_profile, validate_plan, validate_well
from evagent.sampling import SAMPLERS
from evagent.tools import TOOL_NAMES

MODEL_SPEC = os.environ.get("EVAGENT_MODEL", "transformers:Qwen/Qwen3-4B-Instruct-2507")
# MODEL_SPEC = "openai:http://localhost:11434/v1|gpt-oss:20b"     # recommended, after scripts/setup_gpt_oss.sh
EPISODES = os.environ.get("EVAGENT_EPISODES", C.RESULTS_DIR / "episodes_Qwen3-4B-Instruct-2507.jsonl")
RUN_LIVE = False        # True: call the LLM in sections 2 and 7
REPS = 500              # Monte Carlo repetitions per setting (the brief asks for at least 10)

backend = None
if RUN_LIVE:
    from evagent.llm import make_backend
    backend = make_backend(MODEL_SPEC)
store = EpisodeStore(EPISODES)
records = reevaluate(store.load())        # re-score the stored agent outputs with the current validation layer (no LLM call)
ep = episodes_frame(records)
MODEL = ep.model.iloc[0]
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 200)
print(f"{len(ep)} stored episodes of {MODEL}: {ep.well_id.nunique()} wells x {ep.fault.nunique()} conditions")
""")

md(r"""
## 1. Data: 44 wells, and what is odd in their files before any fault is planted

The pool is every Colorado well with metadata and at least 3 marker picks: 44 wells (the pilot used 31 of 37 test wells).
The **cheap profile** needs no LLM and takes milliseconds per well (hypothesis H4). It shows the real header quirks the
agent has to handle: placeholders, logs recorded bottom-up, header steps that do not match the data, several null codes.
""")

code(r"""
prof = pd.DataFrame([cheap_profile(clean_well(w), regional_reference()) for w in pool()])
quirks = pd.Series({
    "wells in the pool": len(prof),
    "STRT is the placeholder 'START DEPTH'": int(prof.hdr_placeholder.sum()),
    "bottom-up log (negative STEP)": int(prof.hdr_reversed.sum()),
    "header STEP differs from the 0.5 ft data step": int((prof.hdr_step.fillna(0).abs() != 0.5).sum()),
    "distinct header NULL codes": prof.hdr_null.str.replace(r"0+$", "", regex=True).nunique(),
    "flagged by the pilot check (picks below header STOP)": int(prof.cheap_flag_pilot.sum()),
    "flagged by the extended cheap check (data index)": int(prof.cheap_flag.sum()),
})
display(quirks.to_frame("count"))

cond_flags = pd.DataFrame({c: [cheap_profile(world_well(w, c), regional_reference())[k] for w in pool()]
                           for c in ["none", "depth_offset", "unit_mix", "null_sentinel", "mnemonic_alias", "bad_zone"]
                           for k in ["cheap_flag"]}).mean().to_frame("share of wells flagged by the cheap check (no LLM)")
display(cond_flags.round(2))
""")

md(r"""
The pilot's rule compared picks with the **header STOP** and flagged 8 clean wells (mostly bottom-up logs whose STOP is the top),
which then had to be dropped. Comparing with the **depth index** flags no clean well and still sees most planted faults.
So cheap checks on every well are worth running (H4). But they look at the *file*, not at what the *agent did with it*:
a flagged file may be handled correctly by the agent, and an agent can break a clean file. That is what the sample-based
validation below measures.

## 2. The worker agent on one well

Tools (all calls are checked by the validation layer before they run; an invalid call returns an error to the agent):
`get_well_header`, `get_depth_summary`, `get_curve_summary`, `harmonize_well`, `get_marker_picks`, `submit_well`.
The agent chooses the depth unit, the null codes, the curve mapping (GR, RHOB, NPHI) and the interval; `harmonize_well`
does the arithmetic. Its arguments are stored, so every agent output can be rebuilt without calling the LLM again.
""")

code(r"""
WELL, FAULT = "0504510170", "unit_mix"          # metres stored in the file, header still says FT
if RUN_LIVE:
    from evagent.agent import run_well_episode
    from evagent.experiment import evaluate
    res = run_well_episode(backend, world_well(WELL, FAULT), keep_transcript=True)
    rec = evaluate(res, world_well(WELL, FAULT))
    for m in res["transcript"][2:]:
        if m["role"] == "assistant":
            print("AGENT:", (m.get("content") or "")[:300], [(c["name"], c["arguments"]) for c in m.get("tool_calls") or []])
        elif m["role"] == "tool":
            print("  TOOL ->", m["content"][:300])
else:
    rec = next(r for r in records if r["well_id"] == WELL and r["fault"] == FAULT)
print("tool sequence:", " -> ".join(rec["tool_sequence"]))
print("agent arguments:", json.dumps(rec["params"]))
print("agent verdict:", rec["agent_verdict"], rec["submission"])
print(f"cost: {rec['n_llm_calls']} LLM calls, {rec['prompt_tokens']} prompt + {rec['completion_tokens']} completion tokens, {rec['llm_seconds']:.1f} s")
print("ground truth (vs oracle):", "WRONG " + str(rec["truth_errors"]) if rec["output_wrong"] else "correct")
""")

md(r"""
## 3. The validation layer on that well

Eight check families, one per bullet of the brief. `fail` + `blocking` stops the run when the well is in the sample.
""")

code(r"""
chk = pd.DataFrame(rec["checks"])[["check", "category", "status", "blocking", "detail"]]
display(chk)
print("blocked:", rec["blocked"])
""")

md(r"""
## 4. The agent over all episodes (44 wells x 6 conditions)

*Validation sensitivity* = share of wrong agent outputs that the validation layer blocks; *false positive* = share of
correct outputs it blocks. The agent's own `submit_well` verdict is a second detector ("self-report").
""")

code(r"""
t = report.agent_table(ep)
display(t.round(2).T)
display(report.error_breakdown(ep))
""")

md(r"""
## 5. Sampling: does checking the agent on a few wells stop a faulty full run?

Worker episodes are independent per well, so each simulated world is assembled from the stored episodes: K wells carry a
planted fault (placed anywhere, or all in one area), the others are clean. A sample is drawn with each strategy and
size; the run stops if the validation layer blocks any sampled well. **Detection rate = P(stop | the full run would deliver
at least one wrong well)**. If the agent fixes a planted fault, that world is not faulty (the panel title then shows how
often the run is actually wrong).

First the "planted" population: wells where the agent already fails on clean data are left out, so only planted faults are
measured (as in pilot v2). The dashed line is the theory curve for random sampling with a perfect check.
""")

code(r"""
res_p, pop_p = monte_carlo(ep, reps=REPS, exclude_natural=True)
print(f"population: {len(pop_p)} wells (left out: {sorted(set(pool()) - set(pop_p))})")
fig = report.plot_detection(res_p, "random")
for K in (1, 2, 5):
    print(f"\nP(stop | run wrong), {K} planted bad well(s) placed anywhere")
    display(report.summary_table(res_p, K))
""")

code(r"""
fig = report.plot_detection(res_p, "one_area")
print("P(stop | run wrong), 5 planted bad wells all in one area")
display(report.summary_table(res_p, 5, "one_area"))
""")

md(r"""
Now the whole pool, including the agent's own errors on clean data. On worlds without planted faults, a stop is either a
**false alarm** (caused by a correct output) or a **catch of a real agent error**.
""")

code(r"""
res_a, pop_a = monte_carlo(ep, reps=REPS, exclude_natural=False)
print("false alarms (stop caused by a correct output):")
display(report.false_alarm_table(res_a))
print("P(stop caused by a real agent error), no planted fault:")
display(report.false_alarm_table(res_a, "p_catch_agent_error"))
fig = report.plot_tradeoff(res_p, n_bad=2)
""")

md(r"""
## 6. End-to-end protocol: scenarios A-D with the real agent

As in the first notebook (A: no check, clean; B: check, clean; C: no check, faulty; D: check, faulty), but now the agent
prepares every well, the faulty world has 20 % of the wells with a random planted fault, the check runs on a stratified sample of
5 wells, and the downstream step is the GP marker propagation on 9 held-out wells. Averages over 20 random worlds.
Costs are the measured LLM costs of the stored episodes.
""")

code(r"""
fx = report.protocol_factorial(store, MODEL, seeds=range(20))
display(report.factorial_summary(fx))
""")

md(r"""
## 7. Planner agent: the LLM chooses the sample, the validation layer checks the plan

The planner sees only the cheap dataset summary and a budget. Its plan (strategy, sample size, per-well tool order) is
validated (known tools, required order, data inspected before harmonisation, strategy and size within budget). A rejected
plan goes back to the planner with the failed checks, and it may resubmit (up to 3 attempts). The accepted plan then
**drives** the protocol. In replay mode the stored plan is used and worker episodes come from the log; in live mode the
per-well steps are also passed to the worker.
""")

code(r"""
wells = list(pool())
faulty_world = demo_world()                      # 9 of 44 wells carry one of the five planted faults
print("planted:", {w: f for w, f in faulty_world.items() if f != "none"})
cost = {"LLM calls": round(ep.n_llm_calls.mean(), 1), "tokens": int(ep.total_tokens.mean()), "seconds": round(ep.llm_seconds.mean(), 1)}
summary = dataset_summary(faulty_world, cost)
plan_file = C.RESULTS_DIR / f"planner_{MODEL}.json"
check = lambda p: validate_plan(p, TOOL_NAMES, set(SAMPLERS), len(wells), 10)
if RUN_LIVE:
    from evagent.agent import run_planner
    out = run_planner(backend, summary, budget_wells=10, validate=check)
    plan_file.write_text(json.dumps({k: v for k, v in out.items() if k != "transcript"}, indent=1))
out = json.loads(plan_file.read_text())
display(pd.DataFrame([{"attempt": i + 1, "accepted": a["accepted"], "strategy": a["plan"]["sampling_strategy"],
                       "size": a["plan"]["sample_size"], "per-well steps": " -> ".join(a["plan"]["per_well_steps"]),
                       "failed checks": "; ".join(c["detail"] for c in a["checks"] if c["status"] == "fail")}
                      for i, a in enumerate(out["attempts"])]))
plan = out["plan"]
print("rationale:", plan.get("rationale"))
print(f"planner cost: {out['n_llm_calls']} LLM calls, {out['prompt_tokens'] + out['completion_tokens']} tokens")
r = run_protocol(faulty_world, strategy=plan["sampling_strategy"], n=int(plan["sample_size"]), validate_first=True,
                 store=store, model_name=MODEL, plan=plan, backend=backend,
                 index={store.key(x): x for x in records})
print("gate:", r["gate"])
print("cost of the check:", r["sample_cost"], "| full run would cost", int(ep[ep.fault == 'none'].total_tokens.sum()), "tokens")
""")

md(r"""
## 8. Reproducibility: the same episodes with sampling (temperature 0.7, two seeds)

15 wells x 4 conditions were run again with temperature 0.7 and compared with the greedy run above. Agreement on the gate
decision matters most: if it changes from run to run, a single validation pass cannot be trusted.
""")

code(r"""
rep_file = C.RESULTS_DIR / f"episodes_{MODEL}_T0.7.jsonl"
if rep_file.exists():
    ep_rep = episodes_frame(reevaluate(EpisodeStore(rep_file).load()))
    display(report.reproducibility_table(ep, ep_rep).round(2))
else:
    print("no repeated run stored; create it with scripts/run_episodes.py --temperature 0.7 --rep 1 --out", rep_file)
""")

md(r"""
## 9. Findings (stored run, Qwen3-4B-Instruct-2507)

1. **The agent cannot be trusted to judge itself.** Its own `submit_well` verdict flags 0-9 % of its wrong outputs. The
   validation layer blocks 100 % of them (68 % for the +3000 ft pick shift), with no false positive on a correct output.
2. **A 4 B agent fixes some faults and silently fails others.** It maps vendor mnemonics (98 % correct) and usually
   handles the null code (91 %), but never notices metres read as feet (0 %), and it makes a real error on one untouched
   file (density mapped to the density correction `DENC`). Only the output check reveals this.
3. **Sampling strategy.** Random, stratified and systematic sampling follow the theory curve. Boundary-focused sampling is
   worse than random. Anomaly-aware sampling catches almost every error that is *visible in the file* with 3-5 wells, but
   never samples the well where the agent fails on a normal-looking file. **Mixed** (half anomaly, half random) keeps most of
   the anomaly gain from 5 wells on and still catches agent errors on normal files (it is weak with 3 wells).
4. **H1 (areas):** stratified sampling helps a little only when the bad wells sit in one area. **H3 (rare errors):** one bad
   well among 44 is caught by random sampling with probability about n/44. **H4 (cheap checks):** the cheap check on every
   well flags no clean well and 70-100 % of the planted file faults. It cannot see agent errors.
5. **Protocol A-D.** With 20 % faulty wells and a stratified sample of 5, the check stops 60 % of the faulty runs. That
   halves the LLM cost and cuts the wrong wells delivered from 6.0 to 2.4 per run. The GP error barely moves
   (about 1,500 ft either way), so "wrong wells delivered" is the outcome to report.
6. **Plans need checking too.** The planner's first plan read picks before harmonising, and its "fix" dropped every
   inspection step. Plan validation with feedback reached a sound plan on the third attempt.
7. **Validate under the decoding settings of the full run.** With temperature 0.7 the agent takes the `DRHO` decoy in
   40 % of alias episodes (0 % greedy). Gate decisions agree in 87 % of repeats.

Every number is in `results/Qwen3-4B-Instruct-2507/` (CSV + PNG), produced by `python scripts/analyze.py`.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "agentic_early_validation.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(f"wrote {out}")
