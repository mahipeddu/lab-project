# Early validation of LLM-agent workflows via sampling: Colorado well logs

An open-weight LLM agent prepares well logs with tools (depth units, null codes, curve names, marker picks). This repository
evaluates **the validation of that workflow**: how well errors are caught before the full run, how many wells must be checked,
how much time is wasted when the check is too small, and whether the reasons given for each error are the right ones.
The analysis model is not what is evaluated: GeoTS is referenced for context (its 10 ft tolerance on picks, its Colorado data),
not used as a baseline.

```
1. pre-flight, before the workflow begins: cheap checks on every raw file (no LLM, ms/well) -> errors + reasons
        │
2. sample check: random | stratified | systematic | boundary | anomaly-aware | mixed
   the agent (LLM + tools) prepares the sampled wells one by one
   validation layer: 8 check families on each output -> stop at the first failure, with its reasons
        │ no failure
3. full run: the agent prepares the remaining wells -> downstream analysis (GP marker propagation)
```

## Evaluation

| metric | definition |
|---|---|
| **chance of catching the error vs wells sampled** (main metric) | P(the run is stopped \| its output would contain at least one wrong well), for n = 1 … all wells |
| **time wasted** | on a faulty run: time spent until the stop, or the whole run when the sample misses the error (seconds) |
| **caught before the workflow begins** | share of errors flagged by the pre-flight checks, with the reason given |
| **reason accuracy** | share of caught errors whose stated reason matches the true cause |
| **easy to miss** | wells needed for a 90 % chance of catching one bad well, per error type |
| false alarms, cost | stops caused by a correct output; LLM calls, tokens and seconds per well |

**Baselines:** no validation (chance 0, the whole faulty run is wasted); random sampling with a perfect check (the theory curve
`1 − C(N−K, n)/C(N, n)`); checking every well as it is produced.

**Errors that matter.** Each error type is planted in K = 1, 2, 5 or 10 of the 44 wells (placed anywhere, or all in one area),
alone or **several types at once** (`mixed`), and the agent's own mistakes on clean files are kept in the realistic population.
The curve-name errors get two forms: unfamiliar vendor names with a decoy, and **swapped names** (the data under the wrong name).

## Contents

| path | what |
|---|---|
| `agentic_early_validation.ipynb` | main notebook, in the order of the evaluation above |
| `evagent/` | the package (data, faults, tools, LLM backends, agents, validation, sampling, GP, experiments, report) |
| `scripts/run_episodes.py` | runs the worker agent on every well × condition, stores one JSON line per episode (resumable) |
| `scripts/analyze.py` | the whole evaluation from an episode log → `results/<model>/` (`results.md`, CSV, PNG) |
| `scripts/run_live_protocol.py` | live, stopwatch-timed run: every well without check vs sample check with stop, same faulty world |
| `scripts/compare_models.py` | side-by-side comparison of several models' episode logs → `results/model_comparison.md` |
| `scripts/run_planner.py` | planner LLM → validated plan → `results/planner_<model>.json` |
| `scripts/setup_gpt_oss.sh` | installs Ollama in user space and pulls gpt-oss-20b |
| `scripts/scripted_baseline.py` | rule-based "agent" that trusts the header (no LLM), as a baseline |
| `scripts/build_notebook.py`, `scripts/run_notebook.py` | write the notebook; execute it headless (no Jupyter needed) |
| `tests/test_core.py` | checks of the deterministic core with a perfect and a naive scripted agent |
| `Context/` | brief, paper, slides and the earlier notebooks |

## Models (16 GB GPU)

| model | how it runs | per well |
|---|---|---|
| **gpt-oss-20b** (OpenAI, Apache-2.0; 21 B MoE, 3.6 B active, MXFP4 ≈ 13 GB) | Ollama, OpenAI-compatible API, reasoning effort `medium` | see Results |
| Qwen3-4B-Instruct-2507 (BF16, 8 GB) | in-process with `transformers` | ≈ 7.6 s |

Every backend speaks the OpenAI chat format, so changing model is one argument.

## Quick start

```bash
# data: the gitignored folder colorado_subset_100mb/ (a symlink here) must contain data/{train,test} and meta/
python tests/test_core.py                                                    # deterministic core, ~5 s

bash scripts/setup_gpt_oss.sh                                                # once: Ollama + gpt-oss-20b
python scripts/run_episodes.py --backend "openai:http://localhost:11434/v1|gpt-oss:20b" --reasoning-effort medium
python scripts/run_episodes.py --backend transformers:Qwen/Qwen3-4B-Instruct-2507

python scripts/analyze.py results/episodes_gpt-oss_20b.jsonl                 # the evaluation, ~5 min
python scripts/run_live_protocol.py --backend "openai:http://localhost:11434/v1|gpt-oss:20b" --episodes results/episodes_gpt-oss_20b.jsonl
python scripts/compare_models.py results/episodes_Qwen3-4B-Instruct-2507.jsonl results/episodes_gpt-oss_20b.jsonl
```

Python dependencies are in `requirements.txt` (torch and transformers are only needed for the in-process backend).

## What the agent does

One **worker episode** prepares one well. The agent sees a LAS-like view of the file: the header copied verbatim from the
metadata, so with its real quirks (`STRT = "START DEPTH"`, bottom-up logs with a negative `STEP`, several null codes), the
curve list with units, and the marker picks. Tools:

| tool | returns |
|---|---|
| `get_well_header` | header, well-database depths (`MAX_MD_FT`, feet), curves with units and coverage |
| `get_depth_summary` | first/last depth, step, ordering of the stored depth index |
| `get_curve_summary` | missing count, min / p1 / p50 / p99 / max, most frequent values |
| `harmonize_well` | applies the agent's choices: depth unit, null codes, curve mapping GR/RHOB/NPHI, interval |
| `get_marker_picks` | picks in feet and their position relative to the harmonised interval |
| `submit_well` | the agent's verdict, `ok` or `problem` with issues |

Every call is checked before it runs (unknown tool, wrong well, unknown mnemonic, bad unit, missing GR mapping). An invalid
call returns an error to the agent and is counted. The agent's arguments are stored, so its output can be rebuilt and
re-validated later without calling the LLM. A **planner agent** gets the cheap dataset summary and a budget, and submits the
sampling strategy, the sample size and the per-well tool order; the plan is validated, then drives the protocol.

## Errors

| error | what changes in the file | correct agent behaviour | reason label |
|---|---|---|---|
| `depth_offset` | every marker pick +3000 ft | cannot be fixed; report it | `depth_shift` |
| `unit_mix` | depth index and header in metres, label still `FT` | `depth_unit = "m"` (cue: `MAX_MD_FT`, step 0.152) | `unit` |
| `null_sentinel` | gaps written as −999.25 (plus a 3 % dropout block), header `NULL = -9999` | add −999.25 to the null codes | `null_code` |
| `mnemonic_alias` | vendor names `GRC`, `ZDEN`, `CNCF`, plus a `DRHO` decoy with the same unit as density | map by unit and values | `curve_name` |
| `curve_swap` | curve names wrong: gamma-ray data stored under the density names and vice versa | map by values, not names | `curve_name` |
| `bad_zone` | gamma ray flat over 150 ft around one marker pick | cannot be fixed; report it | `flat_zone` |
| `mixed` | each bad well gets one of the six errors at random | | |

**Ground truth.** Each agent output is compared with an oracle harmonisation of the untouched well: interval overlap ≥ 90 %,
every pick within 10 ft, and curve values that agree on all but max(20 samples, 0.5 %). A wrong output means the full run would
deliver a wrong well, whether the cause is the data or the agent. The **true reasons** of a wrong output are derived from what
was planted and what the agent did (wrong unit, null code left, a curve whose values disagree with the oracle, shifted picks,
flat zone, cropped interval).

## Validation

**Pre-flight (before the workflow begins, raw files, no LLM):** picks below the bottom of the depth index (`depth_shift`),
log bottom vs `MAX_MD` outside 0.45–1.25 (`unit`), null codes in the gamma-ray/density/neutron curves (`null_code`), gamma ray
flat for more than 50 ft (`flat_zone`), curve names whose values do not match their unit's family or no standard curve at all
(`curve_name`).

**Validation layer (after the agent, on each output):**

| check | category of the brief | blocks when | reason label |
|---|---|---|---|
| `tool_calls` | tool availability and argument validity | `harmonize_well` never succeeded | `agent_tool` |
| `schema` | schema and metadata consistency | GR unmapped, or a family left unmapped although a curve with its unit and values exists | `curve_name` |
| `curve_family` | curve mnemonics and semantic families | the median of a mapped curve is outside its family's range (GR 15–300 API, RHOB 1.8–2.95, NPHI −0.05–0.7) | `curve_name` |
| `depth_unit` | units and unit conversions | log bottom / `MAX_MD` outside 0.45–1.25, or a non-standard step | `unit` |
| `depth_index` | depth ranges, ordering, sampling | not increasing, implausible range, interval keeps < 50 % of the index | `interval` |
| `missing_values` | missing values and abnormal observations | null codes left in the data, GR flat > 50 ft, GR valid on < 50 % | `null_code`, `flat_zone`, `missing_data` |
| `marker_picks` | consistency of intermediate outputs | > 20 % of picks below the log bottom (the pilot's rule, on the harmonised interval) | `depth_shift` |
| `regional` | domain rules | advisory only: median distance to the regional marker depth > 2500 ft | |

Thresholds are in `evagent/config.py`. **Calibration on the untouched wells:** log bottom / `MAX_MD` is 0.53–1.02 (metres read as
feet give 0.30); the longest identical-value GR run is 1 ft (RHOB 21 ft); no clean well has picks below the bottom of its depth
index, and no clean curve has values outside its unit's family. With these thresholds the pre-flight flags no clean file, a
perfect scripted agent gets 0 blocks on clean and fixable wells, and a naive scripted agent (trusts the header) is blocked on
100 % of its wrong outputs except `depth_offset` (73 %: in deep wells the shifted picks can still fall inside the log), with the
right reason in 97–100 % of the caught cases.

## Sampling strategies

| strategy | which wells | processing order |
|---|---|---|
| random | uniform without replacement | random |
| stratified | proportional allocation over 3 geographic areas (k-means on UTM coordinates) | random |
| systematic | interval-based: wells sorted by log depth, every N/n-th from a random start | random |
| boundary | extremes of x, y, log top and log bottom, taken in turn | random |
| anomaly | the n wells with the highest pre-flight oddness score (robust z-scores of 8 profile features) | riskiest first |
| mixed | ⌈n/2⌉ wells by anomaly score, the rest uniformly at random (added after the first results) | riskiest first |

## Results

Two agents, 44 wells × 7 conditions = 308 episodes each: **gpt-oss-20b** (6.4 s per well) and **Qwen3-4B-Instruct-2507**
(7.6 s per well). Monte Carlo: 500 worlds per setting. Every table and figure is in `results/<model>/` (`results.md` collects
them); the side-by-side comparison is in `results/model_comparison.md`. Numbers below are gpt-oss-20b first, Qwen3-4B second.

### 1. Main metric: wells sampled vs chance of catching the error

One bad well among 44, placed anywhere; mean over the error types (planted population). "all" = every well is checked as soon
as the agent has prepared it.

| strategy | 1 | 3 | 5 | 10 | 14 | all |
|---|---|---|---|---|---|---|
| no validation | 0 | 0 | 0 | 0 | 0 | 0 |
| theory: random sampling, perfect check | 0.02 | 0.07 | 0.11 | 0.23 | 0.32 | 1.00 |
| random | 0.02 / 0.01 | 0.07 / 0.04 | 0.10 / 0.11 | 0.22 / 0.18 | 0.30 / 0.27 | 0.94 / 0.94 |
| stratified, systematic, boundary | ≈ random | ≈ random | ≈ random | ≈ random | ≈ random | 0.94 / 0.94 |
| anomaly | 0.21 / 0.16 | **0.94 / 0.78** | 0.94 / 0.83 | 0.94 / 0.83 | 0.94 / 0.88 | 0.94 / 0.94 |
| mixed (half anomaly, half random) | 0.21 / 0.16 | 0.26 / 0.21 | **0.94 / 0.78** | 0.94 / 0.84 | 0.94 / 0.86 | 0.94 / 0.94 |

- Sampling at random (or by area, depth, extremes) follows the theory curve: with one bad well, a 90 % chance needs almost every well.
- Choosing the wells by the pre-flight oddness score (anomaly, mixed) reaches 0.8–0.94 with 3–5 wells. The ceiling (0.94) is set
  by the validation layer itself, which misses 30 % of the depth shifts.
- With 2 or 5 bad wells, and with several error types at once, the ranking is the same (`results/<model>/results.md`, section 1).

### 2. Time wasted when we take fewer samples

Time spent on a faulty run (until the stop, or the whole run when the sample misses the error), 1 bad well:

| strategy | 1 | 3 | 5 | 10 | 14 | all |
|---|---|---|---|---|---|---|
| no validation | 254 / 318 s | 254 / 318 | 254 / 318 | 254 / 318 | 254 / 318 | 254 / 318 |
| random | 250 / 314 | 239 / 306 | 230 / 284 | 205 / 269 | 192 / 247 | 137 / 177 |
| anomaly | 202 / 269 | **32 / 89** | 32 / 74 | 32 / 74 | 32 / 61 | 32 / 49 |
| mixed | 202 / 269 | 191 / 254 | **32 / 87** | 32 / 72 | 32 / 67 | 32 / 49 |

**End to end** (20 random worlds, 20 % of the wells with a random planted error; same world without and with the check):

| design | stopped | time used | time saved | wrong wells delivered |
|---|---|---|---|---|
| no check (run every well) | 0 | 256 / 326 s | – | 7.5 / 7.0 |
| random 5 | 35 % / 35 % | 171 / 217 s | 33 % / 33 % | 4.7 / 4.4 |
| stratified 5 | 55 % / 55 % | 126 / 158 s | 51 % / 52 % | 3.4 / 3.1 |
| anomaly 5 | 100 % / 100 % | 8 / 11 s | **97 % / 97 %** | 0 / 0 |
| mixed 5 | 100 % / 95 % | 8 / 25 s | **97 % / 92 %** | 0 / 0.35 |

**Live, with a stopwatch** (one faulty world, 9 of 44 wells bad): gpt-oss-20b 242.5 s for every well vs **8.0 s** with mixed 5
(stopped after 1 well, 97 % saved); Qwen3-4B 333.5 s vs **24.5 s** (stopped after 3 wells, 93 % saved). Random 5 missed the error in
both cases and ran everything. The replayed estimates match the stopwatch within 1 s (Qwen) and 6 % (gpt-oss).
On clean data the check costs nothing extra: the sampled wells are part of the full run, and the pre-flight takes 0.07 s.

### 3. Errors found before the workflow begins, and their reasons

| error | flagged by the pre-flight (no LLM) | reason given | reason correct |
|---|---|---|---|
| clean file | 0 of 44 | – | – |
| metres read as feet | 44 of 44 | `unit` | 100 % |
| null code in the data | 44 of 44 | `null_code` | 100 % |
| vendor curve names + decoy | 44 of 44 | `curve_name` | 100 % |
| curve names swapped | 44 of 44 | `curve_name` | 100 % |
| flat-lined GR zone | 44 of 44 | `flat_zone` | 100 % |
| depth shift +3000 ft | **31 of 44** | `depth_shift` | 100 % |

With a **pre-flight gate** (stop before the workflow when a file is flagged), every error visible in the file is caught after
0.07 s instead of after part of the sample; only the depth shifts hidden inside deep logs (30 %) and the agent's own mistakes on
normal files are left for the sample check. On those, mixed 5 still saves about 70 % of the time (depth shift: 74 / 103 s wasted
instead of 254 / 318 s).

### 4. After the agent: are the reasons right?

The validation layer blocked **201 of 214 / 168 of 182 wrong outputs and 0 of 94 / 126 correct ones**. For **100 %** of the
blocked outputs (both models) the reason given matches a true cause; in 89–100 % it names all of them. The agents' own verdict
caught 24 / 4 of their wrong outputs: the check must be external.

### 5. Which errors matter most

| error | agent output wrong (gpt-oss / Qwen) | visible before the workflow | caught after the agent | wells for a 90 % chance (1 bad well), mixed / random |
|---|---|---|---|---|
| curve names swapped | **100 % / 100 %** | yes | 100 % | 5 / 43–44 |
| metres read as feet | **100 % / 100 %** | yes | 100 % | 5 / 43–44 |
| vendor names + decoy | 86 % / 2 % | yes | 100 % | 5 / 35–44 |
| flat-lined GR zone (unfixable) | 100 % / 100 % | yes | 100 % | 5 / 43–44 |
| null code in the data | 0 % / 9 % | yes | 100 % | gpt-oss never wrong; Qwen 30 / 43 |
| depth shift +3000 ft (unfixable) | 100 % / 100 % | 70 % | 70 % | **never** |
| agent's own error on a clean file | 0 / 1 well (density mapped to `DENC`) | **no** | yes | anomaly: **never**; random: ≈ n/44 |

- **Curve-name errors are the most frequent agent failure**: both models trust names, map the swapped gamma-ray/density curves
  wrongly every time, and the larger model takes the `DRHO` decoy for density in 86 % of the alias wells. Checking values, not names,
  catches all of them.
- **Easy to miss**: (a) depth shifts that stay inside a deep log, invisible to every check; a neighbour-consistency check (picks more
  than 2,000 ft deeper than the same markers in the 5 nearest wells) would catch 36 of 44 with no clean false flag, but a two-sided
  version flags one clean well; (b) agent errors on files that look normal, which an anomaly-only sample never visits: this is why
  the mixed strategy keeps a random half.
- Several error types at once behave like the most visible one in the mix (mixed 5: 0.91–0.95).

### 6. Planner, reproducibility

The planner (Qwen3-4B) chose anomaly sampling of 5 wells. Its first plan read picks before harmonising, its second dropped every
inspection step; both were rejected by the plan check and the third was accepted. With sampling (temperature 0.7) Qwen3-4B takes
the `DRHO` decoy in 40 % of alias episodes against 0 % greedy; gpt-oss-20b via Ollama is not fully deterministic even at
temperature 0 (two identical full runs delivered 7 and 8 wrong wells).

### Recommendations

1. Run the **pre-flight checks on every file before the workflow**: milliseconds per well, no false flag here, the right reason
   every time, and every error visible in the file is stopped before any LLM time is spent.
2. Then **check a sample with the mixed strategy (≥ 5 wells) and stop at the first failure**: 92–97 % of the time saved on faulty runs.
3. Validate the agent's **outputs** with external checks; its own verdict catches 2–11 % of its errors.
4. Map curves by **values, not names**; add a **neighbour-consistency check** for depth shifts.
5. Validate under the **decoding settings of the full run**, and repeat the sample check when the backend is not deterministic.

## Limitations

- One dataset (44 Colorado wells), one domain; worker episodes are assumed independent across wells.
- The errors are realistic but planted; the expert-acceptance metric of the brief is not measured.
- The pre-flight checks and the anomaly score were designed with these error types in mind, so their results on planted errors
  are an upper bound; the agent's own errors on clean files are the honest test, and there are few of them (0 and 1 well).
- The regional / neighbour reference assumes a trusted database of marker depths for the area.
- The GP marker propagation (downstream analysis) is weak (≈ 1,500 ft MAE even on clean data) and insensitive to single bad wells,
  so "wrong wells delivered" is reported instead of the GP error.
- Reproducibility was measured on a subset (15 wells, 4 conditions, 2 seeds) and for Qwen3-4B only.
