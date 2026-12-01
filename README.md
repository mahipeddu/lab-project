# Early validation of LLM-agent workflows via sampling: Colorado well logs

An open-weight LLM agent prepares well logs with tools. Before it runs on the full dataset, it runs on a **sample** of wells,
and a deterministic **validation layer** checks its outputs. This repository measures how well different ways of choosing the
sample catch faulty workflows, and at what LLM cost.

```
cheap profile of every well (no LLM, ms/well)            H4
        │
sample selection: random | stratified | systematic | boundary | anomaly-aware | mixed
        │
worker agent (LLM + tools) on the sample                 inspect → harmonise → picks → submit
        │
validation layer: 8 check families on each output        tool calls, schema, mnemonics, units, depth, nulls, picks, domain
        │
gate ── stop (any blocking failure) ── report, save the cost of the full run
        │ go
worker agent on the remaining wells → GP marker propagation (downstream analysis)
```

## Contents

| path | what |
|---|---|
| `agentic_early_validation.ipynb` | main notebook: agent demo, validation report, sampling Monte Carlo, protocol A–D, planner |
| `evagent/` | the package (data, faults, tools, LLM backends, agents, validation, sampling, GP, experiments) |
| `scripts/run_episodes.py` | runs the worker agent on every well × condition, stores one JSON line per episode (resumable) |
| `scripts/analyze.py` | every table and figure from an episode log → `results/<model>/` |
| `scripts/run_planner.py` | planner LLM → validated plan → `results/planner_<model>.json` |
| `scripts/setup_gpt_oss.sh` | installs Ollama in user space and pulls gpt-oss-20b |
| `scripts/scripted_baseline.py` | rule-based "agent" that trusts the header (no LLM), as a baseline |
| `scripts/build_notebook.py`, `scripts/run_notebook.py` | write the notebook; execute it headless (no Jupyter needed) |
| `tests/test_core.py` | checks of the deterministic core with a perfect and a naive scripted agent |
| `results/` | episode logs (JSONL), planner output, and per-model tables/figures (`results/<model>/results.md`) |
| `Context/` | brief, paper, slides and the earlier notebooks |

## Model for a 16 GB GPU

**Recommended: gpt-oss-20b** (OpenAI, Apache-2.0). It is a 21 B mixture-of-experts model with 3.6 B active parameters, shipped in
MXFP4 (about 13 GB), so it fits on the RTX 5080 with a 16k context. It was trained for function calling and its reasoning effort
can be adjusted. Alternatives for a model comparison: Qwen3.5-9B or Qwen3-14B (4-bit, 6–10 GB).

The stored results use **Qwen3-4B-Instruct-2507** (BF16, 8 GB VRAM, already in the local Hugging Face cache, run in-process
with `transformers`). Installing the Ollama server for gpt-oss-20b downloads a binary, which needs your approval; the script is
ready (see Quick start). Every backend speaks the OpenAI chat format, so changing model is one argument.

## Quick start

```bash
# data: the gitignored folder colorado_subset_100mb/ (a symlink here) must contain data/{train,test} and meta/
python tests/test_core.py                                                    # deterministic core, ~3 s

# worker agent on 44 wells x 6 conditions (264 episodes)
python scripts/run_episodes.py --backend transformers:Qwen/Qwen3-4B-Instruct-2507          # ~35 min on an RTX 5080
bash scripts/setup_gpt_oss.sh                                                               # once, then:
python scripts/run_episodes.py --backend "openai:http://localhost:11434/v1|gpt-oss:20b" --reasoning-effort low

python scripts/analyze.py results/episodes_Qwen3-4B-Instruct-2507.jsonl                     # tables + figures, ~2 min
python scripts/run_planner.py --backend transformers:Qwen/Qwen3-4B-Instruct-2507 --episodes results/episodes_Qwen3-4B-Instruct-2507.jsonl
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
re-validated later without calling the LLM.

A **planner agent** gets the cheap dataset summary and a budget, and submits the sampling strategy, the sample size and the
per-well tool order. The plan is validated, then drives the protocol.

## Planted faults

| fault | what changes in the file | correct agent behaviour |
|---|---|---|
| `depth_offset` | every marker pick +3000 ft (scenarios C/D of the first notebook) | cannot be fixed; report it |
| `unit_mix` | depth index and header in metres, label still `FT` | `depth_unit = "m"` (cue: `MAX_MD_FT`, step 0.152) |
| `null_sentinel` | gaps written as −999.25 (plus a 3 % dropout block), header `NULL = -9999` | add −999.25 to the null codes |
| `mnemonic_alias` | vendor names `GRC`, `ZDEN`, `CNCF`, plus a `DRHO` decoy with the same unit as density | map by unit and values |
| `bad_zone` | gamma ray flat over 150 ft around one marker pick | cannot be fixed; report it |

**Ground truth.** Each agent output is compared with an oracle harmonisation of the untouched well: interval overlap ≥ 90 %,
every pick within 10 ft (the GeoTS tolerance), and curve values that agree on all but max(20 samples, 0.5 %). A wrong output
means the full run would deliver a wrong well, whether the cause is the data or the agent.

## Validation layer

| check | category of the brief | blocks when |
|---|---|---|
| `tool_calls` | tool availability and argument validity | `harmonize_well` never succeeded |
| `schema` | schema and metadata consistency | GR unmapped, or a family left unmapped although a curve with its unit and values exists |
| `curve_family` | curve mnemonics and semantic families | the median of a mapped curve is outside its family's range (GR 15–300 API, RHOB 1.8–2.95, NPHI −0.05–0.7) |
| `depth_unit` | units and unit conversions | log bottom / `MAX_MD` outside 0.45–1.25, or a non-standard step |
| `depth_index` | depth ranges, ordering, sampling | not increasing, implausible range, interval keeps < 50 % of the index |
| `missing_values` | missing values and abnormal observations | null codes left in the data, GR flat > 50 ft, GR valid on < 50 % |
| `marker_picks` | consistency of intermediate outputs | > 20 % of picks below the log bottom (the pilot's rule, on the harmonised interval) |
| `regional` | domain rules | advisory only: median distance to the regional marker depth > 2500 ft |

The gate stops the full run if any sampled well has a blocking failure. Thresholds are in `evagent/config.py`.

**Calibration on the untouched wells:** log bottom / `MAX_MD` is 0.53–1.02 (metres read as feet give 0.30); the longest
identical-value GR run is 1 ft (RHOB 21 ft); no clean well has picks below the bottom of its depth index. With these thresholds,
a perfect scripted agent gets 0 blocks on clean and fixable wells, and a naive scripted agent (trusts the header) is blocked
on 100 % of its wrong outputs except `depth_offset` (73 %: in deep wells the shifted picks can still fall inside the log).

## Sampling strategies

| strategy | rule |
|---|---|
| random | uniform without replacement |
| stratified | proportional allocation over 3 geographic areas (k-means on UTM coordinates) |
| systematic | interval-based: wells sorted by log depth, every N/n-th from a random start |
| boundary | extremes of x, y, log top and log bottom, taken in turn |
| anomaly | the n wells with the highest cheap oddness score (robust z-scores of 7 profile features) |
| mixed | added after the first results: ⌈n/2⌉ wells by anomaly score, the rest uniformly at random |

## Results

Stored run: Qwen3-4B-Instruct-2507, greedy decoding, 44 wells × 6 conditions = **264 episodes in 34 min** on the RTX 5080.
One well costs on average 8.5 LLM calls, 22,600 prompt + 400 completion tokens (the prompt grows with the conversation) and
7.6 s. All tables and figures are in `results/Qwen3-4B-Instruct-2507/` (`results.md` collects the main ones).

### 1. What the agent does, and who notices its mistakes

| condition | agent output correct | wrong outputs blocked by validation | caught by the agent's own verdict | file flagged by the cheap check |
|---|---|---|---|---|
| clean | 98 % (43/44) | 1/1 | 0/1 | 0 % |
| depth_offset (unfixable) | 0 % | 30/44 (68 %) | 4/44 | 70 % |
| unit_mix | 0 % | 44/44 | 0/44 | 100 % |
| null_sentinel | 91 % | 4/4 | 0/4 | 100 % |
| mnemonic_alias | 98 % | 1/1 | 0/1 | 100 % |
| bad_zone (unfixable) | 0 % | 44/44 | 0/44 | 100 % |

- The validation layer blocks **124 of 138 wrong outputs and 0 of 126 correct ones**. The agent's own `submit_well` verdict
  catches 4 wrong outputs and flags 3 correct ones as problems. **The agent cannot judge its own output**, so the check must be external.
- The 4 B agent **handles** vendor mnemonics (it picks `ZDEN`, not the `DRHO` decoy, in 43/44 wells) and usually the null code,
  but it **never** notices metres read as feet, even though `MAX_MD_FT` and the 0.152 step disagree with the label.
- It makes a **real error on an untouched file**: in well `0504516867`, which has no `*_CLEAN` curves, it maps density to `DENC`
  (the density correction, median 0.09 g/cm³). This is the "misread mnemonic" case of the brief, and the check catches it.
- Tool use: 82 invalid calls (all `get_curve_summary("NPHI")`, a family name instead of a mnemonic). All were rejected by the
  argument check, and the agent recovered. 33 % of episodes end without calling `submit_well` (the small model drops the
  tool-call format; 153 bare-JSON calls were repaired by the parser). The output is kept, but this counts against reliability.

### 2. Sampling: P(stop | the full run would deliver a wrong well)

Two populations. **Planted**: wells where the agent already fails on clean data are left out (43 wells, as in pilot v2).
**All errors**: all 44 wells, so the agent's own error on `0504516867` is part of every world (the realistic case).
Mean over the five faults, bad wells placed anywhere, 500 repetitions per cell:

| population | bad wells | wells checked | random | stratified | systematic | boundary | anomaly | **mixed** |
|---|---|---|---|---|---|---|---|---|
| planted | 1 | 5 | 0.12 | 0.12 | 0.11 | 0.06 | **0.94** | **0.94** |
| planted | 2 | 3 / 5 / 10 | 0.09 / 0.17 / 0.30 | 0.09 / 0.14 / 0.31 | 0.10 / 0.14 / 0.34 | 0.07 / 0.11 / 0.28 | 0.89 / 0.98 / 0.98 | 0.41 / 0.89 / 0.98 |
| all errors | 2 | 3 / 5 / 10 | 0.13 / 0.22 / 0.40 | 0.14 / 0.21 / 0.40 | 0.13 / 0.21 / 0.40 | 0.07 / 0.12 / 0.22 | 0.61 / 0.63 / 0.63 | 0.38 / 0.63 / 0.67 |
| all errors, no planted fault: P(stop on the agent's own error) | 0 | 3 / 5 / 10 | 0.09 / 0.11 / 0.22 | 0.09 / 0.13 / 0.22 | 0.07 / 0.11 / 0.21 | 0 / 0 / 0 | **0 / 0 / 0** | 0.03 / 0.05 / 0.12 |

False alarms (a stop caused by a correct output) are 0 for every strategy and size.

- **Random, stratified and systematic** sampling behave like the hypergeometric curve `1 − C(N−K, n)/C(N, n)`. One bad well in 44
  is caught with probability about n/44.
- **Boundary-focused** sampling is worse than random: the extremes of location and depth are almost always the same few wells,
  and the faults are not there.
- **Anomaly-aware** sampling catches almost every error that is *visible in the file* with 3–5 wells. But it **never** samples
  the well where the agent fails on a normal-looking file (0 % in the last row), and its top ranks go to wells that are odd
  but harmless (reversed headers). Its features were designed with the planted error types in mind, so for planted faults it is an upper bound.
- **Mixed** (half anomaly, half random) is the best compromise from 5 wells on. It nearly matches anomaly on file-visible errors
  (0.89–0.98 vs 0.98 with 2 bad wells), is better on the realistic population at 10 wells (0.67 vs 0.63), and keeps a random chance
  of catching agent errors on normal files. With 3 wells it is weak: its 2 anomaly picks go to wells that are odd but harmless. With 5 wells the check costs about 11 % of the full run's LLM tokens.
- **H1** (groups help): stratified ≈ random when bad wells are spread. With 5 bad wells in one area and 5 wells checked,
  it gains a little (e.g. unit_mix 0.54 vs 0.47, depth_offset 0.42 vs 0.33). **H3** (rare errors are missed) holds for every
  strategy that does not look at the data. **H4** (cheap checks for everyone): the cheap check flags 0 clean wells and 70–100 % of
  the planted file faults, in milliseconds. But it judges the file, not what the agent did with it: it flags files the agent fixes
  (null code, aliases) and misses the agent's `DENC` error.

### 3. End-to-end protocol, scenarios A–D with the real agent

Faulty world = 9 of 44 wells (20 %) with a random planted fault; check = stratified sample of 5 wells; downstream = GP marker
propagation on 9 held-out wells; mean of 20 random worlds; costs are the measured LLM costs of the episodes.

| scenario | stopped | wells run by the agent | LLM calls | tokens | GPU s | wrong wells delivered | GP MAE (ft) |
|---|---|---|---|---|---|---|---|
| A: no check, clean | 0 % | 44.0 | 367 | 986 k | 322 | 1.0 | 1,489 |
| B: check, clean | 15 % | 38.2 | 318 | 854 k | 279 | 0.85 | 1,489 |
| C: no check, faulty | 0 % | 44.0 | 369 | 991 k | 325 | 6.0 | 1,501 |
| D: check, faulty | **60 %** | **20.6** | **172** | **464 k** | **152** | **2.4** | 1,483 |

The 15 % of stops in B are not false alarms: they are correct catches of the agent's own `DENC` error. In D the check stops 60 % of
the faulty runs, cuts the LLM cost by 53 % and the wrong wells delivered from 6.0 to 2.4. The GP error barely moves (its masking
of outliers absorbs single bad wells, and it is already about 1,500 ft on clean data, as in the first notebook), so "wrong wells
delivered" is the outcome to report, not the GP error.

### 4. Planner agent and plan validation

Given the cheap dataset summary and a budget of 10 wells, the planner chose **anomaly-aware sampling of 5 wells**. Its first plan
called `get_marker_picks` before `harmonize_well` and was rejected. The second "fixed" this by dropping every inspection step
and was rejected by the rule "inspect the data before harmonising". The third was accepted (3 LLM calls, 3.4 k tokens). A plan can
sound expert and still be wrong, and a cheap plan check with feedback repairs it.

### 5. Reproducibility: the same episodes with sampling (temperature 0.7, 2 seeds, 15 wells × 4 conditions)

| condition | same gate decision as greedy | same harmonise arguments | wrong rate, sampled | wrong rate, greedy |
|---|---|---|---|---|
| clean | 100 % | 67 % | 7 % | 7 % |
| unit_mix | 100 % | 67 % | 100 % | 100 % |
| null_sentinel | 87 % | 73 % | 20 % | 20 % |
| mnemonic_alias | **60 %** | 43 % | **40 %** | **0 %** |

Gate decisions agree in 87 % of the repeats. The arguments often differ (a different interval or an extra null code) without
changing the outcome. But the alias result is **fragile**: with sampling, the agent takes the `DRHO` decoy in 12 of 30 episodes,
against 0 of 15 for the same wells with greedy decoding. A sample validated under one decoding setting does not certify another.
Validate with the settings of the full run, or repeat the sample run a few times.

### Recommendations (for this dataset and agent)

1. Run the cheap profile on **every** well (milliseconds). It gates file faults and feeds the anomaly score.
2. Validate the agent's **outputs** with external checks. Do not rely on its self-report.
3. Sample with **mixed** (anomaly + random), at least 5 wells. Size the random half with the hypergeometric formula for the
   rarest agent error you need to catch.
4. Validate the **plan** too, and send failures back to the planner.
5. Validate under the **decoding settings of the full run**. A greedy pass hid a 40 % decoy error rate that appears with sampling.

## Limitations

- One dataset (44 Colorado wells), one domain; worker episodes are assumed independent across wells.
- The planted faults are realistic but synthetic; the expert-acceptance metric of the brief is not measured.
- The stored run uses a 4 B model; gpt-oss-20b (recommended) and a model comparison are the next step.
- The anomaly score's features were chosen with the planted error types in mind, so its results on planted faults are an upper bound.
- The GP marker propagation is weak (≈ 1,500 ft MAE even on clean data) and insensitive to single bad wells; the RF log
  classifier of the first notebook is not ported.
- Reproducibility was measured on a subset (15 wells, 4 conditions, 2 seeds).
