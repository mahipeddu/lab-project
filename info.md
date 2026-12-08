# What we have done so far

*Lab project: early validation of LLM-agent workflows via sampling, applied to well-log data. Status on 1 December 2026.*

---

## In one minute

- We built a **real AI agent** that prepares well-log files one well at a time, using tools. Two open-weight models run on our
  16 GB GPU: **gpt-oss-20b** and **Qwen3-4B**.
- We built **checks** that catch the agent's mistakes:
  - **before the workflow starts**: quick checks on the raw files, with no AI;
  - **during a small trial run**: checks on the agent's output for a few wells.
- We **planted six kinds of errors** in the data and measured how often a sample of wells catches them, and how much time is
  wasted when it does not.
- **Main result.** A well-chosen sample of **5 wells** catches the error **8 to 9 times out of 10** (0.78 with Qwen, 0.94 with
  gpt-oss). A random sample of 5 wells catches it about **1 time out of 10**.
- **Time.** On a faulty dataset, stopping early **saves 92–97 % of the run time**. A live test with a stopwatch: **8 seconds instead
  of 4 minutes**.
- **Before the workflow.** The quick file checks find **every error that is visible in the files**, each with the right
  reason, and never flag a clean file.
- **Hardest to catch.** (1) Depth errors that stay inside a deep log. (2) Mistakes the agent makes on files that look normal.
- **The AI is not a reliable judge of its own work.** It reports only 2–11 % of its own mistakes. The external checks
  catch 92–94 %.

---

## 1. What problem are we solving?

An AI agent can prepare thousands of well logs automatically. For each well it must work out the depth unit, the code used for
missing values, which curve is gamma ray or density, and where the formation tops (markers) are.

If the agent makes a mistake early, every later step is wrong too, and nothing crashes. Usually we only find out after the
**whole** run, which wastes the computing time and gives wrong results.

**Our idea:** run the agent on a **small sample of wells first**, check its work, and stop if something is wrong.

**The questions:**
1. How many wells must we sample to catch the error?
2. How much time do we waste when the sample is too small?
3. Which errors can we already find before the workflow begins, and can we explain why each one happened?
4. Which errors are easy to miss?

What we evaluate is **the validation of the workflow**, not the geology model. The GeoTS paper (KDD 2025) is a reference for
the data and the 10 ft accuracy rule, not a baseline.

---

## 2. Where we started

| before (our pilot notebooks) | now |
|---|---|
| no real AI agent: the Gemini plan was only written down, it did not drive the run | an AI agent with tools prepares **every well** itself |
| one simple check (marker deeper than the bottom of the log) | 5 checks before the workflow, and 8 families of checks on the agent's output |
| 2 error types (depth shift, metres read as feet) | 6 error types, several at once, and the agent's own mistakes |
| 3 ways to pick the sample | 6 ways |
| errors counted per well | the agent's output is compared with a known correct answer |
| cost = seconds of the geology model | cost = measured time of every agent run (seconds, AI calls) |

---

## 3. What we built

### 3.1 The data

- **44 Colorado wells** from the GeoTS dataset: every well with location information and at least 3 marker picks.
- The real files are already messy, before we add anything:
  - in 9 wells the start depth is the text "START DEPTH";
  - 6 wells were logged bottom-up;
  - in 8 wells the header's sampling step does not match the data;
  - there are several codes for "missing value".
- So the agent has real problems to solve even on clean data.

### 3.2 The agent

One **episode** = the agent prepares one well. It works step by step with 6 tools:

| step | tool | what it gives the agent |
|---|---|---|
| 1 | read the header | depth range, units, missing-value code, the list of curves, the well depth from the state database |
| 2 | look at the depth index | first and last depth, sampling step |
| 3 | look at a curve | minimum, median, maximum, most frequent values |
| 4 | **harmonise the well** | the agent chooses the depth unit, the missing-value codes, which curve is gamma ray / density / neutron |
| 5 | read the marker picks | depth of each formation top, and whether it falls inside the log |
| 6 | submit | the agent's own verdict: "ok" or "problem" |

- Every tool call is checked first. A wrong call (unknown curve name, wrong unit) is refused, and the agent can try again.
- The agent's choices are saved, so its result can be rebuilt and re-checked later without running the AI again.
- A second agent, the **planner**, chooses how to sample the wells. Its plan is checked too.

### 3.3 The errors we planted

Each error is planted in copies of the wells, in 1, 2, 5 or 10 of the 44 wells.

| error | what it looks like | can the agent fix it? |
|---|---|---|
| **depth shift** | every marker pick 3,000 ft too deep | no, it must report it |
| **metres read as feet** | the depths are in metres but the file says feet | yes (choose unit = metres) |
| **null code in the data** | missing values written as −999.25, while the header says −9999 | yes (add −999.25 to the missing codes) |
| **vendor curve names + decoy** | unusual names (GRC, ZDEN, CNCF) and a fake density curve (DRHO) | yes (choose curves by their values) |
| **curve names swapped** | the gamma-ray data sit under the density name, and the other way round | yes (choose curves by their values, not names) |
| **flat-lined zone** | gamma ray constant over 150 ft (tool failure) | no, it must report it |
| **several at once** | each bad well gets one of the above at random | – |

There is also the **agent's own mistakes** on clean files, which nobody planted.

### 3.4 The checks

**Before the workflow begins** (on the raw files, no AI, a few milliseconds per well). Each check comes with a reason:

| check | reason given |
|---|---|
| marker picks below the bottom of the log | depth shift |
| log bottom does not match the well depth in the state database | depth unit (metres read as feet?) |
| values like −999.25 inside the data | missing-value code |
| gamma ray constant for more than 50 ft | flat-lined zone |
| a curve's values do not match its name or unit, or no standard curve at all | curve name |

**After the agent, on each prepared well (the validation layer).** There are 8 families of checks, one for each point of the
project brief:
- tool calls valid;
- required curves present;
- curve values match their type;
- depth unit;
- depth order and range;
- missing values and flat zones;
- marker picks inside the log;
- regional consistency (advisory only).

Every failed check gives a **reason**.

We set the thresholds on the untouched wells, so that **no clean well is flagged**.

### 3.5 How the sample is chosen (6 strategies)

| strategy | in plain words |
|---|---|
| random | pick wells at random |
| stratified | pick from each geographic area in proportion |
| systematic | sort wells by depth, take every k-th one |
| boundary | take the extreme wells (edges of the area, shallowest, deepest) |
| anomaly | take the wells whose files look oddest in the quick checks, oddest first |
| mixed | half "oddest", half random (our addition after the first results) |

### 3.6 How we measured

1. We ran each agent on **all 44 wells under every condition**: clean, and each of the 6 errors. That is 308 episodes
   per model, with time, AI calls and result recorded each time.
2. Because each well is prepared independently, we can then **simulate 500 different datasets per setting**. In each
   simulated dataset we choose which wells are bad, draw a sample with each strategy, and see whether the checks stop the run.
3. We **confirmed with a stopwatch**: one faulty dataset was run for real, once without checks and once with an early check.

**Baselines:**
- no validation (the error is never caught, the whole run is wasted);
- random sampling with a perfect check (the textbook formula `1 − C(N−K, n)/C(N, n)`);
- checking every well.

---

## 4. How it is implemented

### 4.1 Software and hardware

| layer | what we use | used for |
|---|---|---|
| machine | NVIDIA RTX 5080, 16 GB; Linux; Python 3.12.3 | everything runs locally, no cloud API |
| data | **pandas** 3.0.6, **pyarrow** 26.0.0, **numpy** 2.5.2 | reading the Parquet well files, all the numerical checks |
| statistics / ML | **scikit-learn** 1.9.1, **scipy** 1.18.1 | Gaussian-process marker propagation, k-means areas for stratified sampling |
| figures | **matplotlib** 3.11.2 | all plots |
| model server (gpt-oss-20b) | **Ollama** 0.40.19 (llama.cpp engine) | runs gpt-oss-20b on the GPU behind an OpenAI-compatible web API |
| in-process model (Qwen3-4B) | **PyTorch** 2.11 (CUDA 12.8) + **Hugging Face transformers** 5.20 | runs Qwen3-4B inside Python, no server |
| talking to the server | Python standard library (`urllib`) | plain HTTP calls in the OpenAI chat format; no extra SDK |

**We do not use an agent framework** (no LangChain, LlamaIndex, AutoGen or similar). The agent loop is our own, about 60 lines
of Python. The reasons:
- we see and log every single model call and tool call;
- we can measure tokens and seconds exactly;
- the same code works with any model that speaks the OpenAI chat format (Ollama, llama.cpp, vLLM, a cloud API).

The first pilot notebook used LangChain only to call Gemini once for a plan. That is no longer needed.

### 4.2 The models and how they are called

Both models sit behind one small interface: `chat(messages, tools) → (text, tool calls, tokens used, seconds)`.

| | gpt-oss-20b | Qwen3-4B-Instruct-2507 |
|---|---|---|
| what it is | OpenAI open-weight model, 20.9 B parameters, mixture of experts (24 layers, 32 experts, 4 used per token, about 3.6 B active), MXFP4 weights about 13 GB | Alibaba Qwen, 4 B parameters, dense, BF16 weights 8 GB |
| how it runs | Ollama server on `localhost:11434`, endpoint `/v1/chat/completions` | loaded once in Python with transformers, on the GPU |
| how tools are passed | standard OpenAI `tools` list (JSON schemas); calls come back in `tool_calls` | the model's chat template inserts the tool schemas; calls come back as `<tool_call>{json}</tool_call>`, which we parse |
| settings | temperature 0, seed 0, up to 4,096 output tokens, `reasoning_effort = "medium"`, context window 16,384 tokens | greedy decoding (temperature 0), up to 700 new tokens per turn |
| speed (per well) | 6.4 s | 7.6 s |

The small model sometimes writes a tool call as plain JSON without the tags. The parser accepts it and counts it as a "format
repair": 183 times in Qwen's 308 runs, never for gpt-oss.

### 4.3 How one agent run works (the agent loop)

This is a "ReAct"-style loop: the model reasons, asks for a tool, reads the result, and repeats.

```
messages = [ system prompt (the rules), user: "Prepare well 0504510170 for the marker-propagation study." ]
tools    = [ JSON schemas of the 6 tools ]

repeat (at most 14 turns):
    reply = model.chat(messages, tools)                      # 1 LLM call (tokens and seconds are recorded)
    if reply asks for tools:
        for each tool call:
            check the arguments              -> refused?  send the error text back to the model
            run the tool (plain Python)      -> send the result back as JSON text
        if the tool was submit_well: stop
    else (text only):
        first time: send a reminder "continue with a tool call, finish with submit_well"
        second time: stop
```

What is saved for every run (one JSON line in `results/episodes_<model>.jsonl`):
- every tool call, with its arguments and whether it was accepted;
- the arguments the agent finally chose;
- its verdict;
- LLM calls, tokens and seconds;
- the validation result with its reasons;
- the comparison with the correct answer.

Because the agent's choices are saved, its output can be **rebuilt and re-checked later without calling the model again**. That
is how we could fix our checks afterwards and re-score every run in seconds.

### 4.4 The instructions given to the agent (system prompt)

In short, the prompt says:
- **The goal:** an analysis-ready well with depth in feet, three standard curves (gamma ray, density, neutron porosity),
  every missing-value code removed, and the interval where the data are.
- **What often goes wrong in real files:**
  - the header can be wrong;
  - the missing-value code in the data can differ from the header;
  - curve names differ between companies, so decide by unit and values;
  - typical values are GR 30–200 API, density 2.0–2.8 g/cm³, neutron 0.0–0.5.
- **The order of the work:** header → depth → curves → harmonise → picks → submit.
- **How to finish:** submit "ok" or "problem" with the issues.

<details><summary>Full prompt (version "worker-v1")</summary>

```
You are a petrophysics data-preparation agent working on Colorado well logs.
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
Finish with submit_well: verdict "ok" if the well is trustworthy, otherwise "problem" with the issues you could not fix. Keep your messages short.
```
</details>

### 4.5 The tools

The tools are plain Python functions (in `evagent/tools.py`). The model sees each one as a JSON schema: name, description
and arguments. Tools return **facts only** (numbers, lists), never a judgement: judging is the agent's job, and checking the
agent is the validation layer's job.

| tool | arguments | returns |
|---|---|---|
| `get_well_header` | well id | header as written in the file (STRT, STOP, STEP, NULL, depth unit); well depth from the state database (`MAX_MD_FT`, in feet); list of curves with unit and share of valid values |
| `get_depth_summary` | well id | first and last depth, number of samples, sampling step, whether depth always increases |
| `get_curve_summary` | well id, one curve name | number of missing values, min, 1 %, median, 99 %, max, the 3 most frequent values, first/last depth with data |
| `harmonize_well` | depth unit (`ft` or `m`), list of missing-value codes, curve map {GR, RHOB, NPHI → curve name or null}, optional top/bottom depth | builds the prepared well: multiplies depths by 3.28084 if metres, replaces the missing codes by NaN, renames the chosen curves, crops the depth range; returns a summary (interval, step, min/median/max of each curve) |
| `get_marker_picks` | well id | each formation top in feet, and whether it is inside, above or below the prepared interval |
| `submit_well` | verdict (`ok` / `problem`), list of issues | ends the run |

**Argument checks before every call:**
- the tool must exist and the well id must be the right one;
- a curve name must be one string that exists in the well;
- the unit must be `ft` or `m`, and the missing-value codes must be numbers;
- gamma ray must be mapped, and top must be above bottom.

A refused call returns an error message to the agent, which can try again. Refused calls are counted: 48 for gpt-oss, 92 for
Qwen (mostly asking for the curve "NPHI", which is a family name, not a curve).

### 4.6 A real example from the logs

gpt-oss-20b, well 0504510170, with **curve names swapped** (the gamma-ray data are stored under the name `RHOB_CLEAN`, the
density data under `GR_CLEAN`):

| # | tool call by the agent | what it learned |
|---|---|---|
| 1 | `get_well_header` | depth 97–9,288 ft, unit FT, NULL −999.25; curves `GR_CLEAN` (GAPI), `RHOB_CLEAN` (G/C3), … |
| 2 | `get_depth_summary` | 0.5 ft step, increasing |
| 3–8 | `get_curve_summary` for `GR_CLEAN`, `RHOB_CLEAN`, `NEUT_CLEAN`, `GR`, `RHOB`, `NEUT` | **`GR_CLEAN` median 2.55** (a density value, not gamma ray); **`RHOB_CLEAN` median 97.6** (a gamma-ray value) |
| 9 | `harmonize_well(unit FT, nulls [−999.25], GR → GR_CLEAN, RHOB → RHOB_CLEAN, NPHI → NEUT_CLEAN, 103–9,266.5 ft)` | it trusted the **names**, although it had just seen the values |
| 10 | `get_marker_picks` | 18 picks inside the interval |
| 11 | `submit_well(verdict "ok")` | it believes the well is fine |

Validation layer: check `curve_family` failed ("GR median 2.55 outside 15–300 API"), so the well is **blocked**. The reason
given is `curve_name`, which is the true cause. The run cost 11 LLM calls, 24,596 prompt + 786 output tokens, and 5.2 s.

On the clean version of the same well, the agent made the same 11 calls and the same curve choices, and there they are correct.
The agent follows the procedure well; it simply trusts curve names over the values it has just read.

### 4.7 The planner agent

The planner uses the same loop, with one tool: `submit_plan(sampling strategy, sample size, list of per-well steps, rationale)`.
It receives the cheap statistics of the dataset (no AI needed for those) and a budget (at most 10 wells).

The plan is checked:
- the tools exist;
- the required order (header → harmonise → picks → submit);
- data are inspected before harmonising;
- the strategy and size are within the budget.

A rejected plan is sent back with the reasons, up to 3 attempts. The accepted plan decides how the sample is drawn.

### 4.8 Checks, correct answers and reasons (plain Python, no AI)

| piece | function | what it does |
|---|---|---|
| quick file checks (before the workflow) | `cheap_profile()`, `preflight_reasons()` | the 5 checks of section 3.4 on the raw file, with their reasons |
| validation layer (after the agent) | `validate_well()`, `diagnose()` | the 8 check families on the prepared well; blocking failures, with reasons |
| stop / go decision | `gate()` | stop when a sampled well has a blocking failure |
| correct answer ("oracle") | `oracle_harmonize()` | the same `harmonize` function run with the right arguments on the untouched well |
| is the agent's output wrong? | `compare_to_oracle()` | interval keeps ≥ 90 % of the data; every pick within 10 ft; curve values agree on all but max(20 samples, 0.5 %) |
| why is it wrong? | `root_causes()` | the true reasons: what was planted plus what the agent did (wrong unit, code left, wrong curve, …) |

All thresholds are in one file, `evagent/config.py`, and were set on the untouched wells.

### 4.9 The experiment pipeline

```
run_episodes.py      agent on every well x condition  ->  episodes_<model>.jsonl  (308 lines per model, resumable)
        |
reevaluate()         re-score every stored run with the current checks (no AI call)
        |
monte_carlo()        500 simulated datasets per setting: choose bad wells, draw the sample with each strategy,
        |            go through it in the strategy's order, stop at the first blocked well;
        |            time = measured seconds of each processed well + 0.07 s quick checks + downstream step
        |
analyze.py           tables (CSV), figures (PNG), results.md        compare_models.py   both models side by side
run_live_protocol.py one faulty dataset run for real with a stopwatch (no replay), to confirm the replayed times
```

Other methods inside:
- **Downstream analysis.** A Gaussian-process model (scikit-learn: constant × RBF kernel + white noise, with 3 rounds of
  outlier masking, taken from the first notebook) predicts the marker depths of 9 held-out wells.
- **Areas for stratified sampling.** k-means with 3 clusters on the well coordinates.
- **Oddness score for anomaly sampling.** For each of 8 file statistics, how far a well is above the median, in robust units
  (median absolute deviation). The scores are clipped and summed.
- **Statistics.** The textbook catch probability `1 − C(N−K, n)/C(N, n)` (Python `math.comb`), and Wilson 95 % intervals for
  the detection rates.

### 4.10 Code map

| file | lines | what it contains |
|---|---|---|
| `evagent/config.py` | 65 | paths, every threshold, agent limits (14 turns, prompt version) |
| `evagent/data.py` | 346 | reading wells, the LAS-like view, `harmonize`, the oracle, the comparison and the true reasons |
| `evagent/faults.py` | 109 | the 6 planted errors |
| `evagent/tools.py` | 156 | the 6 agent tools, their JSON schemas, the argument check and the call log |
| `evagent/llm.py` | 167 | the two model back-ends (OpenAI-compatible server, in-process transformers) and the tool-call parser |
| `evagent/agent.py` | 130 | the agent loop, the worker prompt, the planner and its repair loop |
| `evagent/validation.py` | 383 | the quick file checks, the validation layer, the reasons, the plan checks, the oddness score |
| `evagent/sampling.py` | 144 | the 6 sampling strategies, coverage, the textbook formula |
| `evagent/pipeline.py` | 64 | Gaussian-process marker propagation |
| `evagent/experiment.py` | 472 | storing runs, re-scoring, the Monte Carlo, the end-to-end protocol |
| `evagent/report.py` | 443 | all tables and figures |
| `scripts/*.py` | ~880 | command-line tools (run, analyse, live test, compare, planner, notebook) |
| `tests/test_core.py` | 119 | tests with a "perfect" and a "naive" scripted agent |

---

## 5. Results

The numbers are **gpt-oss-20b / Qwen3-4B**.

### 5.1 Main result: wells sampled vs chance of catching the error

One bad well among 44, averaged over the error types:

| how we sample | 3 wells | 5 wells | 10 wells | all wells |
|---|---|---|---|---|
| no validation | 0 | 0 | 0 | 0 |
| random (textbook formula) | 0.07 | 0.11 | 0.23 | 1.00 |
| random (measured) | 0.07 / 0.04 | 0.10 / 0.11 | 0.22 / 0.18 | 0.94 / 0.94 |
| stratified, systematic, boundary | about the same as random | | | |
| **anomaly** | **0.94 / 0.78** | 0.94 / 0.83 | 0.94 / 0.83 | 0.94 / 0.94 |
| **mixed** | 0.26 / 0.21 | **0.94 / 0.78** | 0.94 / 0.84 | 0.94 / 0.94 |

- **Random-type sampling** behaves exactly like the textbook formula. To catch a single bad well 9 times out of 10, you need
  almost all the wells.
- **Choosing the oddest-looking wells** finds the error with 3–5 wells.
- The best possible is about 0.94, not 1.00, because the checks themselves miss 30 % of the depth shifts (section 5.5).

Figure: `results/gpt-oss_20b/catch_vs_samples_planted_random.png`

### 5.2 Time wasted when the sample is too small

This is the time spent on a faulty run that must be redone: until the stop if the error is caught, or the whole run if it is
missed. One bad well:

| how we sample | 3 wells | 5 wells | 10 wells |
|---|---|---|---|
| no validation | 254 / 318 s | 254 / 318 s | 254 / 318 s |
| random | 239 / 306 s | 230 / 284 s | 205 / 269 s |
| **mixed** | 191 / 254 s | **32 / 87 s** | 32 / 72 s |

**Whole runs** over 20 random datasets, with 20 % of the wells carrying an error:

| | stopped | time used | time saved | wrong wells delivered |
|---|---|---|---|---|
| no check | never | 256 / 326 s | – | 7.5 / 7.0 |
| random 5 wells | 35 % | 171 / 217 s | 33 % | 4.7 / 4.4 |
| stratified 5 wells | 55 % | 126 / 158 s | 51 % / 52 % | 3.4 / 3.1 |
| **mixed 5 wells** | 100 % / 95 % | **8 / 25 s** | **97 % / 92 %** | **0 / 0.35** |

**Live stopwatch test** (one faulty dataset, 9 of 44 wells bad):

| | gpt-oss-20b | Qwen3-4B |
|---|---|---|
| run every well, no check | 242.5 s | 333.5 s |
| mixed, 5 wells, stop at first failure | **8.0 s** (stopped after 1 well) | **24.5 s** (stopped after 3 wells) |
| random, 5 wells | missed the error, ran everything | missed the error, ran everything |

On **clean** data the check costs nothing extra. The sampled wells are part of the full run anyway, and the quick checks take
less than 0.1 s.

### 5.3 Errors found before the workflow begins

| error | flagged by the quick file checks (no AI) | reason correct |
|---|---|---|
| clean file | 0 of 44 (no false alarm) | – |
| metres read as feet | 44 of 44 | 100 % |
| null code in the data | 44 of 44 | 100 % |
| vendor curve names + decoy | 44 of 44 | 100 % |
| curve names swapped | 44 of 44 | 100 % |
| flat-lined zone | 44 of 44 | 100 % |
| depth shift | 31 of 44 | 100 % |

- If we **stop as soon as a file check fails**, every visible error is caught after **0.07 seconds**, before any AI time is spent.
- What is left for the sample check is the hidden depth shifts and the agent's own mistakes.

### 5.4 Are the reasons right?

- The checks on the agent's output blocked **201 of 214** (gpt-oss) and **168 of 182** (Qwen) wrong results, and
  **none** of the correct results.
- For **every** blocked result, the reason given matched the true cause.
- The agents' own verdict ("ok" or "problem") caught only **24 of 214** and **4 of 182** of their mistakes.

### 5.5 Which errors matter most

| error | agent gets it wrong (gpt-oss / Qwen) | visible in the file | caught after the agent | wells needed for 90 %, mixed / random |
|---|---|---|---|---|
| curve names swapped | **100 % / 100 %** | yes | 100 % | 5 / 43–44 |
| metres read as feet | **100 % / 100 %** | yes | 100 % | 5 / 43–44 |
| vendor names + decoy | 86 % / 2 % | yes | 100 % | 5 / 35–44 |
| flat-lined zone | 100 % / 100 % (cannot be fixed) | yes | 100 % | 5 / 43–44 |
| null code in the data | 0 % / 9 % | yes | 100 % | – |
| depth shift | 100 % / 100 % (cannot be fixed) | 70 % | 70 % | **never reaches 90 %** |
| agent's own error on a clean file | 0 / 1 well | **no** | yes | **missed by "anomaly" alone** |

- **Curve-name errors are the agent's biggest weakness.** Both models trust names. They always map the swapped curves wrongly,
  and gpt-oss picks the fake density curve in 86 % of the vendor-name wells. Checking the values, not the names, catches all of them.
- **Easy to miss (1): depth shifts that stay inside a deep log.** No check sees them. A comparison with the same markers in the
  neighbouring wells would catch 36 of 44, but needs more work (section 8).
- **Easy to miss (2): agent mistakes on normal-looking files.** Qwen mapped density to a correction curve on one clean well.
  Sampling only the oddest files never visits that well. That is why the "mixed" strategy keeps a random half.

### 5.6 The planner, and repeatability

- **Planner.** It chose "anomaly, 5 wells".
  - Its first plan read the marker picks *before* preparing the well, and was rejected.
  - Its second plan removed all the inspection steps, and was rejected.
  - The third plan was accepted.
  - A plan can sound expert and still be wrong, so we check plans too.
- **Repeatability.**
  - When Qwen is run with some randomness (temperature 0.7), it picks the fake density curve **40 %** of the time, against
    0 % without randomness.
  - gpt-oss through Ollama gave slightly different results on two identical runs (7 vs 8 wrong wells).
  - So a sample checked once with one setting does not guarantee the full run.

---

## 6. What we learned

1. **Check the files before the workflow begins.** It is almost free (milliseconds), it caught every visible error with the
   right reason, and it never flagged a clean file.
2. **Then check a small, well-chosen sample and stop at the first failure.** "Mixed" with 5 wells saved 92–97 % of the time
   on faulty runs.
3. **Do not trust the agent's own verdict.** External checks are needed.
4. **Curve names are the biggest risk.** Choose curves by their values, not their names.
5. **Random sampling is not enough for rare errors.** One bad well among 44 needs almost every well to be caught reliably.
6. **Validate with the same settings as the real run**, and repeat the check if the model is not fully deterministic.

---

## 7. Problems we found and fixed along the way

We fixed each one, re-ran the tests, and recomputed every result.

| problem | effect | fix |
|---|---|---|
| gpt-oss once gave a *list* of curve names where one name was expected | our argument check crashed instead of refusing the call | such calls are now refused and counted as invalid |
| blocks of −999.25 were also counted as "flat-lined" data | null-code wells looked twice as odd as they are | missing-value codes are ignored when looking for flat zones |
| the stratified sample was processed area by area in a fixed order | stratified looked faster than random, which was an artefact | stratified, systematic and boundary samples are processed in random order |
| a depth interval wider than the data was counted as a wrong result | one false "missed error" for gpt-oss | an interval is wrong only if it loses data |
| one clean well has a garbage raw neutron curve | the correct answer used the garbage curve | the correct answer only uses curves with physically possible values |
| the quick checks flagged single −999.25 values in unused curves | 5 false flags on clean wells | only the gamma-ray, density and neutron curves are checked |

---

## 8. Limits of what we did

- One dataset (44 Colorado wells).
- The errors are realistic but planted by us. Expert review of the results, which the brief asks for, is not done yet.
- The quick checks and the "oddness" score were designed knowing these error types. On planted errors they are a best case.
  The agent's own mistakes are the honest test, and there are only a few of them.
- The geology step (marker depth propagation) is too rough to show the damage of single bad wells, so we report
  "wrong wells delivered" instead.
- Repeatability was measured on a subset only (15 wells, 2 runs, Qwen only).

---

## 9. Next steps (proposed)

1. **Neighbour check for depth shifts.** Compare each well's markers with the same markers in nearby wells. A first test
   catches 36 of 44 shifted wells with no false alarm, but only in one direction; we need a two-sided version without false alarms.
2. **More data.** More wells or a second dataset (for example the full Colorado set, or the Norwegian NPD data).
3. **Repeated sample checks**, to handle models that are not deterministic.
4. **Expert review** of a selection of flagged wells and their reasons.
5. **Write the report** in the form of a scientific article. The methods and results above map directly onto its sections.

---

## 10. Where everything is

| what | where |
|---|---|
| this summary | `info.md` |
| technical description and full results | `README.md` |
| notebook, in the order of the evaluation | `agentic_early_validation.ipynb` |
| all tables and figures, per model | `results/gpt-oss_20b/`, `results/Qwen3-4B-Instruct-2507/` (start with `results.md`) |
| comparison of the two models | `results/model_comparison.md` |
| raw agent runs (one line per well and condition) | `results/episodes_*.jsonl` |
| the code | `evagent/` (package) and `scripts/` (command-line tools) |
| tests | `tests/test_core.py` |

**To reproduce everything:**

```bash
python tests/test_core.py                                                        # checks the core, ~5 s
bash scripts/setup_gpt_oss.sh                                                    # once: Ollama + gpt-oss-20b
python scripts/run_episodes.py --backend "openai:http://localhost:11434/v1|gpt-oss:20b" --reasoning-effort medium   # ~30 min
python scripts/analyze.py results/episodes_gpt-oss_20b.jsonl                     # all tables and figures, ~5 min
python scripts/run_live_protocol.py --backend "openai:http://localhost:11434/v1|gpt-oss:20b" --episodes results/episodes_gpt-oss_20b.jsonl
python scripts/compare_models.py results/episodes_Qwen3-4B-Instruct-2507.jsonl results/episodes_gpt-oss_20b.jsonl
```
