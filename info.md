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

## 4. The models

| model | why | speed |
|---|---|---|
| **gpt-oss-20b** (OpenAI, open weights, Apache-2.0) | built for tool use; fits on our 16 GB RTX 5080 (about 13 GB) | 6.4 s per well |
| **Qwen3-4B-Instruct** | small, already on the machine, runs without a server | 7.6 s per well |

gpt-oss-20b runs through Ollama, installed on our machine with `scripts/setup_gpt_oss.sh`.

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
