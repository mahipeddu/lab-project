# Evaluation of the workflow validation: Qwen3-4B-Instruct-2507

308 agent episodes; one well takes 7.6 s on average. Baselines: no validation, random sampling with a perfect check (theory), checking every well. Planted population: 43 wells.

## 1. Main metric: chance of catching the error vs wells sampled

Mean over the error types (planted population, bad wells placed anywhere). Rows = sampling strategy; columns = wells sampled; 'all' = every well is checked as soon as the agent has prepared it.

### 1 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (43) |
|---|---|---|---|---|---|---|
| random | 0.01 | 0.04 | 0.11 | 0.18 | 0.27 | 0.94 |
| stratified | 0.03 | 0.09 | 0.09 | 0.23 | 0.29 | 0.94 |
| systematic | 0.04 | 0.04 | 0.13 | 0.19 | 0.30 | 0.94 |
| boundary | 0.01 | 0.04 | 0.08 | 0.21 | 0.33 | 0.94 |
| anomaly | 0.16 | 0.78 | 0.83 | 0.83 | 0.88 | 0.94 |
| mixed | 0.16 | 0.21 | 0.78 | 0.84 | 0.86 | 0.94 |
| theory: random, perfect check | 0.02 | 0.07 | 0.12 | 0.23 | 0.33 | 1.00 |
| no validation | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### 2 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (43) |
|---|---|---|---|---|---|---|
| random | 0.04 | 0.10 | 0.16 | 0.33 | 0.45 | 0.99 |
| stratified | 0.04 | 0.10 | 0.18 | 0.34 | 0.45 | 0.99 |
| systematic | 0.04 | 0.13 | 0.15 | 0.31 | 0.48 | 0.99 |
| boundary | 0.03 | 0.08 | 0.14 | 0.29 | 0.48 | 0.99 |
| anomaly | 0.24 | 0.82 | 0.89 | 0.89 | 0.95 | 0.99 |
| mixed | 0.24 | 0.32 | 0.83 | 0.90 | 0.92 | 0.99 |
| theory: random, perfect check | 0.05 | 0.14 | 0.22 | 0.42 | 0.55 | 1.00 |
| no validation | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### 5 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (43) |
|---|---|---|---|---|---|---|
| random | 0.08 | 0.21 | 0.35 | 0.56 | 0.68 | 1.00 |
| stratified | 0.07 | 0.23 | 0.35 | 0.57 | 0.67 | 1.00 |
| systematic | 0.08 | 0.21 | 0.34 | 0.55 | 0.69 | 1.00 |
| boundary | 0.06 | 0.19 | 0.29 | 0.51 | 0.68 | 1.00 |
| anomaly | 0.38 | 0.83 | 0.88 | 0.89 | 0.94 | 1.00 |
| mixed | 0.38 | 0.44 | 0.84 | 0.89 | 0.91 | 1.00 |
| theory: random, perfect check | 0.12 | 0.32 | 0.48 | 0.75 | 0.88 | 1.00 |
| no validation | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### Per error type, 1 bad well, 5 wells sampled ('run wrong' = share of worlds where the agent's output is wrong)

|  | random | stratified | systematic | boundary | anomaly | mixed | run wrong |
|---|---|---|---|---|---|---|---|
| flat-lined GR zone | 0.12 | 0.10 | 0.13 | 0.13 | 1.00 | 1.00 | 1.00 |
| curve names swapped (GR <-> RHOB) | 0.09 | 0.11 | 0.10 | 0.13 | 1.00 | 1.00 | 1.00 |
| depth shift (+3000 ft) | 0.08 | 0.08 | 0.10 | 0.06 | 0.65 | 0.65 | 1.00 |
| several error types at once | 0.11 | 0.12 | 0.13 | 0.12 | 0.91 | 0.91 | 0.67 |
| vendor curve names + decoy | 0.11 | 0.00 | 0.22 | 0.00 | 1.00 | 1.00 | 0.02 |
| null code in data | 0.18 | 0.12 | 0.12 | 0.06 | 0.30 | 0.03 | 0.07 |
| metres read as feet | 0.11 | 0.12 | 0.11 | 0.10 | 1.00 | 1.00 | 1.00 |

### Per error type, 1 bad well, 10 wells sampled ('run wrong' = share of worlds where the agent's output is wrong)

|  | random | stratified | systematic | boundary | anomaly | mixed | run wrong |
|---|---|---|---|---|---|---|---|
| flat-lined GR zone | 0.23 | 0.24 | 0.21 | 0.26 | 1.00 | 1.00 | 1.00 |
| curve names swapped (GR <-> RHOB) | 0.22 | 0.26 | 0.20 | 0.25 | 1.00 | 1.00 | 1.00 |
| depth shift (+3000 ft) | 0.15 | 0.15 | 0.14 | 0.14 | 0.65 | 0.65 | 1.00 |
| several error types at once | 0.19 | 0.23 | 0.18 | 0.23 | 0.91 | 0.91 | 0.67 |
| vendor curve names + decoy | 0.11 | 0.22 | 0.11 | 0.22 | 1.00 | 1.00 | 0.02 |
| null code in data | 0.12 | 0.27 | 0.21 | 0.21 | 0.30 | 0.36 | 0.07 |
| metres read as feet | 0.25 | 0.24 | 0.24 | 0.20 | 1.00 | 1.00 | 1.00 |

### Realistic population (the agent's own error on a clean file is always present), 1 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (44) |
|---|---|---|---|---|---|---|
| random | 0.03 | 0.11 | 0.18 | 0.33 | 0.45 | 1.00 |
| stratified | 0.05 | 0.12 | 0.18 | 0.34 | 0.47 | 1.00 |
| systematic | 0.03 | 0.11 | 0.16 | 0.35 | 0.47 | 1.00 |
| boundary | 0.01 | 0.04 | 0.07 | 0.14 | 0.21 | 1.00 |
| anomaly | 0.17 | 0.62 | 0.62 | 0.62 | 0.63 | 1.00 |
| mixed | 0.17 | 0.22 | 0.64 | 0.66 | 0.69 | 1.00 |
| theory: random, perfect check | 0.02 | 0.07 | 0.11 | 0.23 | 0.32 | 1.00 |
| no validation | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### Realistic population (the agent's own error on a clean file is always present), 2 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (44) |
|---|---|---|---|---|---|---|
| random | 0.04 | 0.15 | 0.24 | 0.43 | 0.55 | 1.00 |
| stratified | 0.07 | 0.15 | 0.22 | 0.43 | 0.56 | 1.00 |
| systematic | 0.06 | 0.16 | 0.23 | 0.40 | 0.55 | 1.00 |
| boundary | 0.03 | 0.08 | 0.13 | 0.26 | 0.34 | 1.00 |
| anomaly | 0.25 | 0.66 | 0.66 | 0.67 | 0.68 | 1.00 |
| mixed | 0.25 | 0.32 | 0.67 | 0.70 | 0.73 | 1.00 |
| theory: random, perfect check | 0.05 | 0.13 | 0.22 | 0.41 | 0.54 | 1.00 |
| no validation | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## 2. Time wasted per faulty run (s) vs wells sampled

Time spent on a run that must be redone: until the stop when the error is caught, the whole run when it is missed.

### 1 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (43) |
|---|---|---|---|---|---|---|
| random | 314.00 | 306.00 | 284.00 | 269.00 | 247.00 | 177.00 |
| stratified | 309.00 | 292.00 | 292.00 | 254.00 | 244.00 | 168.00 |
| systematic | 307.00 | 306.00 | 279.00 | 266.00 | 239.00 | 172.00 |
| boundary | 314.00 | 306.00 | 295.00 | 260.00 | 232.00 | 177.00 |
| anomaly | 269.00 | 89.00 | 74.00 | 74.00 | 61.00 | 49.00 |
| mixed | 269.00 | 254.00 | 87.00 | 72.00 | 67.00 | 49.00 |
| no validation (whole run) | 318.00 | 318.00 | 318.00 | 318.00 | 318.00 | 318.00 |

### 2 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (43) |
|---|---|---|---|---|---|---|
| random | 305.00 | 287.00 | 272.00 | 227.00 | 201.00 | 137.00 |
| stratified | 305.00 | 289.00 | 266.00 | 225.00 | 200.00 | 134.00 |
| systematic | 307.00 | 279.00 | 274.00 | 232.00 | 192.00 | 126.00 |
| boundary | 311.00 | 295.00 | 279.00 | 238.00 | 193.00 | 128.00 |
| anomaly | 243.00 | 75.00 | 55.00 | 55.00 | 41.00 | 33.00 |
| mixed | 243.00 | 220.00 | 72.00 | 52.00 | 48.00 | 33.00 |
| no validation (whole run) | 319.00 | 319.00 | 319.00 | 319.00 | 319.00 | 319.00 |

### 5 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (43) |
|---|---|---|---|---|---|---|
| random | 295.00 | 255.00 | 215.00 | 161.00 | 133.00 | 97.00 |
| stratified | 298.00 | 249.00 | 214.00 | 159.00 | 137.00 | 96.00 |
| systematic | 296.00 | 255.00 | 220.00 | 164.00 | 130.00 | 91.00 |
| boundary | 300.00 | 263.00 | 234.00 | 176.00 | 136.00 | 97.00 |
| anomaly | 202.00 | 68.00 | 55.00 | 53.00 | 42.00 | 30.00 |
| mixed | 202.00 | 182.00 | 66.00 | 51.00 | 46.00 | 30.00 |
| no validation (whole run) | 320.00 | 320.00 | 320.00 | 320.00 | 320.00 | 320.00 |

## 3. Errors found before the workflow begins (pre-flight, no LLM), with their reasons

| error | wells | flagged before the workflow | reason given | reason correct | wrong agent outputs | of which not flagged before (left for the sample check) |
|---|---|---|---|---|---|---|
| clean file | 44 | 0.00 | - |  | 1 | 1 |
| depth shift (+3000 ft) | 44 | 0.70 | depth_shift (31) | 1.00 | 44 | 13 |
| metres read as feet | 44 | 1.00 | unit (44) | 1.00 | 44 | 0 |
| null code in data | 44 | 1.00 | null_code (44) | 1.00 | 4 | 0 |
| vendor curve names + decoy | 44 | 1.00 | curve_name (44) | 1.00 | 1 | 0 |
| flat-lined GR zone | 44 | 1.00 | flat_zone (44) | 1.00 | 44 | 0 |
| curve names swapped (GR <-> RHOB) | 44 | 1.00 | curve_name (44) | 1.00 | 44 | 0 |

### Sample check alone vs pre-flight gate + sample check (1 bad well, 5 wells sampled)

| error | caught before the workflow begins | P(catch), sample only (random 5) | P(catch), sample only (mixed 5) | P(catch), pre-flight + mixed 5 | time wasted s, sample only (mixed 5) | time wasted s, pre-flight + mixed 5 | time wasted s, no validation |
|---|---|---|---|---|---|---|---|
| depth shift (+3000 ft) | 0.68 | 0.08 | 0.65 | 0.68 | 121.38 | 102.84 | 318.58 |
| metres read as feet | 1.00 | 0.11 | 1.00 | 1.00 | 16.90 | 0.07 | 316.82 |
| null code in data | 1.00 | 0.18 | 0.03 | 1.00 | 307.97 | 0.07 | 316.59 |
| vendor curve names + decoy | 1.00 | 0.11 | 1.00 | 1.00 | 30.30 | 0.07 | 324.10 |
| flat-lined GR zone | 1.00 | 0.12 | 1.00 | 1.00 | 22.31 | 0.07 | 316.99 |
| curve names swapped (GR <-> RHOB) | 1.00 | 0.09 | 1.00 | 1.00 | 24.02 | 0.07 | 316.82 |
| several error types at once | 0.93 | 0.11 | 0.91 | 0.93 | 48.33 | 21.67 | 317.26 |

## 4. After the agent: is the reason given the true reason?

| error | wrong outputs | caught | reason correct | all true reasons named | true reasons | reasons given |
|---|---|---|---|---|---|---|
| clean file (agent's own error) | 1 | 1 | 1.00 | 1.00 | curve_name (1) | curve_name (1) |
| depth shift (+3000 ft) | 44 | 30 | 1.00 | 1.00 | depth_shift (44) | depth_shift (30) |
| metres read as feet | 44 | 44 | 1.00 | 1.00 | unit (44) | unit (44), curve_name (1) |
| null code in data | 4 | 4 | 1.00 | 1.00 | null_code (3), curve_name (1) | null_code (3), curve_name (1) |
| vendor curve names + decoy | 1 | 1 | 1.00 | 1.00 | curve_name (1) | curve_name (1) |
| flat-lined GR zone | 44 | 44 | 1.00 | 1.00 | flat_zone (44), curve_name (2) | flat_zone (44), curve_name (2) |
| curve names swapped (GR <-> RHOB) | 44 | 44 | 1.00 | 0.89 | curve_name (44), interval (7) | curve_name (44), interval (2) |

## 5. Which errors are easy to miss (1 bad well; wells needed for a 90 % chance of catching it)

| error | agent output wrong | flagged before the workflow | validation catches wrong output | P(catch), random 5 | P(catch), mixed 5 | wells for 90 %, random | wells for 90 %, mixed |
|---|---|---|---|---|---|---|---|
| depth shift (+3000 ft) | 1.00 | 0.70 | 0.68 | 0.11 | 0.69 | never | never |
| metres read as feet | 1.00 | 1.00 | 1.00 | 0.13 | 1.00 | 43 | 5 |
| null code in data | 0.09 | 1.00 | 1.00 | 0.11 | 0.00 | 43 | 30 |
| vendor curve names + decoy | 0.02 | 1.00 | 1.00 | 0.10 | 1.00 | 35 | 5 |
| flat-lined GR zone | 1.00 | 1.00 | 1.00 | 0.14 | 1.00 | 43 | 5 |
| curve names swapped (GR <-> RHOB) | 1.00 | 1.00 | 1.00 | 0.09 | 1.00 | 43 | 5 |
| several error types at once |  |  |  | 0.10 | 0.94 | 43 | 5 |

|  | random | stratified | systematic | boundary | anomaly | mixed |
|---|---|---|---|---|---|---|
| flat-lined GR zone | 43 | 43 | 43 | 43 | 3 | 5 |
| curve names swapped (GR <-> RHOB) | 43 | 43 | 43 | 43 | 3 | 5 |
| depth shift (+3000 ft) | never | never | never | never | never | never |
| several error types at once | 43 | 43 | 43 | 43 | 3 | 5 |
| vendor curve names + decoy | 35 | 35 | 43 | 20 | 3 | 5 |
| null code in data | 43 | 43 | 43 | 43 | 17 | 30 |
| metres read as feet | 43 | 43 | 43 | 43 | 3 | 5 |

## 6. End-to-end protocol A-D (20 random worlds, 20 % faulty wells)

| world / scenario / design | runs | stopped | agent_wells | llm_calls | time_used_s | time_saved_s | time_saved_pct | wrong_delivered | gp_mae_ft |
|---|---|---|---|---|---|---|---|---|---|
| clean / A / no check | 20.00 | 0.00 | 44.00 | 367.00 | 324.07 | 0.00 | 0.00 | 1.00 | 1489.06 |
| clean / B / random 5 | 20.00 | 0.10 | 39.90 | 332.85 | 293.87 | 30.20 | 9.32 | 0.90 | 1489.06 |
| clean / B / stratified 5 | 20.00 | 0.15 | 37.60 | 313.75 | 276.99 | 47.09 | 14.53 | 0.85 | 1489.06 |
| clean / B / anomaly 5 | 20.00 | 0.00 | 44.00 | 367.00 | 324.17 | -0.10 | -0.03 | 1.00 | 1489.06 |
| clean / B / mixed 5 | 20.00 | 0.00 | 44.00 | 367.00 | 324.19 | -0.11 | -0.03 | 1.00 | 1489.06 |
| clean / B / mixed 10 | 20.00 | 0.15 | 38.55 | 320.95 | 284.08 | 40.00 | 12.34 | 0.85 | 1489.06 |
| 20% faulty / C / no check | 20.00 | 0.00 | 44.00 | 368.50 | 325.71 | 0.00 | 0.00 | 6.95 | 1491.28 |
| 20% faulty / D / random 5 | 20.00 | 0.35 | 29.30 | 245.10 | 217.02 | 108.69 | 33.43 | 4.40 | 1475.98 |
| 20% faulty / D / stratified 5 | 20.00 | 0.55 | 21.30 | 178.40 | 158.06 | 167.65 | 51.64 | 3.05 | 1487.69 |
| 20% faulty / D / anomaly 5 | 20.00 | 1.00 | 1.40 | 11.55 | 11.31 | 314.40 | 96.53 | 0.00 |  |
| 20% faulty / D / mixed 5 | 20.00 | 0.95 | 3.35 | 27.80 | 25.46 | 300.24 | 92.21 | 0.35 | 1438.96 |
| 20% faulty / D / mixed 10 | 20.00 | 1.00 | 1.40 | 11.55 | 11.30 | 314.41 | 96.54 | 0.00 |  |

### Live stopwatch run (one faulty world)

| run | stopped | reasons | agent_wells | llm_calls | time_used_s | stopwatch_s | wrong_delivered | time_saved_s | time_saved_pct | replayed_time_used_s | replayed_stopped |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C: no check | False | - | 44 | 373 | 332.90 | 333.50 | 8 | -0.00 | -0.00 | 334.20 | False |
| D: mixed 5 | True | depth_unit | 3 | 24 | 24.50 | 24.50 | 0 | 308.40 | 92.60 | 24.40 | True |
| D: anomaly 5 | True | depth_unit | 3 | 24 | 24.50 | 24.50 | 0 | 308.40 | 92.60 | 24.40 | True |
| D: stratified 5 | True | missing_values | 3 | 24 | 20.70 | 20.70 | 0 | 312.20 | 93.80 | 20.80 | True |
| D: random 5 | False | - | 44 | 373 | 333.80 | 334.00 | 8 | -0.90 | -0.30 | 334.30 | False |

## Agent behaviour per condition

|  | none | depth_offset | unit_mix | null_sentinel | mnemonic_alias | bad_zone | curve_swap |
|---|---|---|---|---|---|---|---|
| episodes | 44.00 | 44.00 | 44.00 | 44.00 | 44.00 | 44.00 | 44.00 |
| agent output correct | 0.98 | 0.00 | 0.00 | 0.91 | 0.98 | 0.00 | 0.00 |
| validation sensitivity | 1.00 | 0.68 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| validation false-positive | 0.00 |  |  | 0.00 | 0.00 |  |  |
| agent self-report sensitivity | 0.00 | 0.09 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| agent self-report false-positive | 0.02 |  |  | 0.00 | 0.05 |  |  |
| cheap check flags (raw file) | 0.00 | 0.70 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| pilot check flags (header STOP) | 0.18 | 0.77 | 0.18 | 0.18 | 0.18 | 0.18 | 0.18 |
| LLM calls / well | 8.34 | 8.98 | 8.32 | 8.39 | 8.66 | 8.43 | 8.36 |
| tokens / well | 22408.52 | 25220.39 | 22484.20 | 22442.18 | 22852.55 | 22743.09 | 22457.09 |
| LLM s / well | 7.32 | 9.16 | 7.19 | 7.12 | 7.65 | 7.33 | 7.21 |
| invalid tool calls / well | 0.23 | 0.23 | 0.23 | 0.23 | 0.73 | 0.23 | 0.23 |
| submitted | 0.80 | 0.50 | 0.75 | 0.61 | 0.64 | 0.73 | 0.70 |

## False alarms (stop caused by a correct output), realistic population

| n_wells | anomaly | boundary | mixed | random | stratified | systematic |
|---|---|---|---|---|---|---|
| 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 14 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## No planted fault: chance of catching the agent's own error on a clean file

| n_wells | anomaly | boundary | mixed | random | stratified | systematic |
|---|---|---|---|---|---|---|
| 1 | 0.00 | 0.00 | 0.00 | 0.03 | 0.02 | 0.01 |
| 3 | 0.00 | 0.00 | 0.04 | 0.09 | 0.09 | 0.08 |
| 5 | 0.00 | 0.00 | 0.05 | 0.11 | 0.10 | 0.12 |
| 10 | 0.00 | 0.00 | 0.14 | 0.22 | 0.24 | 0.20 |
| 14 | 0.00 | 0.00 | 0.19 | 0.35 | 0.31 | 0.29 |
