# Evaluation of the workflow validation: gpt-oss:20b

308 agent episodes; one well takes 6.4 s on average. Baselines: no validation, random sampling with a perfect check (theory), checking every well. Planted population: 44 wells.

## 1. Main metric: chance of catching the error vs wells sampled

Mean over the error types (planted population, bad wells placed anywhere). Rows = sampling strategy; columns = wells sampled; 'all' = every well is checked as soon as the agent has prepared it.

### 1 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (44) |
|---|---|---|---|---|---|---|
| random | 0.02 | 0.07 | 0.10 | 0.22 | 0.30 | 0.94 |
| stratified | 0.02 | 0.06 | 0.11 | 0.21 | 0.29 | 0.94 |
| systematic | 0.02 | 0.06 | 0.11 | 0.21 | 0.30 | 0.94 |
| boundary | 0.02 | 0.05 | 0.09 | 0.20 | 0.30 | 0.94 |
| anomaly | 0.21 | 0.94 | 0.94 | 0.94 | 0.94 | 0.94 |
| mixed | 0.21 | 0.26 | 0.94 | 0.94 | 0.94 | 0.94 |
| theory: random, perfect check | 0.02 | 0.07 | 0.11 | 0.23 | 0.32 | 1.00 |
| no validation | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### 2 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (44) |
|---|---|---|---|---|---|---|
| random | 0.04 | 0.11 | 0.21 | 0.36 | 0.51 | 0.98 |
| stratified | 0.04 | 0.13 | 0.19 | 0.38 | 0.51 | 0.98 |
| systematic | 0.04 | 0.13 | 0.20 | 0.35 | 0.49 | 0.98 |
| boundary | 0.04 | 0.12 | 0.18 | 0.37 | 0.49 | 0.98 |
| anomaly | 0.32 | 0.95 | 0.98 | 0.98 | 0.98 | 0.98 |
| mixed | 0.32 | 0.39 | 0.95 | 0.98 | 0.98 | 0.98 |
| theory: random, perfect check | 0.05 | 0.13 | 0.22 | 0.41 | 0.54 | 1.00 |
| no validation | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### 5 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (44) |
|---|---|---|---|---|---|---|
| random | 0.10 | 0.28 | 0.45 | 0.72 | 0.83 | 1.00 |
| stratified | 0.10 | 0.28 | 0.45 | 0.71 | 0.84 | 1.00 |
| systematic | 0.10 | 0.27 | 0.44 | 0.72 | 0.83 | 1.00 |
| boundary | 0.08 | 0.25 | 0.40 | 0.68 | 0.81 | 1.00 |
| anomaly | 0.50 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 |
| mixed | 0.50 | 0.58 | 0.97 | 1.00 | 1.00 | 1.00 |
| theory: random, perfect check | 0.11 | 0.31 | 0.47 | 0.74 | 0.87 | 1.00 |
| no validation | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### Per error type, 1 bad well, 5 wells sampled ('run wrong' = share of worlds where the agent's output is wrong)

|  | random | stratified | systematic | boundary | anomaly | mixed | run wrong |
|---|---|---|---|---|---|---|---|
| flat-lined GR zone | 0.11 | 0.12 | 0.10 | 0.11 | 1.00 | 1.00 | 1.00 |
| curve names swapped (GR <-> RHOB) | 0.12 | 0.11 | 0.11 | 0.14 | 1.00 | 1.00 | 1.00 |
| depth shift (+3000 ft) | 0.06 | 0.07 | 0.08 | 0.07 | 0.71 | 0.71 | 1.00 |
| several error types at once | 0.11 | 0.13 | 0.11 | 0.08 | 0.94 | 0.94 | 0.81 |
| vendor curve names + decoy | 0.10 | 0.13 | 0.12 | 0.07 | 1.00 | 1.00 | 0.88 |
| metres read as feet | 0.13 | 0.12 | 0.15 | 0.09 | 1.00 | 1.00 | 1.00 |

### Per error type, 1 bad well, 10 wells sampled ('run wrong' = share of worlds where the agent's output is wrong)

|  | random | stratified | systematic | boundary | anomaly | mixed | run wrong |
|---|---|---|---|---|---|---|---|
| flat-lined GR zone | 0.22 | 0.19 | 0.24 | 0.21 | 1.00 | 1.00 | 1.00 |
| curve names swapped (GR <-> RHOB) | 0.24 | 0.22 | 0.24 | 0.25 | 1.00 | 1.00 | 1.00 |
| depth shift (+3000 ft) | 0.17 | 0.15 | 0.18 | 0.15 | 0.71 | 0.71 | 1.00 |
| several error types at once | 0.22 | 0.19 | 0.22 | 0.22 | 0.94 | 0.94 | 0.81 |
| vendor curve names + decoy | 0.27 | 0.26 | 0.21 | 0.20 | 1.00 | 1.00 | 0.88 |
| metres read as feet | 0.22 | 0.22 | 0.20 | 0.21 | 1.00 | 1.00 | 1.00 |

### Realistic population (the agent's own error on a clean file is always present), 1 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (44) |
|---|---|---|---|---|---|---|
| random | 0.02 | 0.07 | 0.10 | 0.22 | 0.30 | 0.94 |
| stratified | 0.02 | 0.06 | 0.11 | 0.21 | 0.29 | 0.94 |
| systematic | 0.02 | 0.06 | 0.11 | 0.21 | 0.30 | 0.94 |
| boundary | 0.02 | 0.05 | 0.09 | 0.20 | 0.30 | 0.94 |
| anomaly | 0.21 | 0.94 | 0.94 | 0.94 | 0.94 | 0.94 |
| mixed | 0.21 | 0.26 | 0.94 | 0.94 | 0.94 | 0.94 |
| theory: random, perfect check | 0.02 | 0.07 | 0.11 | 0.23 | 0.32 | 1.00 |
| no validation | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### Realistic population (the agent's own error on a clean file is always present), 2 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (44) |
|---|---|---|---|---|---|---|
| random | 0.04 | 0.11 | 0.21 | 0.36 | 0.51 | 0.98 |
| stratified | 0.04 | 0.13 | 0.19 | 0.38 | 0.51 | 0.98 |
| systematic | 0.04 | 0.13 | 0.20 | 0.35 | 0.49 | 0.98 |
| boundary | 0.04 | 0.12 | 0.18 | 0.37 | 0.49 | 0.98 |
| anomaly | 0.32 | 0.95 | 0.98 | 0.98 | 0.98 | 0.98 |
| mixed | 0.32 | 0.39 | 0.95 | 0.98 | 0.98 | 0.98 |
| theory: random, perfect check | 0.05 | 0.13 | 0.22 | 0.41 | 0.54 | 1.00 |
| no validation | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## 2. Time wasted per faulty run (s) vs wells sampled

Time spent on a run that must be redone: until the stop when the error is caught, the whole run when it is missed.

### 1 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (44) |
|---|---|---|---|---|---|---|
| random | 250.00 | 239.00 | 230.00 | 205.00 | 192.00 | 137.00 |
| stratified | 250.00 | 239.00 | 230.00 | 208.00 | 194.00 | 138.00 |
| systematic | 250.00 | 241.00 | 228.00 | 207.00 | 192.00 | 139.00 |
| boundary | 251.00 | 242.00 | 233.00 | 210.00 | 191.00 | 137.00 |
| anomaly | 202.00 | 32.00 | 32.00 | 32.00 | 32.00 | 32.00 |
| mixed | 202.00 | 191.00 | 32.00 | 32.00 | 32.00 | 32.00 |
| no validation (whole run) | 255.00 | 255.00 | 255.00 | 255.00 | 255.00 | 255.00 |

### 2 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (44) |
|---|---|---|---|---|---|---|
| random | 247.00 | 229.00 | 206.00 | 174.00 | 147.00 | 96.00 |
| stratified | 246.00 | 226.00 | 211.00 | 170.00 | 146.00 | 96.00 |
| systematic | 245.00 | 226.00 | 209.00 | 179.00 | 151.00 | 95.00 |
| boundary | 245.00 | 228.00 | 213.00 | 174.00 | 152.00 | 97.00 |
| anomaly | 176.00 | 27.00 | 20.00 | 20.00 | 20.00 | 20.00 |
| mixed | 176.00 | 160.00 | 27.00 | 20.00 | 20.00 | 20.00 |
| no validation (whole run) | 256.00 | 256.00 | 256.00 | 256.00 | 256.00 | 256.00 |

### 5 bad well(s)

| strategy | 1 | 3 | 5 | 10 | 14 | all (44) |
|---|---|---|---|---|---|---|
| random | 233.00 | 189.00 | 151.00 | 93.00 | 73.00 | 50.00 |
| stratified | 234.00 | 188.00 | 150.00 | 95.00 | 70.00 | 49.00 |
| systematic | 232.00 | 191.00 | 154.00 | 93.00 | 74.00 | 48.00 |
| boundary | 237.00 | 197.00 | 163.00 | 103.00 | 79.00 | 48.00 |
| anomaly | 133.00 | 23.00 | 14.00 | 14.00 | 14.00 | 14.00 |
| mixed | 133.00 | 114.00 | 22.00 | 14.00 | 14.00 | 14.00 |
| no validation (whole run) | 259.00 | 259.00 | 259.00 | 259.00 | 259.00 | 259.00 |

## 3. Errors found before the workflow begins (pre-flight, no LLM), with their reasons

| error | wells | flagged before the workflow | reason given | reason correct | wrong agent outputs | of which not flagged before (left for the sample check) |
|---|---|---|---|---|---|---|
| clean file | 44 | 0.00 | - |  | 0 | 0 |
| depth shift (+3000 ft) | 44 | 0.70 | depth_shift (31) | 1.00 | 44 | 13 |
| metres read as feet | 44 | 1.00 | unit (44) | 1.00 | 44 | 0 |
| null code in data | 44 | 1.00 | null_code (44) | 1.00 | 0 | 0 |
| vendor curve names + decoy | 44 | 1.00 | curve_name (44) | 1.00 | 38 | 0 |
| flat-lined GR zone | 44 | 1.00 | flat_zone (44) | 1.00 | 44 | 0 |
| curve names swapped (GR <-> RHOB) | 44 | 1.00 | curve_name (44) | 1.00 | 44 | 0 |

### Sample check alone vs pre-flight gate + sample check (1 bad well, 5 wells sampled)

| error | caught before the workflow begins | P(catch), sample only (random 5) | P(catch), sample only (mixed 5) | P(catch), pre-flight + mixed 5 | time wasted s, sample only (mixed 5) | time wasted s, pre-flight + mixed 5 | time wasted s, no validation |
|---|---|---|---|---|---|---|---|
| depth shift (+3000 ft) | 0.71 | 0.06 | 0.71 | 0.71 | 82.64 | 74.14 | 254.10 |
| metres read as feet | 1.00 | 0.13 | 1.00 | 1.00 | 12.65 | 0.07 | 253.48 |
| null code in data |  |  |  |  |  |  |  |
| vendor curve names + decoy | 1.00 | 0.10 | 1.00 | 1.00 | 21.61 | 0.07 | 256.18 |
| flat-lined GR zone | 1.00 | 0.11 | 1.00 | 1.00 | 19.18 | 0.07 | 254.79 |
| curve names swapped (GR <-> RHOB) | 1.00 | 0.12 | 1.00 | 1.00 | 21.63 | 0.07 | 256.34 |
| several error types at once | 0.94 | 0.11 | 0.94 | 0.94 | 33.24 | 16.31 | 255.16 |

## 4. After the agent: is the reason given the true reason?

| error | wrong outputs | caught | reason correct | all true reasons named | true reasons | reasons given |
|---|---|---|---|---|---|---|
| depth shift (+3000 ft) | 44 | 31 | 1.00 | 1.00 | depth_shift (44) | depth_shift (31) |
| metres read as feet | 44 | 44 | 1.00 | 1.00 | unit (44) | unit (44) |
| vendor curve names + decoy | 38 | 38 | 1.00 | 1.00 | curve_name (38) | curve_name (38) |
| flat-lined GR zone | 44 | 44 | 1.00 | 1.00 | flat_zone (44) | flat_zone (44) |
| curve names swapped (GR <-> RHOB) | 44 | 44 | 1.00 | 0.89 | curve_name (44), interval (7) | curve_name (44), interval (2) |

## 5. Which errors are easy to miss (1 bad well; wells needed for a 90 % chance of catching it)

| error | agent output wrong | flagged before the workflow | validation catches wrong output | P(catch), random 5 | P(catch), mixed 5 | wells for 90 %, random | wells for 90 %, mixed |
|---|---|---|---|---|---|---|---|
| depth shift (+3000 ft) | 1.00 | 0.70 | 0.70 | 0.07 | 0.71 | never | never |
| metres read as feet | 1.00 | 1.00 | 1.00 | 0.12 | 1.00 | 44 | 5 |
| null code in data | 0.00 | 1.00 |  |  |  | never | never |
| vendor curve names + decoy | 0.86 | 1.00 | 1.00 | 0.11 | 1.00 | 44 | 5 |
| flat-lined GR zone | 1.00 | 1.00 | 1.00 | 0.13 | 1.00 | 44 | 5 |
| curve names swapped (GR <-> RHOB) | 1.00 | 1.00 | 1.00 | 0.10 | 1.00 | 44 | 5 |
| several error types at once |  |  |  | 0.12 | 0.95 | 44 | 5 |

|  | random | stratified | systematic | boundary | anomaly | mixed |
|---|---|---|---|---|---|---|
| flat-lined GR zone | 44 | 44 | 44 | 44 | 3 | 5 |
| curve names swapped (GR <-> RHOB) | 44 | 44 | 44 | 44 | 3 | 5 |
| depth shift (+3000 ft) | never | never | never | never | never | never |
| several error types at once | 44 | 44 | 44 | 44 | 3 | 5 |
| vendor curve names + decoy | 44 | 44 | 44 | 44 | 3 | 5 |
| null code in data | never | never | never | never | never | never |
| metres read as feet | 44 | 44 | 44 | 44 | 3 | 5 |

## 6. End-to-end protocol A-D (20 random worlds, 20 % faulty wells)

| world / scenario / design | runs | stopped | agent_wells | llm_calls | time_used_s | time_saved_s | time_saved_pct | wrong_delivered | gp_mae_ft |
|---|---|---|---|---|---|---|---|---|---|
| clean / A / no check | 20.00 | 0.00 | 44.00 | 405.00 | 254.03 | 0.00 | 0.00 | 0.00 | 1489.06 |
| clean / B / random 5 | 20.00 | 0.00 | 44.00 | 405.00 | 254.12 | -0.08 | -0.03 | 0.00 | 1489.06 |
| clean / B / stratified 5 | 20.00 | 0.00 | 44.00 | 405.00 | 254.11 | -0.07 | -0.03 | 0.00 | 1489.06 |
| clean / B / anomaly 5 | 20.00 | 0.00 | 44.00 | 405.00 | 254.13 | -0.10 | -0.04 | 0.00 | 1489.06 |
| clean / B / mixed 5 | 20.00 | 0.00 | 44.00 | 405.00 | 254.13 | -0.10 | -0.04 | 0.00 | 1489.06 |
| clean / B / mixed 10 | 20.00 | 0.00 | 44.00 | 405.00 | 254.12 | -0.08 | -0.03 | 0.00 | 1489.06 |
| 20% faulty / C / no check | 20.00 | 0.00 | 44.00 | 404.70 | 256.41 | 0.00 | 0.00 | 7.45 | 1491.28 |
| 20% faulty / D / random 5 | 20.00 | 0.35 | 29.35 | 270.10 | 170.77 | 85.64 | 33.00 | 4.70 | 1478.27 |
| 20% faulty / D / stratified 5 | 20.00 | 0.55 | 21.40 | 196.90 | 126.36 | 130.04 | 51.25 | 3.35 | 1510.68 |
| 20% faulty / D / anomaly 5 | 20.00 | 1.00 | 1.30 | 12.45 | 8.42 | 247.99 | 96.72 | 0.00 |  |
| 20% faulty / D / mixed 5 | 20.00 | 1.00 | 1.30 | 12.45 | 8.43 | 247.98 | 96.71 | 0.00 |  |
| 20% faulty / D / mixed 10 | 20.00 | 1.00 | 1.30 | 12.45 | 8.42 | 247.99 | 96.72 | 0.00 |  |

### Live stopwatch run (one faulty world)

| run | stopped | reasons | agent_wells | llm_calls | time_used_s | stopwatch_s | wrong_delivered | time_saved_s | time_saved_pct | replayed_time_used_s | replayed_stopped |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C: no check | False | - | 44 | 406 | 241.90 | 242.50 | 7 | -0.00 | -0.00 | 257.40 | False |
| D: mixed 5 | True | missing_values | 1 | 11 | 7.90 | 8.00 | 0 | 234.00 | 96.70 | 7.90 | True |
| D: anomaly 5 | True | missing_values | 1 | 11 | 5.90 | 5.90 | 0 | 236.00 | 97.60 | 7.90 | True |
| D: stratified 5 | True | curve_family | 3 | 29 | 16.90 | 17.00 | 0 | 225.00 | 93.00 | 15.10 | True |
| D: random 5 | False | - | 44 | 415 | 247.80 | 248.00 | 8 | -5.90 | -2.40 | 257.50 | False |

## Agent behaviour per condition

|  | none | depth_offset | unit_mix | null_sentinel | mnemonic_alias | bad_zone | curve_swap |
|---|---|---|---|---|---|---|---|
| episodes | 44.00 | 44.00 | 44.00 | 44.00 | 44.00 | 44.00 | 44.00 |
| agent output correct | 1.00 | 0.00 | 0.00 | 1.00 | 0.14 | 0.00 | 0.00 |
| validation sensitivity |  | 0.70 | 1.00 |  | 1.00 | 1.00 | 1.00 |
| validation false-positive | 0.00 |  |  | 0.00 | 0.00 |  |  |
| agent self-report sensitivity |  | 0.18 | 0.14 |  | 0.08 | 0.09 | 0.07 |
| agent self-report false-positive | 0.00 |  |  | 0.00 | 0.00 |  |  |
| cheap check flags (raw file) | 0.00 | 0.70 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| pilot check flags (header STOP) | 0.18 | 0.77 | 0.18 | 0.18 | 0.18 | 0.18 | 0.18 |
| LLM calls / well | 9.20 | 9.36 | 9.02 | 8.73 | 8.48 | 9.14 | 10.11 |
| tokens / well | 19709.05 | 20232.52 | 19205.48 | 18407.70 | 17408.16 | 19633.39 | 23152.59 |
| LLM s / well | 5.75 | 5.86 | 5.07 | 5.53 | 7.59 | 6.17 | 8.68 |
| invalid tool calls / well | 0.14 | 0.14 | 0.07 | 0.07 | 0.20 | 0.23 | 0.25 |
| submitted | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 0.93 |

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
| 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 14 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
