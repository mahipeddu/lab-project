# Results: Qwen3-4B-Instruct-2507

## Worker agent and detectors per condition

|  | none | depth_offset | unit_mix | null_sentinel | mnemonic_alias | bad_zone |
|---|---|---|---|---|---|---|
| episodes | 44.00 | 44.00 | 44.00 | 44.00 | 44.00 | 44.00 |
| agent output correct | 0.98 | 0.00 | 0.00 | 0.91 | 0.98 | 0.00 |
| validation sensitivity | 1.00 | 0.68 | 1.00 | 1.00 | 1.00 | 1.00 |
| validation false-positive | 0.00 |  |  | 0.00 | 0.00 |  |
| agent self-report sensitivity | 0.00 | 0.09 | 0.00 | 0.00 | 0.00 | 0.00 |
| agent self-report false-positive | 0.02 |  |  | 0.00 | 0.05 |  |
| cheap check flags (raw file) | 0.00 | 0.70 | 1.00 | 1.00 | 1.00 | 1.00 |
| pilot check flags (header STOP) | 0.18 | 0.77 | 0.18 | 0.18 | 0.18 | 0.18 |
| LLM calls / well | 8.34 | 8.98 | 8.32 | 8.39 | 8.66 | 8.43 |
| tokens / well | 22408.52 | 25220.39 | 22484.20 | 22442.18 | 22852.55 | 22743.09 |
| LLM s / well | 7.32 | 9.16 | 7.19 | 7.12 | 7.65 | 7.33 |
| invalid tool calls / well | 0.23 | 0.23 | 0.23 | 0.23 | 0.73 | 0.23 |
| submitted | 0.80 | 0.50 | 0.75 | 0.61 | 0.64 | 0.73 |

## P(stop | full run wrong), 1 planted bad well(s), placed anywhere

| fault | 3 anomaly | 3 boundary | 3 mixed | 3 random | 3 stratified | 3 systematic | 5 anomaly | 5 boundary | 5 mixed | 5 random | 5 stratified | 5 systematic | 10 anomaly | 10 boundary | 10 mixed | 10 random | 10 stratified | 10 systematic | run wrong  |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bad_zone | 1.00 | 0.05 | 0.10 | 0.05 | 0.06 | 0.05 | 1.00 | 0.11 | 1.00 | 0.11 | 0.13 | 0.16 | 1.00 | 0.22 | 1.00 | 0.24 | 0.20 | 0.22 | 1.00 |
| depth_offset | 0.70 | 0.02 | 0.41 | 0.06 | 0.06 | 0.05 | 0.70 | 0.05 | 0.70 | 0.08 | 0.10 | 0.06 | 0.70 | 0.15 | 0.70 | 0.17 | 0.13 | 0.16 | 1.00 |
| mnemonic_alias | 1.00 | 0.00 | 0.00 | 0.07 | 0.13 | 0.20 | 1.00 | 0.00 | 1.00 | 0.20 | 0.07 | 0.13 | 1.00 | 0.13 | 1.00 | 0.00 | 0.20 | 0.27 | 0.03 |
| null_sentinel | 1.00 | 0.00 | 0.36 | 0.03 | 0.03 | 0.05 | 1.00 | 0.05 | 1.00 | 0.13 | 0.21 | 0.10 | 1.00 | 0.21 | 1.00 | 0.28 | 0.33 | 0.26 | 0.08 |
| unit_mix | 1.00 | 0.08 | 0.54 | 0.07 | 0.07 | 0.06 | 1.00 | 0.08 | 1.00 | 0.10 | 0.12 | 0.11 | 1.00 | 0.24 | 1.00 | 0.22 | 0.25 | 0.25 | 1.00 |

## P(stop | full run wrong), 2 planted bad well(s), placed anywhere

| fault | 3 anomaly | 3 boundary | 3 mixed | 3 random | 3 stratified | 3 systematic | 5 anomaly | 5 boundary | 5 mixed | 5 random | 5 stratified | 5 systematic | 10 anomaly | 10 boundary | 10 mixed | 10 random | 10 stratified | 10 systematic | run wrong  |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bad_zone | 1.00 | 0.13 | 0.26 | 0.14 | 0.15 | 0.15 | 1.00 | 0.18 | 1.00 | 0.23 | 0.24 | 0.20 | 1.00 | 0.38 | 1.00 | 0.44 | 0.41 | 0.41 | 1.00 |
| depth_offset | 0.89 | 0.08 | 0.69 | 0.10 | 0.08 | 0.08 | 0.92 | 0.13 | 0.89 | 0.15 | 0.17 | 0.15 | 0.92 | 0.29 | 0.92 | 0.29 | 0.29 | 0.34 | 1.00 |
| mnemonic_alias | 1.00 | 0.00 | 0.04 | 0.04 | 0.00 | 0.00 | 1.00 | 0.00 | 1.00 | 0.23 | 0.04 | 0.00 | 1.00 | 0.04 | 1.00 | 0.23 | 0.27 | 0.38 | 0.05 |
| null_sentinel | 0.56 | 0.01 | 0.32 | 0.06 | 0.08 | 0.11 | 1.00 | 0.05 | 0.56 | 0.08 | 0.04 | 0.11 | 1.00 | 0.29 | 1.00 | 0.09 | 0.19 | 0.18 | 0.16 |
| unit_mix | 1.00 | 0.12 | 0.76 | 0.13 | 0.13 | 0.16 | 1.00 | 0.21 | 1.00 | 0.19 | 0.23 | 0.25 | 1.00 | 0.38 | 1.00 | 0.46 | 0.40 | 0.40 | 1.00 |

## P(stop | full run wrong), 5 planted bad well(s), placed anywhere

| fault | 3 anomaly | 3 boundary | 3 mixed | 3 random | 3 stratified | 3 systematic | 5 anomaly | 5 boundary | 5 mixed | 5 random | 5 stratified | 5 systematic | 10 anomaly | 10 boundary | 10 mixed | 10 random | 10 stratified | 10 systematic | run wrong  |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bad_zone | 1.00 | 0.33 | 0.53 | 0.29 | 0.31 | 0.34 | 1.00 | 0.48 | 1.00 | 0.49 | 0.46 | 0.47 | 1.00 | 0.75 | 1.00 | 0.75 | 0.72 | 0.74 | 1.00 |
| depth_offset | 0.99 | 0.18 | 0.84 | 0.23 | 0.24 | 0.24 | 0.99 | 0.32 | 0.99 | 0.33 | 0.34 | 0.36 | 0.99 | 0.58 | 0.99 | 0.56 | 0.60 | 0.62 | 1.00 |
| mnemonic_alias | 1.00 | 0.00 | 0.02 | 0.11 | 0.09 | 0.12 | 1.00 | 0.00 | 1.00 | 0.14 | 0.12 | 0.14 | 1.00 | 0.05 | 1.00 | 0.18 | 0.25 | 0.20 | 0.11 |
| null_sentinel | 0.38 | 0.01 | 0.28 | 0.11 | 0.08 | 0.06 | 0.75 | 0.09 | 0.43 | 0.13 | 0.15 | 0.15 | 1.00 | 0.36 | 0.76 | 0.20 | 0.29 | 0.24 | 0.31 |
| unit_mix | 1.00 | 0.32 | 0.97 | 0.29 | 0.29 | 0.30 | 1.00 | 0.48 | 1.00 | 0.48 | 0.46 | 0.49 | 1.00 | 0.78 | 1.00 | 0.76 | 0.76 | 0.74 | 1.00 |

## P(stop | full run wrong), 5 planted bad wells in one area

| fault | 3 anomaly | 3 boundary | 3 mixed | 3 random | 3 stratified | 3 systematic | 5 anomaly | 5 boundary | 5 mixed | 5 random | 5 stratified | 5 systematic | 10 anomaly | 10 boundary | 10 mixed | 10 random | 10 stratified | 10 systematic | run wrong  |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bad_zone | 1.00 | 0.31 | 0.57 | 0.29 | 0.32 | 0.32 | 1.00 | 0.49 | 1.00 | 0.47 | 0.56 | 0.45 | 1.00 | 0.72 | 1.00 | 0.75 | 0.79 | 0.79 | 1.00 |
| depth_offset | 0.95 | 0.14 | 0.82 | 0.25 | 0.25 | 0.27 | 0.99 | 0.24 | 0.95 | 0.33 | 0.42 | 0.39 | 0.99 | 0.46 | 0.99 | 0.61 | 0.59 | 0.62 | 1.00 |
| mnemonic_alias | 1.00 | 0.00 | 0.02 | 0.06 | 0.08 | 0.10 | 1.00 | 0.00 | 1.00 | 0.19 | 0.12 | 0.19 | 1.00 | 0.10 | 1.00 | 0.25 | 0.23 | 0.29 | 0.10 |
| null_sentinel | 0.36 | 0.03 | 0.34 | 0.08 | 0.10 | 0.10 | 0.58 | 0.05 | 0.39 | 0.11 | 0.12 | 0.19 | 1.00 | 0.29 | 0.66 | 0.28 | 0.26 | 0.22 | 0.24 |
| unit_mix | 1.00 | 0.29 | 0.97 | 0.32 | 0.34 | 0.31 | 1.00 | 0.45 | 1.00 | 0.47 | 0.54 | 0.51 | 1.00 | 0.70 | 1.00 | 0.74 | 0.79 | 0.78 | 1.00 |

## False alarms without planted faults (stop caused by a correct output)

| n_wells | anomaly | boundary | mixed | random | stratified | systematic |
|---|---|---|---|---|---|---|
| 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 14 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Without planted faults: P(stop caused by a real agent error)

| n_wells | anomaly | boundary | mixed | random | stratified | systematic |
|---|---|---|---|---|---|---|
| 1 | 0.00 | 0.00 | 0.00 | 0.03 | 0.04 | 0.03 |
| 3 | 0.00 | 0.00 | 0.03 | 0.09 | 0.09 | 0.07 |
| 5 | 0.00 | 0.00 | 0.05 | 0.11 | 0.13 | 0.11 |
| 10 | 0.00 | 0.00 | 0.12 | 0.22 | 0.22 | 0.21 |
| 14 | 0.00 | 0.00 | 0.19 | 0.35 | 0.35 | 0.34 |

## End-to-end protocol A-D (stratified sample of 5, 20 random worlds)

| scenario / world / validate_first | runs | aborted | agent_wells | llm_calls | tokens | llm_seconds | wrong_delivered | gp_mae_ft | gp_ci |
|---|---|---|---|---|---|---|---|---|---|
| A / clean / False | 20.00 | 0.00 | 44.00 | 367.00 | 985975.00 | 322.05 | 1.00 | 1489.06 | 0.83 |
| B / clean / True | 20.00 | 0.15 | 38.15 | 317.90 | 853937.45 | 279.00 | 0.85 | 1489.06 | 0.83 |
| C / 20% faulty / False | 20.00 | 0.00 | 44.00 | 368.75 | 991391.05 | 324.72 | 6.00 | 1500.67 | 0.85 |
| D / 20% faulty / True | 20.00 | 0.60 | 20.60 | 172.35 | 463989.35 | 152.11 | 2.40 | 1482.73 | 0.85 |
