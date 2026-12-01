# Model comparison

## Time saved by stopping early, scenarios A-D (20 random worlds; faulty = 20 % of wells with a planted fault)

| world / scenario / design / model | stopped | agent_wells | time_used_s | time_saved_s | time_saved_pct | wrong_delivered |
|---|---|---|---|---|---|---|
| 20% faulty / C / no check / Qwen3-4B-Instruct-2507 | 0.00 | 44.00 | 325.59 | 0.00 | 0.00 | 6.95 |
| 20% faulty / C / no check / gpt-oss:20b | 0.00 | 44.00 | 256.30 | 0.00 | 0.00 | 7.45 |
| 20% faulty / D / anomaly 5 / Qwen3-4B-Instruct-2507 | 1.00 | 1.40 | 11.29 | 314.30 | 96.54 | 0.00 |
| 20% faulty / D / anomaly 5 / gpt-oss:20b | 1.00 | 1.30 | 8.41 | 247.88 | 96.72 | 0.00 |
| 20% faulty / D / mixed 10 / Qwen3-4B-Instruct-2507 | 1.00 | 1.40 | 11.29 | 314.30 | 96.54 | 0.00 |
| 20% faulty / D / mixed 10 / gpt-oss:20b | 1.00 | 1.30 | 8.41 | 247.88 | 96.72 | 0.00 |
| 20% faulty / D / mixed 5 / Qwen3-4B-Instruct-2507 | 0.95 | 3.35 | 25.45 | 300.14 | 92.21 | 0.35 |
| 20% faulty / D / mixed 5 / gpt-oss:20b | 1.00 | 1.30 | 8.41 | 247.88 | 96.72 | 0.00 |
| 20% faulty / D / random 5 / Qwen3-4B-Instruct-2507 | 0.35 | 29.30 | 216.91 | 108.68 | 33.44 | 4.40 |
| 20% faulty / D / random 5 / gpt-oss:20b | 0.35 | 29.35 | 170.67 | 85.62 | 33.01 | 4.70 |
| 20% faulty / D / stratified 5 / Qwen3-4B-Instruct-2507 | 0.55 | 21.30 | 157.98 | 167.61 | 51.65 | 3.05 |
| 20% faulty / D / stratified 5 / gpt-oss:20b | 0.55 | 21.40 | 126.28 | 130.01 | 51.26 | 3.35 |
| clean / A / no check / Qwen3-4B-Instruct-2507 | 0.00 | 44.00 | 323.95 | 0.00 | 0.00 | 1.00 |
| clean / A / no check / gpt-oss:20b | 0.00 | 44.00 | 253.89 | 0.00 | 0.00 | 0.00 |
| clean / B / anomaly 5 / Qwen3-4B-Instruct-2507 | 0.00 | 44.00 | 324.02 | -0.07 | -0.02 | 1.00 |
| clean / B / anomaly 5 / gpt-oss:20b | 0.00 | 44.00 | 253.97 | -0.08 | -0.03 | 0.00 |
| clean / B / mixed 10 / Qwen3-4B-Instruct-2507 | 0.15 | 38.55 | 283.95 | 40.00 | 12.35 | 0.85 |
| clean / B / mixed 10 / gpt-oss:20b | 0.00 | 44.00 | 253.97 | -0.08 | -0.03 | 0.00 |
| clean / B / mixed 5 / Qwen3-4B-Instruct-2507 | 0.00 | 44.00 | 324.02 | -0.08 | -0.02 | 1.00 |
| clean / B / mixed 5 / gpt-oss:20b | 0.00 | 44.00 | 253.97 | -0.08 | -0.03 | 0.00 |
| clean / B / random 5 / Qwen3-4B-Instruct-2507 | 0.10 | 39.90 | 293.77 | 30.18 | 9.32 | 0.90 |
| clean / B / random 5 / gpt-oss:20b | 0.00 | 44.00 | 253.96 | -0.07 | -0.03 | 0.00 |
| clean / B / stratified 5 / Qwen3-4B-Instruct-2507 | 0.15 | 37.60 | 276.87 | 47.08 | 14.53 | 0.85 |
| clean / B / stratified 5 / gpt-oss:20b | 0.00 | 44.00 | 253.97 | -0.08 | -0.03 | 0.00 |

## Time saved per faulty run (% of the run without check), Monte Carlo, all errors, bad wells placed anywhere

| n_bad / n_wells / model | anomaly | boundary | mixed | random | stratified | systematic |
|---|---|---|---|---|---|---|
| 1 / 3 / Qwen3-4B-Instruct-2507 | 58.00 | 4.00 | 21.00 | 11.00 | 11.00 | 10.00 |
| 1 / 3 / gpt-oss:20b | 87.00 | 5.00 | 24.00 | 7.00 | 6.00 | 5.00 |
| 1 / 5 / Qwen3-4B-Instruct-2507 | 58.00 | 6.00 | 60.00 | 18.00 | 17.00 | 16.00 |
| 1 / 5 / gpt-oss:20b | 87.00 | 9.00 | 87.00 | 10.00 | 11.00 | 10.00 |
| 1 / 10 / Qwen3-4B-Instruct-2507 | 59.00 | 13.00 | 62.00 | 29.00 | 28.00 | 30.00 |
| 1 / 10 / gpt-oss:20b | 87.00 | 19.00 | 87.00 | 20.00 | 18.00 | 19.00 |
| 2 / 3 / Qwen3-4B-Instruct-2507 | 64.00 | 7.00 | 32.00 | 14.00 | 15.00 | 16.00 |
| 2 / 3 / gpt-oss:20b | 89.00 | 10.00 | 37.00 | 11.00 | 12.00 | 12.00 |
| 2 / 5 / Qwen3-4B-Instruct-2507 | 65.00 | 12.00 | 65.00 | 22.00 | 21.00 | 21.00 |
| 2 / 5 / gpt-oss:20b | 92.00 | 17.00 | 90.00 | 19.00 | 17.00 | 17.00 |
| 2 / 10 / Qwen3-4B-Instruct-2507 | 66.00 | 22.00 | 68.00 | 39.00 | 38.00 | 35.00 |
| 2 / 10 / gpt-oss:20b | 92.00 | 32.00 | 92.00 | 32.00 | 33.00 | 30.00 |
| 5 / 3 / Qwen3-4B-Instruct-2507 | 70.00 | 17.00 | 47.00 | 24.00 | 25.00 | 23.00 |
| 5 / 3 / gpt-oss:20b | 92.00 | 23.00 | 58.00 | 26.00 | 26.00 | 24.00 |
| 5 / 5 / Qwen3-4B-Instruct-2507 | 72.00 | 27.00 | 72.00 | 37.00 | 36.00 | 36.00 |
| 5 / 5 / gpt-oss:20b | 95.00 | 37.00 | 93.00 | 40.00 | 40.00 | 40.00 |
| 5 / 10 / Qwen3-4B-Instruct-2507 | 73.00 | 43.00 | 74.00 | 55.00 | 56.00 | 53.00 |
| 5 / 10 / gpt-oss:20b | 95.00 | 58.00 | 95.00 | 63.00 | 64.00 | 63.00 |

## Worker agent per condition

|  | Qwen3-4B-Instruct-2507 none | Qwen3-4B-Instruct-2507 depth_offset | Qwen3-4B-Instruct-2507 unit_mix | Qwen3-4B-Instruct-2507 null_sentinel | Qwen3-4B-Instruct-2507 mnemonic_alias | Qwen3-4B-Instruct-2507 bad_zone | Qwen3-4B-Instruct-2507 curve_swap | gpt-oss:20b none | gpt-oss:20b depth_offset | gpt-oss:20b unit_mix | gpt-oss:20b null_sentinel | gpt-oss:20b mnemonic_alias | gpt-oss:20b bad_zone | gpt-oss:20b curve_swap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agent output correct | 0.98 | 0.00 | 0.00 | 0.91 | 0.98 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 | 0.14 | 0.00 | 0.00 |
| validation sensitivity | 1.00 | 0.68 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |  | 0.70 | 1.00 |  | 1.00 | 1.00 | 1.00 |
| validation false-positive | 0.00 |  |  | 0.00 | 0.00 |  |  | 0.00 |  |  | 0.00 | 0.00 |  |  |
| agent self-report sensitivity | 0.00 | 0.09 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |  | 0.18 | 0.14 |  | 0.08 | 0.09 | 0.07 |
| LLM calls / well | 8.34 | 8.98 | 8.32 | 8.39 | 8.66 | 8.43 | 8.36 | 9.20 | 9.36 | 9.02 | 8.73 | 8.48 | 9.14 | 10.11 |
| tokens / well | 22408.52 | 25220.39 | 22484.20 | 22442.18 | 22852.55 | 22743.09 | 22457.09 | 19709.05 | 20232.52 | 19205.48 | 18407.70 | 17408.16 | 19633.39 | 23152.59 |
| LLM s / well | 7.32 | 9.16 | 7.19 | 7.12 | 7.65 | 7.33 | 7.21 | 5.75 | 5.86 | 5.07 | 5.53 | 7.59 | 6.17 | 8.68 |
| invalid tool calls / well | 0.23 | 0.23 | 0.23 | 0.23 | 0.73 | 0.23 | 0.23 | 0.14 | 0.14 | 0.07 | 0.07 | 0.20 | 0.23 | 0.25 |
| submitted | 0.80 | 0.50 | 0.75 | 0.61 | 0.64 | 0.73 | 0.70 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 0.93 |
