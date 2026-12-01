"""Evaluate the workflow validation from a stored episode log: every table and figure.

    python scripts/analyze.py results/episodes_Qwen3-4B-Instruct-2507.jsonl

Writes CSV, PNG and results.md into results/<model>/. The evaluation follows these priorities:

1. main metric: wells sampled vs chance of catching the error (baselines: no validation, random sampling theory,
   checking every well);
2. time wasted on a faulty run vs wells sampled;
3. errors found before the workflow begins (pre-flight), with their reasons;
4. are the reasons given by the validation the true reasons?
5. which errors are easy to miss (and how many wells are needed to catch them);
6. end-to-end protocol A-D and the live stopwatch run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import pandas as pd  # noqa: E402

from evagent import config as C, report  # noqa: E402
from evagent.experiment import EpisodeStore, MIXED, episodes_frame, fixed_costs, monte_carlo, reevaluate  # noqa: E402
from evagent.faults import FAULTS  # noqa: E402

DESIGNS = (("random", 5), ("stratified", 5), ("anomaly", 5), ("mixed", 5), ("mixed", 10))
FINE_SIZES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 17, 20, 25, 30, 35)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--factorial-seeds", type=int, default=20)
    ap.add_argument("--no-reevaluate", action="store_true", help="use the validation stored with each episode")
    a = ap.parse_args()
    store = EpisodeStore(a.episodes)
    records = store.load() if a.no_reevaluate else reevaluate(store.load())
    ep = episodes_frame(records)
    model = ep.model.iloc[0]
    out = Path(a.episodes).parent / C.model_tag(model)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    summary = {"model": model, "episodes": len(ep), "conditions": sorted(ep.fault.unique()),
               "fixed_costs": fixed_costs(), "mean_well_seconds": float(ep.wall_seconds.mean())}
    T = {}

    # 1-2. main metric and time wasted (planted population: only the planted error types; + realistic population)
    res = {}
    for excl, tag in ((True, "planted"), (False, "all_errors")):
        t0 = time.time()
        res[tag], pop = monte_carlo(ep, reps=a.reps, exclude_natural=excl, faults=FAULTS + [MIXED])
        res[tag].to_csv(out / f"montecarlo_{tag}.csv", index=False)
        summary[f"population_{tag}"] = len(pop)
        print(f"Monte Carlo ({tag}, {len(pop)} wells): {time.time() - t0:.0f}s", flush=True)
        for placement in ("random", "one_area"):
            report.plot_catch_vs_samples(res[tag], placement).savefig(out / f"catch_vs_samples_{tag}_{placement}.png", dpi=130)
            report.plot_time_wasted(res[tag], placement).savefig(out / f"time_wasted_{tag}_{placement}.png", dpi=130)
            report.plot_detection(res[tag], placement, faults=FAULTS + [MIXED]).savefig(out / f"detection_{tag}_{placement}.png", dpi=110)
            report.plot_time_saved(res[tag], placement).savefig(out / f"time_saved_{tag}_{placement}.png", dpi=130)
    rp = res["planted"]
    T["catch"] = {K: report.metric_by_n(rp, K) for K in (1, 2, 5)}
    T["catch_per_error"] = {n: report.per_error_at(rp, n) for n in (5, 10)}
    T["wasted"] = {K: report.metric_by_n(rp, K, "time_wasted_s") for K in (1, 2, 5)}
    T["catch_realistic"] = {K: report.metric_by_n(res["all_errors"], K) for K in (1, 2)}
    T["false_alarms"] = report.false_alarm_table(res["all_errors"])
    T["agent_error_catch"] = report.false_alarm_table(res["all_errors"], "p_catch_agent_error")
    T["preflight_gate"] = preflight_gate_table(rp)

    # 3-4. before the workflow, and reasons
    T["preflight"] = report.preflight_table(ep)
    T["reasons"] = report.reason_table(ep)

    # 5. easy to miss: fine grid of sample sizes, 1 bad well
    t0 = time.time()
    fine, _ = monte_carlo(ep, reps=a.reps, exclude_natural=True, faults=FAULTS + [MIXED], n_bad=(1, 2),
                          placements=("random",), sizes=FINE_SIZES, with_coverage=False)
    fine.to_csv(out / "montecarlo_fine.csv", index=False)
    print(f"fine grid: {time.time() - t0:.0f}s", flush=True)
    T["samples_needed"] = report.samples_needed(fine, 0.9, 1)
    T["easy_to_miss"] = report.easy_to_miss(fine, ep)

    # 6. protocol A-D (replayed) + agent behaviour
    fx = report.protocol_factorial(store, model, seeds=range(a.factorial_seeds), designs=DESIGNS)
    fx.to_csv(out / "protocol_factorial.csv", index=False)
    T["protocol"] = report.factorial_summary(fx)
    T["agent"] = report.agent_table(ep)
    live = out / "live_protocol.json"
    T["live"] = pd.DataFrame(json.loads(live.read_text())["summary"]).set_index("run") if live.exists() else None

    for k, v in T.items():
        for kk, vv in (v.items() if isinstance(v, dict) else [(None, v)]):
            if vv is not None:
                vv.to_csv(out / f"table_{k}{'' if kk is None else '_K' + str(kk)}.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    write_markdown(out, model, T, summary)
    print((out / "results.md").read_text())


def preflight_gate_table(res: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Sample check alone vs pre-flight gate + sample check (1 bad well, placed anywhere, n wells sampled)."""
    d = res[(res.placement == "random") & (res.n_bad == 1) & (res.n_wells == n) & (res.fault != "none")]
    rows = []
    for f, g in d.groupby("fault", sort=False):
        g = g.set_index("strategy")
        rows.append({"error": report.LABEL.get(f, f),
                     "caught before the workflow begins": g.p_caught_before_workflow.iloc[0],
                     f"P(catch), sample only (random {n})": g.loc["random", "detection_rate"],
                     f"P(catch), sample only (mixed {n})": g.loc["mixed", "detection_rate"],
                     f"P(catch), pre-flight + mixed {n}": g.loc["mixed", "detection_rate_preflight"],
                     f"time wasted s, sample only (mixed {n})": g.loc["mixed", "time_wasted_s"],
                     f"time wasted s, pre-flight + mixed {n}": g.loc["mixed", "time_wasted_preflight_s"],
                     "time wasted s, no validation": g.loc["mixed", "time_full_s"]})
    return pd.DataFrame(rows).set_index("error")


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional 'tabulate' dependency."""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [" ".join(str(c) for c in col) for col in df.columns]
    idx_name = " / ".join(str(n) for n in df.index.names if n) or ""
    rows = [[idx_name] + [str(c) for c in df.columns]]
    def fmt(v):
        if isinstance(v, (list, tuple, set)):
            return ", ".join(map(str, v)) or "-"
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return ""
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    for i, r in df.iterrows():
        key = " / ".join(map(str, i)) if isinstance(i, tuple) else str(i)
        rows.append([key] + [fmt(v) for v in r])
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def write_markdown(out, model, T, summary):
    L = [f"# Evaluation of the workflow validation: {model}", "",
         f"{summary['episodes']} agent episodes; one well takes {summary['mean_well_seconds']:.1f} s on average. "
         f"Baselines: no validation, random sampling with a perfect check (theory), checking every well. "
         f"Planted population: {summary.get('population_planted')} wells.", ""]
    L += ["## 1. Main metric: chance of catching the error vs wells sampled", "",
          "Mean over the error types (planted population, bad wells placed anywhere). Rows = sampling strategy; columns = "
          "wells sampled; 'all' = every well is checked as soon as the agent has prepared it.", ""]
    for K, t in T["catch"].items():
        L += [f"### {K} bad well(s)", "", md_table(t), ""]
    for n, t in T["catch_per_error"].items():
        L += [f"### Per error type, 1 bad well, {n} wells sampled ('run wrong' = share of worlds where the agent's output is wrong)",
              "", md_table(t), ""]
    for K, t in T["catch_realistic"].items():
        L += [f"### Realistic population (the agent's own error on a clean file is always present), {K} bad well(s)", "",
              md_table(t), ""]
    L += ["## 2. Time wasted per faulty run (s) vs wells sampled", "",
          "Time spent on a run that must be redone: until the stop when the error is caught, the whole run when it is missed.", ""]
    for K, t in T["wasted"].items():
        L += [f"### {K} bad well(s)", "", md_table(t), ""]
    L += ["## 3. Errors found before the workflow begins (pre-flight, no LLM), with their reasons", "", md_table(T["preflight"]), "",
          "### Sample check alone vs pre-flight gate + sample check (1 bad well, 5 wells sampled)", "", md_table(T["preflight_gate"]), "",
          "## 4. After the agent: is the reason given the true reason?", "", md_table(T["reasons"]), "",
          "## 5. Which errors are easy to miss (1 bad well; wells needed for a 90 % chance of catching it)", "",
          md_table(T["easy_to_miss"]), "", md_table(T["samples_needed"]), "",
          "## 6. End-to-end protocol A-D (20 random worlds, 20 % faulty wells)", "", md_table(T["protocol"]), ""]
    if T["live"] is not None:
        L += ["### Live stopwatch run (one faulty world)", "", md_table(T["live"]), ""]
    L += ["## Agent behaviour per condition", "", md_table(T["agent"].round(2).T), "",
          "## False alarms (stop caused by a correct output), realistic population", "", md_table(T["false_alarms"]), "",
          "## No planted fault: chance of catching the agent's own error on a clean file", "", md_table(T["agent_error_catch"]), ""]
    (out / "results.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
