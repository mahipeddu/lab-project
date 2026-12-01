"""Build every table and figure from a stored episode log.

    python scripts/analyze.py results/episodes_Qwen3-4B-Instruct-2507.jsonl

Writes CSV and PNG files next to the log, in results/<model>/.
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

from evagent.experiment import EpisodeStore, episodes_frame, monte_carlo, reevaluate  # noqa: E402
from evagent import report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--factorial-seeds", type=int, default=20)
    ap.add_argument("--no-reevaluate", action="store_true", help="use the validation stored with each episode")
    a = ap.parse_args()
    store = EpisodeStore(a.episodes)
    records = store.load()
    if not a.no_reevaluate:
        records = reevaluate(records)
    ep = episodes_frame(records)
    model = ep.model.iloc[0]
    out = Path(a.episodes).parent / model
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)

    t = report.agent_table(ep)
    t.to_csv(out / "agent_table.csv")
    print("== Worker agent and detectors, per condition ==")
    print(t.round(2).T.to_string())
    print(report.error_breakdown(ep).to_string())

    summary = {"model": model, "episodes": len(ep)}
    results = {}
    for excl in (True, False):
        tag = "planted" if excl else "all_errors"
        t0 = time.time()
        res, pop = monte_carlo(ep, reps=a.reps, exclude_natural=excl)
        results[tag] = res
        res.to_csv(out / f"montecarlo_{tag}.csv", index=False)
        summary[f"population_{tag}"] = len(pop)
        print(f"\n== Monte Carlo ({tag}): population {len(pop)} wells, {time.time() - t0:.0f}s ==")
        for K in (1, 2, 5):
            print(f"\nP(catch) with {K} bad well(s), placed anywhere")
            print(report.summary_table(res, K).to_string())
        print("\nFalse alarms on worlds without planted faults (stop caused by a correct output)")
        print(report.false_alarm_table(res).to_string())
        if not excl:
            print("\nWorlds without planted faults: P(stop caused by a real agent error)")
            print(report.false_alarm_table(res, "p_catch_agent_error").to_string())
        for placement in ("random", "one_area"):
            fig = report.plot_detection(res, placement)
            fig.savefig(out / f"detection_{tag}_{placement}.png", dpi=130)
        report.plot_tradeoff(res).savefig(out / f"tradeoff_{tag}.png", dpi=130)

    fx = report.protocol_factorial(store, model, seeds=range(a.factorial_seeds))
    fx.to_csv(out / "protocol_factorial.csv", index=False)
    fs = report.factorial_summary(fx)
    fs.to_csv(out / "protocol_factorial_summary.csv")
    print("\n== End-to-end protocol (A-D, real agent, stratified sample of 5) ==")
    print(fs.to_string())
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    write_markdown(out, model, t, results, fs)
    print(f"\nwritten to {out}")


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional 'tabulate' dependency."""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [" ".join(str(c) for c in col) for col in df.columns]
    idx_name = " / ".join(str(n) for n in df.index.names if n) or ""
    rows = [[idx_name] + [str(c) for c in df.columns]]
    for i, r in df.iterrows():
        key = " / ".join(map(str, i)) if isinstance(i, tuple) else str(i)
        rows.append([key] + ["" if pd.isna(v) else (f"{v:.2f}" if isinstance(v, float) else str(v)) for v in r])
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def write_markdown(out, model, agent_t, results, fs):
    """results.md: the key tables of the run, ready to quote in the report."""
    res_p = results["planted"]
    res_a = results["all_errors"]
    lines = [f"# Results: {model}", "", "## Worker agent and detectors per condition", "", md_table(agent_t.round(2).T), ""]
    for K in (1, 2, 5):
        lines += [f"## P(stop | full run wrong), {K} planted bad well(s), placed anywhere", "",
                  md_table(report.summary_table(res_p, K)), ""]
    lines += ["## P(stop | full run wrong), 5 planted bad wells in one area", "", md_table(report.summary_table(res_p, 5, "one_area")), "",
              "## False alarms without planted faults (stop caused by a correct output)", "", md_table(report.false_alarm_table(res_a)), "",
              "## Without planted faults: P(stop caused by a real agent error)", "",
              md_table(report.false_alarm_table(res_a, "p_catch_agent_error")), "",
              "## End-to-end protocol A-D (stratified sample of 5, 20 random worlds)", "", md_table(fs), ""]
    (out / "results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
