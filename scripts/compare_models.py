"""Compare models side by side from their episode logs (main metric: time saved by stopping early).

    python scripts/compare_models.py results/episodes_Qwen3-4B-Instruct-2507.jsonl results/episodes_gpt-oss_20b.jsonl

Writes results/model_comparison.md and results/model_comparison_*.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import pandas as pd  # noqa: E402

from evagent import config as C, report  # noqa: E402
from evagent.experiment import EpisodeStore, episodes_frame, monte_carlo, reevaluate  # noqa: E402
from scripts.analyze import DESIGNS, md_table  # noqa: E402

AGENT_ROWS = ["agent output correct", "validation sensitivity", "validation false-positive", "agent self-report sensitivity",
              "LLM calls / well", "tokens / well", "LLM s / well", "invalid tool calls / well", "submitted"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--factorial-seeds", type=int, default=20)
    a = ap.parse_args()
    agent, time_ad, time_mc = {}, [], []
    for path in a.episodes:
        store = EpisodeStore(path)
        ep = episodes_frame(reevaluate(store.load()))
        model = ep.model.iloc[0]
        print(f"{model}: {len(ep)} episodes", flush=True)
        agent[model] = report.agent_table(ep)[AGENT_ROWS].T
        fs = report.factorial_summary(report.protocol_factorial(store, model, seeds=range(a.factorial_seeds), designs=DESIGNS))
        time_ad.append(fs[["stopped", "agent_wells", "time_used_s", "time_saved_s", "time_saved_pct", "wrong_delivered"]]
                       .assign(model=model).set_index("model", append=True))
        res, _ = monte_carlo(ep, reps=a.reps, exclude_natural=False)
        d = res[(res.placement == "random") & (res.n_bad.isin([1, 2, 5])) & (res.n_wells.isin([3, 5, 10]))]
        time_mc.append(d.groupby(["n_bad", "n_wells", "strategy"])["time_saved_pct"].mean().mul(100).round(0)
                       .unstack("strategy").assign(model=model).set_index("model", append=True))
    agent_t = pd.concat(agent, axis=1).round(2)
    ad = pd.concat(time_ad).sort_index(level=["world", "scenario", "design"], sort_remaining=False)
    mc = pd.concat(time_mc).sort_index()
    out = C.RESULTS_DIR
    agent_t.to_csv(out / "model_comparison_agent.csv")
    ad.to_csv(out / "model_comparison_time_AD.csv")
    mc.to_csv(out / "model_comparison_time_MC.csv")
    md = ["# Model comparison", "",
          "## Time saved by stopping early, scenarios A-D (20 random worlds; faulty = 20 % of wells with a planted fault)", "",
          md_table(ad), "",
          "## Time saved per faulty run (% of the run without check), Monte Carlo, all errors, bad wells placed anywhere", "",
          md_table(mc), "", "## Worker agent per condition", "", md_table(agent_t), ""]
    (out / "model_comparison.md").write_text("\n".join(md))
    pd.set_option("display.width", 250)
    print(ad.to_string())
    print(mc.to_string())
    print(agent_t.to_string())
    print(f"written to {out / 'model_comparison.md'}")


if __name__ == "__main__":
    main()
