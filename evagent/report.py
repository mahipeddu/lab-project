"""Tables and figures for the notebook and ``scripts/analyze.py``."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .experiment import pool, run_protocol
from .faults import FAULTS
from .sampling import SAMPLERS

COLORS = {"random": "#4C72B0", "stratified": "#8C8C8C", "systematic": "#55A868", "boundary": "#8172B2", "anomaly": "#DD8452",
          "mixed": "#C44E52"}


def agent_table(ep: pd.DataFrame) -> pd.DataFrame:
    """How the worker agent and each detector behave, per condition."""
    rows = []
    for cond in ["none"] + FAULTS:
        g = ep[ep.fault == cond]
        if g.empty:
            continue
        wrong, ok = g[g.output_wrong], g[~g.output_wrong]
        rows.append({
            "condition": cond, "episodes": len(g),
            "agent output correct": (~g.output_wrong).mean(),
            "validation sensitivity": wrong.blocked.mean() if len(wrong) else np.nan,
            "validation false-positive": ok.blocked.mean() if len(ok) else np.nan,
            "agent self-report sensitivity": wrong.self_flag.mean() if len(wrong) else np.nan,
            "agent self-report false-positive": ok.self_flag.mean() if len(ok) else np.nan,
            "cheap check flags (raw file)": g.p_cheap_flag.mean(),
            "pilot check flags (header STOP)": g.p_cheap_flag_pilot.mean(),
            "LLM calls / well": g.n_llm_calls.mean(), "tokens / well": g.total_tokens.mean(),
            "LLM s / well": g.llm_seconds.mean(), "invalid tool calls / well": g.n_invalid_calls.mean(),
            "submitted": (g.termination == "submitted").mean(),
        })
    return pd.DataFrame(rows).set_index("condition")


def error_breakdown(ep: pd.DataFrame) -> pd.DataFrame:
    """Which ground-truth errors the agent made, and which checks fired, per condition."""
    rows = []
    for cond, g in ep.groupby("fault"):
        errs = pd.Series([e.split("(")[0] for es in g.truth_errors for e in es]).value_counts()
        chks = pd.Series([c for cs in g.failed_checks for c in cs]).value_counts()
        rows.append({"condition": cond, "truth errors": dict(errs), "failed checks": dict(chks)})
    return pd.DataFrame(rows).set_index("condition")


def reproducibility_table(ep_ref: pd.DataFrame, ep_rep: pd.DataFrame) -> pd.DataFrame:
    """Agreement between the greedy run and repeated sampled runs (temperature > 0), per condition."""
    def sig(r):
        p = r["params"] or {}
        return json_key(p.get("depth_unit"), sorted(p.get("null_values") or []), p.get("curve_map"), p.get("top_ft"), p.get("bottom_ft"))
    ref = ep_ref.set_index(["well_id", "fault"])
    rows = []
    for cond, g in ep_rep.groupby("fault"):
        same_args, same_wrong, same_block, same_verdict = [], [], [], []
        for _, r in g.iterrows():
            if (r.well_id, cond) not in ref.index:
                continue
            b = ref.loc[(r.well_id, cond)]
            same_args.append(sig(r) == sig(b))
            same_wrong.append(r.output_wrong == b.output_wrong)
            same_block.append(r.blocked == b.blocked)
            same_verdict.append(r.agent_verdict == b.agent_verdict)
        rows.append({"condition": cond, "repeated episodes": len(same_args), "same harmonize arguments": np.mean(same_args),
                     "same ground truth (wrong/correct)": np.mean(same_wrong), "same gate decision": np.mean(same_block),
                     "same agent verdict": np.mean(same_verdict), "wrong rate (repeats)": g.output_wrong.mean(),
                     "wrong rate (greedy)": ref.loc[[(w, cond) for w in g.well_id.unique() if (w, cond) in ref.index]].output_wrong.mean()})
    return pd.DataFrame(rows).set_index("condition")


def json_key(*parts):
    import json
    return json.dumps(parts, sort_keys=True, default=str)


def plot_detection(res: pd.DataFrame, placement: str = "random", n_bad=(1, 2, 5, 10), faults=FAULTS, metric="detection_rate"):
    """metric='detection_rate': P(stop | the full run would deliver a wrong output);
    'p_detect_injected': P(a planted-fault well is in the sample and is flagged), as in pilot v2."""
    import matplotlib.pyplot as plt
    faults = [f for f in faults if f in set(res.fault)]
    fig, axes = plt.subplots(len(faults), len(n_bad), figsize=(3.3 * len(n_bad), 2.6 * len(faults)), sharey=True, squeeze=False)
    for r, f in enumerate(faults):
        for c, K in enumerate(n_bad):
            ax = axes[r, c]
            d = res[(res.fault == f) & (res.placement == placement) & (res.n_bad == K)]
            if d.empty:
                ax.axis("off")
                continue
            b = d[d.strategy == "random"]
            ax.plot(b.n_wells, b.baseline, "k--", lw=1, label="theory (random, perfect check)")
            for s in SAMPLERS:
                x = d[d.strategy == s]
                ax.plot(x.n_wells, x[metric], marker="o", ms=3, lw=1.4, color=COLORS[s], label=s)
            ax.set_ylim(-0.03, 1.03)
            ax.set_xticks(sorted(d.n_wells.unique()))
            pf = d["p_faulty_world"].mean()
            ax.set_title(f"{f} | {K} planted" + ("" if pf > 0.995 else f" | run wrong in {pf:.0%}"), fontsize=8.5)
            if r == len(faults) - 1:
                ax.set_xlabel("wells checked")
            if c == 0:
                ax.set_ylabel("P(stop | run wrong)" if metric == "detection_rate" else "P(catch planted)")
            ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle(f"Does validating the agent on a sample stop a faulty full run? (planted faults placed: {placement}; "
                 f"N = {int(res.N.dropna().iloc[0])} wells)", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_tradeoff(res: pd.DataFrame, n_bad: int = 2, placement: str = "random"):
    import matplotlib.pyplot as plt
    d = res[(res.n_bad == n_bad) & (res.placement == placement)]
    agg = d.groupby(["strategy", "n_wells"])[["validation_cost_share", "detection_rate"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for s in SAMPLERS:
        x = agg[agg.strategy == s]
        ax.plot(100 * x.validation_cost_share, x.detection_rate, marker="o", color=COLORS[s], label=s)
        for _, r in x.iterrows():
            ax.annotate(int(r.n_wells), (100 * r.validation_cost_share, r.detection_rate), fontsize=7, xytext=(3, -8), textcoords="offset points")
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 30]))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("validation cost (% of the full run's LLM tokens, log scale)")
    ax.set_ylabel("P(stop | run wrong), mean over faults")
    ax.set_title(f"Cost vs detection ({n_bad} bad wells, placed {placement}); labels = wells checked", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def summary_table(res: pd.DataFrame, n_bad: int, placement: str = "random", sizes=(3, 5, 10), value="detection_rate") -> pd.DataFrame:
    d = res[(res.n_bad == n_bad) & (res.placement == placement) & (res.n_wells.isin(sizes))]
    t = d.pivot_table(index="fault", columns=["n_wells", "strategy"], values=value, dropna=False)
    t["run wrong"] = d.groupby("fault")["p_faulty_world"].mean()
    return t.round(2)


def false_alarm_table(res: pd.DataFrame, value: str = "false_alarm_rate") -> pd.DataFrame:
    """value='false_alarm_rate': stop caused by a correct output; 'p_catch_agent_error': stop caused by a
    real agent error on clean data (only non-zero when the population keeps the agent's own errors)."""
    d = res[res.fault == "none"]
    return d.pivot(index="n_wells", columns="strategy", values=value).round(3)


def protocol_factorial(store, model_name: str, *, share_bad: float = 0.2, seeds=range(20), strategy="stratified", n=5,
                       faults=FAULTS) -> pd.DataFrame:
    """Scenarios A-D of the first notebook, now with the real agent (episodes replayed from the store)."""
    from .experiment import reevaluate
    wells = list(pool())
    index = {store.key(r): r for r in reevaluate(store.load())}
    rows = []
    for seed in seeds:
        rng = np.random.default_rng([seed, 7])
        bad = rng.choice(len(wells), size=int(round(share_bad * len(wells))), replace=False)
        faulty = {w: "none" for w in wells}
        for i in bad:
            faulty[wells[i]] = faults[rng.integers(len(faults))]
        clean = {w: "none" for w in wells}
        for scen, world, val in [("A", clean, False), ("B", clean, True), ("C", faulty, False), ("D", faulty, True)]:
            r = run_protocol(world, strategy=strategy, n=n, validate_first=val, store=store, model_name=model_name, seed=seed,
                             index=index)
            rows.append({"scenario": scen, "seed": seed, "validate_first": val, "world": "clean" if world is clean else f"{share_bad:.0%} faulty",
                         "aborted": r["aborted"], "agent wells": r["cost"]["n_agent_wells"], "LLM calls": r["cost"]["n_llm_calls"],
                         "tokens": r["cost"]["tokens"], "LLM seconds": r["cost"]["llm_seconds"],
                         "wrong outputs delivered": (0 if r["aborted"] else r["n_wrong_outputs"]),
                         "GP MAE ft": r.get("gp_mae_ft", np.nan), "GP 95% CI coverage": r.get("gp_ci_coverage", np.nan),
                         "stop reasons": ",".join(r["gate"]["reasons"])})
    return pd.DataFrame(rows)


def factorial_summary(fx: pd.DataFrame) -> pd.DataFrame:
    g = fx.groupby(["scenario", "world", "validate_first"])
    out = g.agg(runs=("seed", "size"), aborted=("aborted", "mean"), agent_wells=("agent wells", "mean"),
                llm_calls=("LLM calls", "mean"), tokens=("tokens", "mean"), llm_seconds=("LLM seconds", "mean"),
                wrong_delivered=("wrong outputs delivered", "mean"),
                gp_mae_ft=("GP MAE ft", "mean"), gp_ci=("GP 95% CI coverage", "mean"))
    return out.round(3)
