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
            d = res[(res.fault == f) & (res.placement == placement) & (res.n_bad == K) & (res.n_wells <= 14)]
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
    d = res[(res.n_bad == n_bad) & (res.placement == placement) & (res.n_wells <= 14)]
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
    d = res[(res.fault == "none") & (res.n_wells <= 14)]
    return d.pivot(index="n_wells", columns="strategy", values=value).round(3)


def factorial_worlds(seed: int, share_bad: float = 0.2, faults=FAULTS) -> tuple:
    """(clean world, faulty world) for one seed: share_bad of the wells get a random planted fault."""
    wells = list(pool())
    rng = np.random.default_rng([seed, 7])
    bad = rng.choice(len(wells), size=int(round(share_bad * len(wells))), replace=False)
    faulty = {w: "none" for w in wells}
    for i in bad:
        faulty[wells[i]] = faults[rng.integers(len(faults))]
    return {w: "none" for w in wells}, faulty


def protocol_factorial(store, model_name: str, *, share_bad: float = 0.2, seeds=range(20),
                       designs=(("stratified", 5),), faults=FAULTS) -> pd.DataFrame:
    """Scenarios A-D of the first notebook with the real agent (episodes replayed from the store).
    A/C run every well without a check; B/D check a sample first (one row per design = (strategy, n)) and stop at
    the first blocked well. Time saved = time of the run without check - time used with the check, same world."""
    from .experiment import reevaluate
    index = {store.key(r): r for r in reevaluate(store.load())}
    stored = {k[3] for k in index if k[0] == model_name}
    faults = [f for f in faults if f in stored]                     # only error types with stored episodes
    rows = []
    for seed in seeds:
        clean, faulty = factorial_worlds(seed, share_bad, faults)
        for world_name, world in (("clean", clean), (f"{share_bad:.0%} faulty", faulty)):
            ref = run_protocol(world, strategy="random", n=1, validate_first=False, store=store, model_name=model_name,
                               seed=seed, index=index)
            runs = [("A" if world is clean else "C", "no check", ref)]
            for s, n in designs:
                r = run_protocol(world, strategy=s, n=n, validate_first=True, store=store, model_name=model_name, seed=seed,
                                 index=index)
                runs.append(("B" if world is clean else "D", f"{s} {n}", r))
            for scen, design, r in runs:
                rows.append({"scenario": scen, "design": design, "seed": seed, "world": world_name,
                             "aborted": r["aborted"], "agent wells": r["cost"]["n_agent_wells"], "LLM calls": r["cost"]["n_llm_calls"],
                             "tokens": r["cost"]["tokens"], "time used s": r["time_used_s"],
                             "time without check s": ref["time_used_s"], "time saved s": ref["time_used_s"] - r["time_used_s"],
                             "time saved %": 100 * (ref["time_used_s"] - r["time_used_s"]) / ref["time_used_s"],
                             "wrong outputs delivered": (0 if r["aborted"] else r["n_wrong_outputs"]),
                             "GP MAE ft": r.get("gp_mae_ft", np.nan), "stop reasons": ",".join(r["gate"]["reasons"])})
    return pd.DataFrame(rows)


def factorial_summary(fx: pd.DataFrame) -> pd.DataFrame:
    g = fx.groupby(["world", "scenario", "design"], sort=False)
    out = g.agg(runs=("seed", "size"), stopped=("aborted", "mean"), agent_wells=("agent wells", "mean"),
                llm_calls=("LLM calls", "mean"), time_used_s=("time used s", "mean"),
                time_saved_s=("time saved s", "mean"), time_saved_pct=("time saved %", "mean"),
                wrong_delivered=("wrong outputs delivered", "mean"), gp_mae_ft=("GP MAE ft", "mean"))
    return out.round(2)


def time_table(res: pd.DataFrame, n_bad: int, placement: str = "random", value: str = "time_saved_pct") -> pd.DataFrame:
    """Mean time saved per faulty run (% of the full run), by fault x (wells checked, strategy)."""
    d = res[(res.n_bad == n_bad) & (res.placement == placement)]
    t = d.pivot_table(index="fault", columns=["n_wells", "strategy"], values=value, dropna=False)
    if value.endswith("pct"):
        t = 100 * t
    t.loc["mean"] = t.mean()
    return t.round(0 if value.endswith("pct") else 1)


def plot_time_saved(res: pd.DataFrame, placement: str = "random", n_bad=(1, 2, 5, 10)):
    """Time saved per faulty run (% of the run without check), mean over the five faults, vs wells checked."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(n_bad), figsize=(3.6 * len(n_bad), 3.4), sharey=True, squeeze=False)
    N = int(res.N.dropna().iloc[0])
    for c, K in enumerate(n_bad):
        ax = axes[0, c]
        d = res[(res.placement == placement) & (res.n_bad == K)]
        agg = d.groupby(["strategy", "n_wells"])["time_saved_pct"].mean().reset_index()
        for s in SAMPLERS:
            x = agg[agg.strategy == s]
            ax.plot(x.n_wells, 100 * x.time_saved_pct, marker="o", ms=3, lw=1.4, color=COLORS[s], label=s)
        ax.set_xscale("log")
        ticks = sorted(agg.n_wells.unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) if t != N else f"all\n({N})" for t in ticks], fontsize=8)
        ax.minorticks_off()
        ax.set_title(f"{K} planted bad well(s)", fontsize=9)
        ax.set_xlabel("wells checked before the full run")
        ax.grid(alpha=0.3)
        ax.axhline(0, color="k", lw=0.8)
    axes[0, 0].set_ylabel("time saved per faulty run (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle(f"Time saved by stopping early, vs running every well (faults placed: {placement}; mean over faults; "
                 f"'all' = check each well as it is produced)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def plot_timeline(run_full: dict, run_check: dict, title: str = ""):
    """Cumulative time of a run without check vs a run with an early check (one bar segment per well)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 2.4))
    for y, (name, r) in enumerate([("no check (run everything)", run_full), ("early check (stop at first failure)", run_check)]):
        t = r.get("profile_seconds", 0.0)
        if t:
            ax.barh(y, t, left=0, color="#999999", height=0.5)
        for step in r["timeline"]:
            color = "#C44E52" if step["output_wrong"] else ("#DD8452" if step["phase"] == "sample" else "#4C72B0")
            ax.barh(y, step["seconds"], left=t, color=color, height=0.5, edgecolor="white", linewidth=0.3)
            t += step["seconds"]
        t += r.get("downstream_seconds", 0.0)
        label = f"{t:.0f} s" + ("  STOPPED: " + ", ".join(r["gate"]["reasons"]) if r.get("aborted") else "")
        ax.text(t + 2, y, label, va="center", fontsize=8)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["no check (run everything)", "early check (stop at first failure)"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("seconds (bar segments = one well prepared by the agent; red = wrong output)")
    ax.set_title(title, fontsize=9)
    ax.set_xlim(0, max(run_full["time_used_s"], run_check["time_used_s"]) * 1.25)
    fig.tight_layout()
    return fig


# ============================================================================ evaluation of the workflow validation
LABEL = {"depth_offset": "depth shift (+3000 ft)", "unit_mix": "metres read as feet", "null_sentinel": "null code in data",
         "mnemonic_alias": "vendor curve names + decoy", "curve_swap": "curve names swapped (GR <-> RHOB)",
         "bad_zone": "flat-lined GR zone", "mixed": "several error types at once"}


def plot_catch_vs_samples(res: pd.DataFrame, placement: str = "random", n_bad=(1, 2, 5), faults=None):
    """MAIN METRIC: chance of catching the error vs number of wells sampled, per strategy (mean over error types).
    Baselines: no validation (0), random sampling with a perfect check (theory), checking every well (n = N)."""
    import matplotlib.pyplot as plt
    faults = faults or [f for f in FAULTS if f in set(res.fault)]
    N = int(res.N.dropna().iloc[0])
    fig, axes = plt.subplots(1, len(n_bad), figsize=(4.2 * len(n_bad), 3.6), sharey=True, squeeze=False)
    for c, K in enumerate(n_bad):
        ax = axes[0, c]
        d = res[(res.placement == placement) & (res.n_bad == K) & res.fault.isin(faults)]
        agg = d.groupby(["strategy", "n_wells"]).agg(p=("detection_rate", "mean"), base=("baseline", "first")).reset_index()
        b = agg[agg.strategy == "random"]
        ax.plot(b.n_wells, b.base, "k--", lw=1, label="theory: random, perfect check")
        ax.axhline(0, color="k", lw=2, alpha=0.4, label="no validation")
        for s in SAMPLERS:
            x = agg[agg.strategy == s]
            ax.plot(x.n_wells, x.p, marker="o", ms=3, lw=1.5, color=COLORS[s], label=s)
        ax.set_xscale("log")
        ticks = sorted(agg.n_wells.unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) if t != N else f"all\n({N})" for t in ticks], fontsize=7)
        ax.minorticks_off()
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"{K} bad well(s) among {N}", fontsize=9)
        ax.set_xlabel("wells sampled (validated before the full run)")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("chance of catching the error")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"Wells sampled vs chance of catching the error (mean over {len(faults)} error types; bad wells placed {placement})",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def plot_time_wasted(res: pd.DataFrame, placement: str = "random", n_bad=(1, 2, 5), faults=None):
    """Time wasted on a faulty run vs wells sampled: the time until the stop, or the whole run when the sample misses."""
    import matplotlib.pyplot as plt
    faults = faults or [f for f in FAULTS if f in set(res.fault)]
    N = int(res.N.dropna().iloc[0])
    fig, axes = plt.subplots(1, len(n_bad), figsize=(4.2 * len(n_bad), 3.6), sharey=True, squeeze=False)
    for c, K in enumerate(n_bad):
        ax = axes[0, c]
        d = res[(res.placement == placement) & (res.n_bad == K) & res.fault.isin(faults)]
        agg = d.groupby(["strategy", "n_wells"]).agg(w=("time_wasted_s", "mean"), full=("time_full_s", "mean")).reset_index()
        ax.axhline(agg.full.mean(), color="k", lw=2, alpha=0.4, label="no validation (whole run wasted)")
        for s in SAMPLERS:
            x = agg[agg.strategy == s]
            ax.plot(x.n_wells, x.w, marker="o", ms=3, lw=1.5, color=COLORS[s], label=s)
        ax.set_xscale("log")
        ticks = sorted(agg.n_wells.unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) if t != N else f"all\n({N})" for t in ticks], fontsize=7)
        ax.minorticks_off()
        ax.set_ylim(0, agg.full.max() * 1.08)
        ax.set_title(f"{K} bad well(s) among {N}", fontsize=9)
        ax.set_xlabel("wells sampled (validated before the full run)")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("time wasted per faulty run (s)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"Time wasted when the sample is small (mean over {len(faults)} error types; bad wells placed {placement})",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def samples_needed(res: pd.DataFrame, target: float = 0.9, n_bad: int = 1, placement: str = "random") -> pd.DataFrame:
    """Smallest number of wells to sample for P(catch) >= target, per error type and strategy ('never' if not reached,
    e.g. because the validation layer misses some outputs of that error type). Needs a fine grid of sample sizes."""
    d = res[(res.placement == placement) & (res.n_bad == n_bad) & (res.fault != "none")]
    out = {}
    for (f, s), g in d.groupby(["fault", "strategy"]):
        ok = g[g.detection_rate >= target].n_wells
        out[(f, s)] = int(ok.min()) if len(ok) else "never"
    t = pd.Series(out).unstack()
    t.index = [LABEL.get(i, i) for i in t.index]
    return t[[s for s in SAMPLERS if s in t.columns]]


def preflight_table(ep: pd.DataFrame) -> pd.DataFrame:
    """Errors found BEFORE the workflow begins (cheap checks on the raw files, no LLM), with their reasons."""
    from .data import FAULT_REASON
    rows = []
    for cond in ["none"] + FAULTS:
        g = ep[ep.fault == cond]
        if g.empty:
            continue
        reasons = pd.Series([r for rs in g.p_preflight_reasons for r in rs]).value_counts()
        flagged = g[g.p_cheap_flag]
        right = (flagged.p_preflight_reasons.apply(lambda rs: FAULT_REASON[cond] in rs).mean()
                 if cond != "none" and len(flagged) else np.nan)
        wrong_after = g[g.output_wrong]
        rows.append({"error": LABEL.get(cond, "clean file"), "wells": len(g),
                     "flagged before the workflow": g.p_cheap_flag.mean(),
                     "reason given": ", ".join(f"{k} ({v})" for k, v in reasons.items()) or "-",
                     "reason correct": right,
                     "wrong agent outputs": len(wrong_after),
                     "of which not flagged before (left for the sample check)": int((~wrong_after.p_cheap_flag).sum())})
    return pd.DataFrame(rows).set_index("error")


def reason_table(ep: pd.DataFrame) -> pd.DataFrame:
    """After the agent: is the reason given by the validation layer the true reason of the error?"""
    rows = []
    for cond in ["none"] + FAULTS:
        g = ep[(ep.fault == cond) & ep.output_wrong]
        if g.empty:
            continue
        caught = g[g.blocked]
        hit = caught.apply(lambda r: bool(set(r.diagnosed) & set(r.root_causes)), axis=1) if len(caught) else pd.Series(dtype=bool)
        exact = caught.apply(lambda r: set(r.root_causes) <= set(r.diagnosed), axis=1) if len(caught) else pd.Series(dtype=bool)
        true_c = pd.Series([c for cs in g.root_causes for c in cs]).value_counts()
        diag_c = pd.Series([c for cs in caught.diagnosed for c in cs]).value_counts()
        rows.append({"error": LABEL.get(cond, "clean file (agent's own error)"), "wrong outputs": len(g),
                     "caught": len(caught), "reason correct": hit.mean() if len(caught) else np.nan,
                     "all true reasons named": exact.mean() if len(caught) else np.nan,
                     "true reasons": ", ".join(f"{k} ({v})" for k, v in true_c.items()),
                     "reasons given": ", ".join(f"{k} ({v})" for k, v in diag_c.items())})
    return pd.DataFrame(rows).set_index("error")


def easy_to_miss(res_fine: pd.DataFrame, ep: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Which errors matter most: how often each one makes the agent's output wrong, how visible it is before the workflow,
    how well the validation layer sees it, and how many wells must be sampled to catch it (1 bad well among N)."""
    rows = []
    need_r = samples_needed(res_fine, 0.9, 1)
    for f in FAULTS + ["mixed"]:
        d = res_fine[(res_fine.fault == f) & (res_fine.placement == "random") & (res_fine.n_bad == 1)]
        if d.empty:
            continue
        g = ep[ep.fault == f]
        wrong = g[g.output_wrong] if len(g) else g
        p = d.set_index(["strategy", "n_wells"]).detection_rate
        rows.append({"error": LABEL[f],
                     "agent output wrong": g.output_wrong.mean() if len(g) else np.nan,
                     "flagged before the workflow": g.p_cheap_flag.mean() if len(g) else np.nan,
                     "validation catches wrong output": wrong.blocked.mean() if len(wrong) else np.nan,
                     f"P(catch), random {n}": p.get(("random", n), np.nan),
                     f"P(catch), mixed {n}": p.get(("mixed", n), np.nan),
                     "wells for 90 %, random": need_r.loc[LABEL[f], "random"] if LABEL[f] in need_r.index else "-",
                     "wells for 90 %, mixed": need_r.loc[LABEL[f], "mixed"] if LABEL[f] in need_r.index else "-"})
    return pd.DataFrame(rows).set_index("error")


def metric_by_n(res: pd.DataFrame, n_bad: int, value: str = "detection_rate", placement: str = "random", faults=None) -> pd.DataFrame:
    """Compact view: strategy x wells sampled, mean over error types, with the baselines as extra rows."""
    faults = faults or [f for f in FAULTS if f in set(res.fault)]
    d = res[(res.placement == placement) & (res.n_bad == n_bad) & res.fault.isin(faults)]
    t = d.pivot_table(index="strategy", columns="n_wells", values=value, aggfunc="mean")
    t = t.reindex([s for s in SAMPLERS if s in t.index])
    N = int(res.N.dropna().iloc[0])
    t.columns = [str(c) if c != N else f"all ({N})" for c in t.columns]
    if value == "detection_rate":
        base = d.groupby("n_wells").baseline.first()
        t.loc["theory: random, perfect check"] = base.values
        t.loc["no validation"] = 0.0
    elif value.startswith("time_wasted"):
        t.loc["no validation (whole run)"] = d.time_full_s.mean()
    return t.round(2 if value == "detection_rate" else 0)


def per_error_at(res: pd.DataFrame, n: int, n_bad: int = 1, value: str = "detection_rate", placement: str = "random") -> pd.DataFrame:
    """Error type x strategy at a fixed number of wells sampled."""
    d = res[(res.placement == placement) & (res.n_bad == n_bad) & (res.n_wells == n) & (res.fault != "none")]
    t = d.pivot_table(index="fault", columns="strategy", values=value)
    t = t[[s for s in SAMPLERS if s in t.columns]]
    t["run wrong"] = d.groupby("fault").p_faulty_world.mean()
    t.index = [LABEL.get(i, i) for i in t.index]
    return t.round(2 if value == "detection_rate" else 0)
