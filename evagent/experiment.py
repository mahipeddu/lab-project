"""Experiments: per-well agent episodes, Monte Carlo over sampling, end-to-end protocol.

Design (the expensive part is run once, the statistics are resampled):

1. ``run_episodes`` runs the real worker agent once on every pool well under
   every condition (clean + each fault) and stores one JSON line per episode:
   agent decisions, LLM cost, validation report, ground truth.
2. ``monte_carlo`` builds many worlds (K bad wells, placed anywhere or in one
   area), draws samples with every strategy and size, and asks: does the
   validation of the agent's outputs on the sample stop a faulty full run?
   Worker episodes are independent per well, so a world is assembled from the
   stored episodes (bad wells use their faulted episode, the others the clean one).
3. ``run_protocol`` executes the full protocol for one world (sample -> agent on
   sample -> validation gate -> full run -> GP propagation), reusing stored
   episodes when available and running the agent live otherwise.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data import build_pool, compare_to_oracle, harmonize, load_well, oracle_harmonize, root_causes
from .faults import ALL_CONDITIONS, FAULTS, apply_fault
from .pipeline import gp_propagation
from .sampling import SAMPLERS, build_context, coverage, hyper_baseline, wilson
from .validation import anomaly_features, cheap_profile, diagnose, gate, scores_from_features, validate_well


# ------------------------------------------------------------------------------ shared state
@lru_cache(maxsize=1)
def pool() -> tuple:
    return tuple(build_pool())


@lru_cache(maxsize=None)
def clean_well(wid: str):
    return load_well(wid)


@lru_cache(maxsize=None)
def oracle(wid: str):
    return oracle_harmonize(clean_well(wid))


def world_well(wid: str, fault: str):
    return apply_fault(clean_well(wid), fault)


@lru_cache(maxsize=1)
def regional_reference() -> dict:
    rows = [(m, d) for w in pool() for m, d in oracle(w).picks]
    df = pd.DataFrame(rows, columns=["marker_id", "depth_ft"])
    return df.groupby("marker_id")["depth_ft"].median().to_dict()


# ------------------------------------------------------------------------------ episodes
def evaluate(res: dict, well) -> dict:
    """Attach validation report, ground truth and cheap profile to a worker episode."""
    h = res.get("_harmonized")
    rep = validate_well(well, h, n_invalid_calls=res["n_invalid_calls"], submitted=res["submission"] is not None,
                        regional_ref=regional_reference())
    truth = compare_to_oracle(h, oracle(well.well_id))
    prof = cheap_profile(well, regional_reference())
    rec = {k: v for k, v in res.items() if not k.startswith("_") and k != "transcript"}
    rec.update({"blocked": rep["blocked"], "failed_checks": rep["failed"], "checks": rep["checks"],
                "diagnosed": diagnose(rep["checks"]),
                "root_causes": root_causes(well.fault, h, oracle(well.well_id), truth["errors"]),
                "output_wrong": truth["output_wrong"], "truth_errors": truth["errors"],
                "profile": {k: (v if not isinstance(v, (np.floating, np.integer, np.bool_)) else v.item()) for k, v in prof.items()}})
    return rec


def rebuild_harmonized(rec: dict):
    """Recreate the agent's output from the stored arguments (deterministic)."""
    p = rec.get("params")
    if not p:
        return None
    w = world_well(rec["well_id"], rec["fault"])
    return harmonize(w, p["depth_unit"], p["null_values"], p["curve_map"], p.get("top_ft"), p.get("bottom_ft"))


def reevaluate(records: list) -> list:
    """Recompute validation, ground truth and profile from the stored agent arguments.
    The LLM is not called: the validation layer can be changed without re-running the agent."""
    out = []
    for rec in records:
        w = world_well(rec["well_id"], rec["fault"])
        res = {k: v for k, v in rec.items() if k not in ("blocked", "failed_checks", "checks", "output_wrong", "truth_errors", "profile")}
        res["_harmonized"] = rebuild_harmonized(rec)
        new = evaluate(res, w)
        new["rep"] = rec.get("rep", 0)
        out.append(new)
    return out


class EpisodeStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> list:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]

    def key(self, rec):
        return (rec["model"], rec["prompt_version"], rec["well_id"], rec["fault"], rec.get("rep", 0))

    def index(self) -> dict:
        return {self.key(r): r for r in self.load()}

    def append(self, rec: dict):
        with self.path.open("a") as f:
            f.write(json.dumps(rec, default=_json_default) + "\n")


def run_episodes(backend, store: EpisodeStore, wells=None, conditions=ALL_CONDITIONS, rep: int = 0, log=print):
    from .agent import run_well_episode
    done = store.index()
    wells = list(wells or pool())
    todo = [(w, c) for c in conditions for w in wells
            if (backend.name, C.PROMPT_VERSION, w, c, rep) not in done]
    log(f"{len(todo)} episodes to run ({len(done)} already stored)")
    t0 = time.time()
    for i, (wid, cond) in enumerate(todo, 1):
        well = world_well(wid, cond)
        res = run_well_episode(backend, well)
        rec = evaluate(res, well)
        rec["rep"] = rep
        store.append(rec)
        eta = (time.time() - t0) / i * (len(todo) - i)
        log(f"[{i}/{len(todo)}] {wid} {cond:15s} verdict={rec['agent_verdict']:7s} blocked={rec['blocked']!s:5s} "
            f"wrong={rec['output_wrong']!s:5s} calls={rec['n_llm_calls']:2d} tok={rec['completion_tokens']:5d} "
            f"{rec['wall_seconds']:5.1f}s eta {eta / 60:5.1f} min {rec['truth_errors'] or ''}")


def episodes_frame(records: list) -> pd.DataFrame:
    df = pd.DataFrame(records)
    prof = pd.json_normalize(df["profile"]).add_prefix("p_")
    df = pd.concat([df.drop(columns=["profile"]), prof], axis=1)
    df["self_flag"] = df["agent_verdict"] == "problem"          # explicit self-report only (not submitting is counted apart)
    df["total_tokens"] = df["prompt_tokens"] + df["completion_tokens"]
    return df


# ------------------------------------------------------------------------------ Monte Carlo
def _arrays(ep: pd.DataFrame, wells: list) -> dict:
    """condition -> per-well arrays, in the order of ``wells``."""
    out = {}
    for cond, g in ep.groupby("fault"):
        g = g.drop_duplicates("well_id", keep="last").set_index("well_id")
        if not set(wells) <= set(g.index):
            continue
        g = g.loc[wells]
        out[cond] = {
            "flag": g["blocked"].to_numpy(bool), "wrong": g["output_wrong"].to_numpy(bool),
            "self": g["self_flag"].to_numpy(bool), "cheap": g["p_cheap_flag"].to_numpy(bool),
            "tokens": g["total_tokens"].to_numpy(float), "seconds": g["wall_seconds"].to_numpy(float),
            "F": np.array([anomaly_features({k[2:]: g.iloc[i][k] for k in g.columns if k.startswith("p_")}) for i in range(len(g))]),
        }
    return out


def _choose_bad(rng, ctx, K, placement):
    if placement == "random":
        return rng.choice(ctx.N, size=K, replace=False)
    areas = [s for s, ix in ctx.strata.items() if len(ix) >= K]
    if areas:
        return rng.choice(ctx.strata[areas[rng.integers(len(areas))]], size=K, replace=False)
    big = max(ctx.strata, key=lambda s: len(ctx.strata[s]))
    rest = np.setdiff1d(np.arange(ctx.N), ctx.strata[big])
    return np.concatenate([ctx.strata[big], rng.choice(rest, size=K - len(ctx.strata[big]), replace=False)])


@lru_cache(maxsize=1)
def fixed_costs() -> dict:
    """Measured time of the parts that do not depend on the agent: cheap profile (per well) and downstream GP."""
    wells = list(pool())
    for w in wells:                                                   # warm the file cache (the agent run reads files too)
        clean_well(w)
    t0 = time.perf_counter()
    for w in wells:
        cheap_profile(world_well(w, "none"), regional_reference())
    prof_s = (time.perf_counter() - t0) / len(wells)
    eval_ids = wells[::5]
    picks = pd.DataFrame([(w, m, d) for w in wells for m, d in oracle(w).picks], columns=["well_id", "marker_id", "depth_ft"])
    coords = pd.DataFrame({"x_utm": [clean_well(w).x_utm for w in wells], "y_utm": [clean_well(w).y_utm for w in wells]}, index=wells)
    t0 = time.perf_counter()
    gp_propagation(picks, coords, [w for w in wells if w not in eval_ids], eval_ids, picks[picks.well_id.isin(eval_ids)])
    return {"profile_s_per_well": prof_s, "downstream_s": time.perf_counter() - t0}


def _time_of_run(sec, S, flag, t_prof, t_full):
    """(time used with the check, stopped?) Wells of the sample run one after the other; the run stops at the
    first blocked well (sequential) or after the whole sample (batch). Without a stop the full run goes on, and the
    sample wells are reused, so the only extra cost is the cheap profile."""
    fl = flag[S]
    if fl.any():
        k = int(np.argmax(fl))
        return t_prof + sec[S[:k + 1]].sum(), t_prof + sec[S].sum(), True
    return t_prof + t_full, t_prof + t_full, False


MIXED = "mixed"          # pseudo-fault: every bad well gets one of the real faults at random (several error types at once)


def monte_carlo(ep: pd.DataFrame, *, faults=None, n_bad=(1, 2, 5, 10), placements=("random", "one_area"),
                strategies=tuple(SAMPLERS), sizes=(1, 3, 5, 10, 14), include_all=True, reps=500, exclude_natural=True,
                with_coverage=True, seed=C.RANDOM_SEED) -> tuple:
    """Resample worlds from the stored episodes. Return (results, population).

    For every fault (and ``mixed``: several error types at once), number of bad wells K, placement, strategy and sample
    size n, ``reps`` worlds are drawn: K wells carry the fault, the others are clean; the strategy picks n wells, the agent
    processes them in the strategy's order and the run stops at the first well the validation layer blocks.

    Main outputs per cell: ``detection_rate`` = P(catch | the full run would deliver a wrong well);
    ``time_wasted_s`` = mean time spent on a faulty run (until the stop, or the whole run when the error is missed);
    ``time_saved_s/pct`` = full run - time wasted.

    exclude_natural drops wells whose clean episode is wrong or blocked, so that only planted faults are measured (as in
    pilot v2); set False to keep the agent's own errors. include_all adds n = N: every well is checked as soon as the agent
    has prepared it (in the strategy's order)."""
    clean = ep[ep.fault == "none"].drop_duplicates("well_id", keep="last").set_index("well_id")
    wells = sorted(clean.index)
    if exclude_natural:
        wells = [w for w in wells if not (clean.loc[w, "blocked"] or clean.loc[w, "output_wrong"])]
    A = _arrays(ep, wells)
    conds = ["none"] + [f for f in FAULTS if f in A]                   # condition index 0 = clean
    stack = {k: np.stack([A[c][k] for c in conds]) for k in A["none"]}  # key -> [n_conditions, N, ...]
    real = list(range(1, len(conds)))
    faults = [f for f in (faults or FAULTS + [MIXED]) if f == MIXED or f in A]
    prof = pd.DataFrame([{k[2:]: clean.loc[w][k] for k in clean.columns if k.startswith("p_")} for w in wells])
    ctx = build_context(prof)
    N = ctx.N
    sizes = sorted({n for n in sizes if n <= N} | ({N} if include_all else set()))
    fc = fixed_costs()
    t_prof, t_down = fc["profile_s_per_well"] * N, fc["downstream_s"]
    cols = np.arange(N)
    rows = []
    keys = ["faulty", "stop_faulty", "contains_bad", "detect_injected", "self_detect", "tok_share", "bad_full_run",
            "coverage", "wasted", "saved", "saved_pct", "saved_batch_pct", "t_stop", "t_full_faulty",
            "pf_stop", "pf_any_stop", "pf_wasted", "pf_saved_pct"]
    for fault in faults:
        fid = (FAULTS + [MIXED]).index(fault)
        for placement in placements:
            for K in n_bad:
                if K > N:
                    continue
                rng = np.random.default_rng([seed, fid, placements.index(placement), K])
                acc = {(s, n): dict.fromkeys(keys, 0.0) for s in strategies for n in sizes}
                for _ in range(reps):
                    bad = _choose_bad(rng, ctx, K, placement)
                    is_bad = np.zeros(N, bool)
                    is_bad[bad] = True
                    ci = np.zeros(N, int)
                    ci[bad] = rng.choice(real, size=K) if fault == MIXED else conds.index(fault)
                    flag, wrong, selfr = stack["flag"][ci, cols], stack["wrong"][ci, cols], stack["self"][ci, cols]
                    tok, sec = stack["tokens"][ci, cols], stack["seconds"][ci, cols]
                    score = scores_from_features(stack["F"][ci, cols])
                    preflight = bool(stack["cheap"][ci, cols].any())       # a file error is visible before the workflow
                    faulty = bool(wrong.any())
                    t_full = sec.sum() + t_down
                    for (s, n), a in acc.items():
                        S = SAMPLERS[s](rng, n, ctx, score)
                        t_seq, t_batch, stop = _time_of_run(sec, S, flag, t_prof, t_full)
                        a["contains_bad"] += is_bad[S].any()
                        a["detect_injected"] += (flag[S] & is_bad[S]).any()
                        a["self_detect"] += (selfr[S] & is_bad[S]).any()
                        a["tok_share"] += tok[S].sum() / tok.sum()
                        if with_coverage:
                            a["coverage"] += coverage(ctx, S) if n < N else 1.0
                        if faulty:
                            a["faulty"] += 1
                            a["stop_faulty"] += stop
                            a["bad_full_run"] += not stop
                            a["wasted"] += t_seq                       # all time spent on a run that must be redone
                            a["saved"] += t_full - t_seq
                            a["saved_pct"] += (t_full - t_seq) / t_full
                            a["saved_batch_pct"] += (t_full - t_batch) / t_full
                            a["t_full_faulty"] += t_full
                            if stop:
                                a["t_stop"] += t_seq
                            # variant with a pre-flight gate: cheap checks on every file first, stop before any agent run
                            t_pf = t_prof if preflight else t_seq
                            a["pf_stop"] += preflight
                            a["pf_any_stop"] += preflight or stop
                            a["pf_wasted"] += t_pf
                            a["pf_saved_pct"] += (t_full - t_pf) / t_full
                for (s, n), a in acc.items():
                    nf, nc = a["faulty"], a["stop_faulty"]
                    lo, hi = wilson(nc, int(nf)) if nf else (np.nan, np.nan)
                    rows.append({"fault": fault, "placement": placement, "n_bad": K, "strategy": s, "n_wells": n,
                                 "p_faulty_world": nf / reps,
                                 "detection_rate": nc / nf if nf else np.nan,      # P(catch | full run would be wrong)
                                 "ci_low": lo, "ci_high": hi,
                                 "p_contains_bad": a["contains_bad"] / reps, "p_detect_injected": a["detect_injected"] / reps,
                                 "p_agent_self_detect": a["self_detect"] / reps, "validation_cost_share": a["tok_share"] / reps,
                                 "p_bad_full_run": a["bad_full_run"] / reps,
                                 "coverage": a["coverage"] / reps if with_coverage else np.nan,
                                 "time_full_s": a["t_full_faulty"] / nf if nf else np.nan,
                                 "time_wasted_s": a["wasted"] / nf if nf else np.nan,             # per faulty run
                                 "time_saved_s": a["saved"] / nf if nf else np.nan,
                                 "time_saved_pct": a["saved_pct"] / nf if nf else np.nan,
                                 "time_saved_pct_batch": a["saved_batch_pct"] / nf if nf else np.nan,
                                 "time_to_stop_s": a["t_stop"] / nc if nc else np.nan,           # when caught
                                 "p_caught_before_workflow": a["pf_stop"] / nf if nf else np.nan,
                                 "detection_rate_preflight": a["pf_any_stop"] / nf if nf else np.nan,
                                 "time_wasted_preflight_s": a["pf_wasted"] / nf if nf else np.nan,
                                 "time_saved_pct_preflight": a["pf_saved_pct"] / nf if nf else np.nan,
                                 "baseline": hyper_baseline(N, K, n), "N": N})
    # clean worlds (no planted fault): false alarms and their time cost
    rng = np.random.default_rng([seed, 99])
    base = A["none"]
    score = scores_from_features(base["F"])
    sec = base["seconds"]
    t_full = sec.sum() + t_down
    for s in strategies:
        for n in sizes:
            fa = hit = 0
            extra = 0.0
            for _ in range(reps):
                S = SAMPLERS[s](rng, n, ctx, score)
                fa += (base["flag"][S] & ~base["wrong"][S]).any()        # stop caused by a correct output
                hit += (base["flag"][S] & base["wrong"][S]).any()        # stop caused by a real agent error
                t_seq, _, _ = _time_of_run(sec, S, base["flag"], t_prof, t_full)
                extra += t_seq - t_full
            rows.append({"fault": "none", "placement": "-", "n_bad": 0, "strategy": s, "n_wells": n,
                         "false_alarm_rate": fa / reps, "p_catch_agent_error": hit / reps,
                         "preflight_false_alarm": float(base["cheap"].any()),
                         "time_overhead_s": extra / reps, "time_full_s": t_full,
                         "p_faulty_world": float(base["wrong"].any()), "N": N})
    return pd.DataFrame(rows), wells


def demo_world(seed: int = 3, n_bad: int = 9) -> dict:
    """A fixed faulty world (9 of 44 wells, the five faults in turn), used by the planner demo."""
    wells = list(pool())
    rng = np.random.default_rng(seed)
    world = {w: "none" for w in wells}
    for i in rng.choice(len(wells), n_bad, replace=False):
        world[wells[i]] = FAULTS[i % len(FAULTS)]
    return world


def dataset_summary(world: dict, cost_per_well: dict | None = None) -> dict:
    """What the planner agent is told about the dataset (cheap statistics only)."""
    profs = pd.DataFrame([cheap_profile(world_well(w, c), regional_reference()) for w, c in world.items()])
    ctx = build_context(profs)
    return {
        "n_wells": len(profs),
        "areas (k-means on location)": {k: len(v) for k, v in ctx.strata.items()},
        "log bottom ft (min/median/max)": [round(float(profs.idx_bottom_ft.min())), round(float(profs.idx_bottom_ft.median())),
                                           round(float(profs.idx_bottom_ft.max()))],
        "header STRT placeholder": int(profs.hdr_placeholder.sum()), "header reversed (bottom-up)": int(profs.hdr_reversed.sum()),
        "header NULL codes": profs.hdr_null.str.replace(r"0+$", "", regex=True).value_counts().to_dict(),
        "distinct curve sets": int(profs.curve_set.nunique()),
        "wells flagged by the cheap checks": int(profs.cheap_flag.sum()),
        **({"worker cost per well (measured)": cost_per_well} if cost_per_well else {}),
    }


# ------------------------------------------------------------------------------ protocol
def run_protocol(world: dict, *, strategy: str, n: int, validate_first: bool, backend=None, store: EpisodeStore | None = None,
                 eval_ids=None, seed: int = C.RANDOM_SEED, plan: dict | None = None, model_name: str | None = None,
                 index: dict | None = None, sequential: bool = True, live: bool = False) -> dict:
    """world: well_id -> condition.

    Episodes are taken from ``index`` (key -> record, e.g. re-evaluated records) or the store when present, else run
    live (needs backend); ``live=True`` always runs the agent and measures real time. ``sequential`` stops at the
    first sampled well that the validation layer blocks (otherwise after the whole sample).

    Time: ``time_used_s`` = cheap profile + agent time of every well actually run + downstream analysis (if reached).
    In replay mode the agent time of a well is its measured ``wall_seconds`` from the episode log."""
    from .agent import run_well_episode
    wells = sorted(world)
    model = model_name or (backend.name if backend else None)
    if live:
        idx = {}
    else:
        idx = index if index is not None else ({store.key(r): r for r in reevaluate(store.load())} if store else {})
    t_start = time.perf_counter()
    cost = {"n_agent_wells": 0, "n_llm_calls": 0, "tokens": 0, "llm_seconds": 0.0, "agent_seconds": 0.0, "n_live": 0}
    outputs, timeline = {}, []

    def worker(wid, phase):
        key = (model, C.PROMPT_VERSION, wid, world[wid], 0)
        if key in idx:
            rec = idx[key]
            h = rebuild_harmonized(rec)
        else:
            if backend is None:
                raise RuntimeError(f"no stored episode for {key} and no backend to run it")
            w = world_well(wid, world[wid])
            res = run_well_episode(backend, w, plan_steps=(plan or {}).get("per_well_steps"))
            rec = evaluate(res, w)
            h = res["_harmonized"]
            if store:
                store.append(rec)
            cost["n_live"] += 1
        cost["n_agent_wells"] += 1
        cost["n_llm_calls"] += rec["n_llm_calls"]
        cost["tokens"] += rec["prompt_tokens"] + rec["completion_tokens"]
        cost["llm_seconds"] += rec["llm_seconds"]
        cost["agent_seconds"] += rec["wall_seconds"]
        outputs[wid] = (rec, h)
        timeline.append({"well_id": wid, "fault": world[wid], "phase": phase, "seconds": rec["wall_seconds"],
                         "blocked": rec["blocked"], "output_wrong": rec["output_wrong"]})

    # 1. cheap profile of every well (H4) and sample selection
    profile_s = 0.0
    sample = []
    if validate_first:
        t0 = time.perf_counter()
        profs = [cheap_profile(world_well(w, world[w]), regional_reference()) for w in wells]
        ctx = build_context(pd.DataFrame(profs))
        score = scores_from_features(np.array([anomaly_features(p) for p in profs]))
        profile_s = time.perf_counter() - t0
        rng = np.random.default_rng(seed)
        sample = [wells[i] for i in SAMPLERS[strategy](rng, n, ctx, score)]
    # 2-3. agent on the sample (in sampler order), validation gate
    decision = {"go": True, "reasons": [], "n_checked": 0, "n_blocked": 0}
    if validate_first:
        for wid in sample:
            worker(wid, "sample")
            if sequential and outputs[wid][0]["blocked"]:
                break
        checked = [w for w in sample if w in outputs]
        decision = gate([{"blocked": outputs[w][0]["blocked"], "failed": outputs[w][0]["failed_checks"]} for w in checked])
    sample_cost = dict(cost)
    result = {"strategy": strategy, "n": n, "validate_first": validate_first, "sample": sample, "gate": decision,
              "profile_seconds": profile_s, "sample_cost": sample_cost, "timeline": timeline, "live": live,
              "n_planted": sum(c != "none" for c in world.values())}
    if not decision["go"]:
        result.update({"aborted": True, "cost": cost, "downstream_seconds": 0.0,
                       "time_used_s": profile_s + cost["agent_seconds"], "wall_seconds": time.perf_counter() - t_start})
        return result
    # 4. full run on the remaining wells
    for wid in wells:
        if wid not in outputs:
            worker(wid, "full run")
    n_wrong = sum(outputs[w][0]["output_wrong"] for w in wells)
    # 5. downstream analysis
    t0 = time.perf_counter()
    eval_ids = list(eval_ids or wells[::5])
    picks = pd.DataFrame([(w, m, d) for w in wells if outputs[w][1] is not None for m, d in outputs[w][1].picks],
                         columns=["well_id", "marker_id", "depth_ft"])
    truth = pd.DataFrame([(w, m, d) for w in eval_ids for m, d in oracle(w).picks], columns=["well_id", "marker_id", "depth_ft"])
    coords = pd.DataFrame({"x_utm": [clean_well(w).x_utm for w in wells], "y_utm": [clean_well(w).y_utm for w in wells]}, index=wells)
    gp = gp_propagation(picks, coords, [w for w in wells if w not in eval_ids], eval_ids, truth)
    down_s = time.perf_counter() - t0
    result.update({"aborted": False, "cost": cost, "n_wrong_outputs": n_wrong, "share_wrong_outputs": n_wrong / len(wells),
                   **gp, "downstream_seconds": down_s, "time_used_s": profile_s + cost["agent_seconds"] + down_s,
                   "wall_seconds": time.perf_counter() - t_start})
    return result


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
