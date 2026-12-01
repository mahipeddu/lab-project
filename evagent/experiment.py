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
from .data import build_pool, compare_to_oracle, harmonize, load_well, oracle_harmonize
from .faults import ALL_CONDITIONS, FAULTS, apply_fault
from .pipeline import gp_propagation
from .sampling import SAMPLERS, build_context, coverage, hyper_baseline, wilson
from .validation import anomaly_features, cheap_profile, gate, scores_from_features, validate_well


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
            "tokens": g["total_tokens"].to_numpy(float), "seconds": g["llm_seconds"].to_numpy(float),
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


def monte_carlo(ep: pd.DataFrame, *, faults=FAULTS, n_bad=(1, 2, 5, 10), placements=("random", "one_area"),
                strategies=tuple(SAMPLERS), sizes=(1, 3, 5, 10, 14), reps=500, exclude_natural=True,
                seed=C.RANDOM_SEED) -> tuple:
    """Return (results, population). exclude_natural drops wells whose clean episode is wrong or blocked,
    so that only planted faults are measured (as in pilot v2); set False to keep the agent's own errors."""
    clean = ep[ep.fault == "none"].drop_duplicates("well_id", keep="last").set_index("well_id")
    wells = sorted(clean.index)
    if exclude_natural:
        wells = [w for w in wells if not (clean.loc[w, "blocked"] or clean.loc[w, "output_wrong"])]
    A = _arrays(ep, wells)
    prof = pd.DataFrame([{k[2:]: clean.loc[w][k] for k in clean.columns if k.startswith("p_")} for w in wells])
    ctx = build_context(prof)
    N = ctx.N
    base = A["none"]
    rows = []
    for fault in faults:
        if fault not in A:
            continue
        Fa = A[fault]
        for placement in placements:
            for K in n_bad:
                if K > N:
                    continue
                rng = np.random.default_rng([seed, FAULTS.index(fault), placements.index(placement), K])
                acc = {(s, n): np.zeros(10) for s in strategies for n in sizes if n <= N}
                for _ in range(reps):
                    bad = _choose_bad(rng, ctx, K, placement)
                    is_bad = np.zeros(N, bool)
                    is_bad[bad] = True
                    pick = lambda key: np.where(is_bad, Fa[key], base[key])
                    flag, wrong, selfr, tok = pick("flag"), pick("wrong"), pick("self"), pick("tokens")
                    F = base["F"].copy()
                    F[bad] = Fa["F"][bad]
                    score = scores_from_features(F)
                    faulty = wrong.any()
                    for (s, n), a in acc.items():
                        S = SAMPLERS[s](rng, n, ctx, score)
                        stop = flag[S].any()
                        a += [faulty, stop and faulty, stop and not faulty, is_bad[S].any(), (flag[S] & is_bad[S]).any(),
                              (selfr[S] & is_bad[S]).any(), tok[S].sum() / tok.sum(),
                              (tok[S].sum() + (not stop) * (tok.sum() - tok[S].sum())) / tok.sum(),
                              (not stop) and faulty, coverage(ctx, S)]
                for (s, n), a in acc.items():
                    lo, hi = wilson(a[4], reps)
                    rows.append({"fault": fault, "placement": placement, "n_bad": K, "strategy": s, "n_wells": n,
                                 "p_faulty_world": a[0] / reps,
                                 "detection_rate": a[1] / a[0] if a[0] else np.nan,      # P(stop | full run would be wrong)
                                 "p_contains_bad": a[3] / reps, "p_detect_injected": a[4] / reps, "ci_low": lo, "ci_high": hi,
                                 "p_agent_self_detect": a[5] / reps, "validation_cost_share": a[6] / reps,
                                 "expected_cost_share": a[7] / reps, "p_bad_full_run": a[8] / reps,
                                 "coverage": a[9] / reps, "baseline": hyper_baseline(N, K, n), "N": N})
    # false alarms: clean worlds (no planted fault)
    rng = np.random.default_rng([seed, 99])
    score = scores_from_features(base["F"])
    for s in strategies:
        for n in sizes:
            if n > N:
                continue
            fa = hit = 0
            for _ in range(reps):
                S = SAMPLERS[s](rng, n, ctx, score)
                fa += (base["flag"][S] & ~base["wrong"][S]).any()        # stop caused by a correct output
                hit += (base["flag"][S] & base["wrong"][S]).any()        # stop caused by a real agent error
            rows.append({"fault": "none", "placement": "-", "n_bad": 0, "strategy": s, "n_wells": n,
                         "false_alarm_rate": fa / reps, "p_catch_agent_error": hit / reps,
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
                 index: dict | None = None) -> dict:
    """world: well_id -> condition. Episodes are taken from ``index`` (key -> record, e.g. re-evaluated records)
    or the store when present, else run live (needs backend)."""
    from .agent import run_well_episode
    wells = sorted(world)
    model = model_name or (backend.name if backend else None)
    idx = index if index is not None else ({store.key(r): r for r in reevaluate(store.load())} if store else {})
    t_start = time.perf_counter()
    cost = {"n_agent_wells": 0, "n_llm_calls": 0, "tokens": 0, "llm_seconds": 0.0, "n_live": 0}
    outputs = {}

    def worker(wid):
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
        outputs[wid] = (rec, h)

    # 1. cheap profile of every well (H4) and sample selection
    t0 = time.perf_counter()
    profs = [cheap_profile(world_well(w, world[w]), regional_reference()) for w in wells]
    ctx = build_context(pd.DataFrame(profs))
    score = scores_from_features(np.array([anomaly_features(p) for p in profs]))
    profile_s = time.perf_counter() - t0
    rng = np.random.default_rng(seed)
    sample = [wells[i] for i in SAMPLERS[strategy](rng, n, ctx, score)] if validate_first else []
    # 2-3. agent on the sample, validation gate
    decision = {"go": True, "reasons": [], "n_checked": 0, "n_blocked": 0}
    if validate_first:
        for wid in sample:
            worker(wid)
        decision = gate([{"blocked": outputs[w][0]["blocked"], "failed": outputs[w][0]["failed_checks"]} for w in sample])
    sample_cost = dict(cost)
    result = {"strategy": strategy, "n": n, "validate_first": validate_first, "sample": sample, "gate": decision,
              "profile_seconds": profile_s, "sample_cost": sample_cost,
              "n_planted": sum(c != "none" for c in world.values())}
    if not decision["go"]:
        result.update({"aborted": True, "cost": cost, "wall_seconds": time.perf_counter() - t_start})
        return result
    # 4. full run on the remaining wells
    for wid in wells:
        if wid not in outputs:
            worker(wid)
    n_wrong = sum(outputs[w][0]["output_wrong"] for w in wells)
    # 5. downstream analysis
    eval_ids = list(eval_ids or wells[::5])
    picks = pd.DataFrame([(w, m, d) for w in wells if outputs[w][1] is not None for m, d in outputs[w][1].picks],
                         columns=["well_id", "marker_id", "depth_ft"])
    truth = pd.DataFrame([(w, m, d) for w in eval_ids for m, d in oracle(w).picks], columns=["well_id", "marker_id", "depth_ft"])
    coords = pd.DataFrame({"x_utm": [clean_well(w).x_utm for w in wells], "y_utm": [clean_well(w).y_utm for w in wells]}, index=wells)
    gp = gp_propagation(picks, coords, [w for w in wells if w not in eval_ids], eval_ids, truth)
    result.update({"aborted": False, "cost": cost, "n_wrong_outputs": n_wrong, "share_wrong_outputs": n_wrong / len(wells),
                   **gp, "wall_seconds": time.perf_counter() - t_start})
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
