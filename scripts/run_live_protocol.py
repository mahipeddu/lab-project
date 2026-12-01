"""Live, stopwatch-timed comparison on one faulty world: run every well (scenario C) vs check a sample first and
stop at the first failure (scenario D). The agent is called for real; nothing is replayed.

    python scripts/run_live_protocol.py --backend transformers:Qwen/Qwen3-4B-Instruct-2507 \
        --episodes results/episodes_Qwen3-4B-Instruct-2507.jsonl
    python scripts/run_live_protocol.py --backend "openai:http://localhost:11434/v1|gpt-oss:20b" --reasoning-effort low \
        --episodes results/episodes_gpt-oss_20b.jsonl

With --episodes, the replayed estimate (from the stored per-well times) is printed next to the live time.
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

from evagent import config as C, report  # noqa: E402
from evagent.experiment import EpisodeStore, reevaluate, run_protocol  # noqa: E402
from evagent.llm import make_backend  # noqa: E402


def summarize(name, r):
    return {"run": name, "stopped": r["aborted"], "reasons": r["gate"]["reasons"], "agent_wells": r["cost"]["n_agent_wells"],
            "llm_calls": r["cost"]["n_llm_calls"], "time_used_s": round(r["time_used_s"], 1),
            "stopwatch_s": round(r["wall_seconds"], 1),
            "wrong_delivered": 0 if r["aborted"] else r["n_wrong_outputs"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--episodes", default=None, help="episode log of the same model, for the replayed estimate")
    ap.add_argument("--seed", type=int, default=0, help="world seed (same worlds as the A-D factorial)")
    ap.add_argument("--designs", nargs="+", default=["mixed:5", "stratified:5", "random:5"])
    ap.add_argument("--reasoning-effort", default=None)
    a = ap.parse_args()
    kw = {"max_tokens": 4096, **({"extra": {"reasoning_effort": a.reasoning_effort}} if a.reasoning_effort else {})} \
        if a.backend.startswith("openai:") else {"max_new_tokens": C.MAX_NEW_TOKENS}
    backend = make_backend(a.backend, **kw)
    _, world = report.factorial_worlds(a.seed)
    print("planted:", {w: f for w, f in world.items() if f != "none"}, flush=True)

    runs = {}
    t0 = time.time()
    runs["C: no check"] = run_protocol(world, strategy="random", n=1, validate_first=False, backend=backend, live=True,
                                       seed=a.seed)
    print(f"C done in {time.time() - t0:.0f}s", flush=True)
    for d in a.designs:
        s, n = d.split(":")
        runs[f"D: {s} {n}"] = run_protocol(world, strategy=s, n=int(n), validate_first=True, backend=backend, live=True,
                                          seed=a.seed)
        print(f"{d} done", flush=True)

    rows = [summarize(k, r) for k, r in runs.items()]
    full = runs["C: no check"]["time_used_s"]
    for row in rows:
        row["time_saved_s"] = round(full - row["time_used_s"], 1)
        row["time_saved_pct"] = round(100 * (full - row["time_used_s"]) / full, 1)
    if a.episodes:                                                  # replayed estimate for the same world and designs
        store = EpisodeStore(a.episodes)
        index = {store.key(r): r for r in reevaluate(store.load())}
        model = backend.name
        rep = {"C: no check": run_protocol(world, strategy="random", n=1, validate_first=False, store=store, index=index,
                                           model_name=model, seed=a.seed)}
        for d in a.designs:
            s, n = d.split(":")
            rep[f"D: {s} {n}"] = run_protocol(world, strategy=s, n=int(n), validate_first=True, store=store, index=index,
                                             model_name=model, seed=a.seed)
        for row in rows:
            row["replayed_time_used_s"] = round(rep[row["run"]]["time_used_s"], 1)
            row["replayed_stopped"] = rep[row["run"]]["aborted"]
    tag = C.model_tag(backend.name)
    out = C.RESULTS_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "live_protocol.json").write_text(json.dumps(
        {"model": backend.name, "seed": a.seed, "world": world, "summary": rows,
         "runs": {k: {kk: v for kk, v in r.items() if kk != "sample_cost"} for k, r in runs.items()}}, indent=1, default=str))
    first_d = next(k for k in runs if k.startswith("D"))
    report.plot_timeline(runs["C: no check"], runs[first_d],
                         f"{backend.name}, live: run every well vs {first_d[3:]} with early stop").savefig(out / "live_timeline.png", dpi=130)
    for row in rows:
        print(row)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
