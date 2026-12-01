"""Ask the planner LLM for an early-validation plan, validate it, and store it (used by notebook section 7).

    python scripts/run_planner.py --backend transformers:Qwen/Qwen3-4B-Instruct-2507 --episodes results/episodes_Qwen3-4B-Instruct-2507.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evagent import config as C  # noqa: E402
from evagent.agent import run_planner  # noqa: E402
from evagent.experiment import EpisodeStore, dataset_summary, demo_world, episodes_frame, pool  # noqa: E402
from evagent.llm import make_backend  # noqa: E402
from evagent.sampling import SAMPLERS  # noqa: E402
from evagent.tools import TOOL_NAMES  # noqa: E402
from evagent.validation import validate_plan  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--budget", type=int, default=10)
    a = ap.parse_args()
    ep = episodes_frame(EpisodeStore(a.episodes).load())
    cost = {"LLM calls": round(ep.n_llm_calls.mean(), 1), "tokens": int(ep.total_tokens.mean()), "seconds": round(ep.llm_seconds.mean(), 1)}
    kw = {"max_tokens": 4096} if a.backend.startswith("openai:") else {"max_new_tokens": 1024}
    backend = make_backend(a.backend, **kw)
    check = lambda plan: validate_plan(plan, TOOL_NAMES, set(SAMPLERS), len(pool()), a.budget)  # noqa: E731
    out = run_planner(backend, dataset_summary(demo_world(), cost), budget_wells=a.budget, validate=check)
    rec = {k: v for k, v in out.items() if k != "transcript"} | {"plan_checks": check(out["plan"]), "model": backend.name}
    path = C.RESULTS_DIR / f"planner_{C.model_tag(ep.model.iloc[0])}.json"
    path.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
