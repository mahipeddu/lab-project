"""Run the worker agent on every pool well under every condition and store the episodes.

Examples
--------
# gpt-oss-20b served by Ollama (recommended model for a 16 GB GPU)
python scripts/run_episodes.py --backend "openai:http://localhost:11434/v1|gpt-oss:20b"

# a Hugging Face model in-process (no server needed)
python scripts/run_episodes.py --backend transformers:Qwen/Qwen3-4B-Instruct-2507

The run is resumable: episodes already in the output file are skipped.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evagent import config as C  # noqa: E402
from evagent.experiment import EpisodeStore, pool, run_episodes  # noqa: E402
from evagent.faults import ALL_CONDITIONS  # noqa: E402
from evagent.llm import make_backend  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--out", default=None, help="JSONL file (default results/episodes_<model>.jsonl)")
    ap.add_argument("--conditions", nargs="+", default=ALL_CONDITIONS, choices=ALL_CONDITIONS)
    ap.add_argument("--limit", type=int, default=None, help="only the first N pool wells")
    ap.add_argument("--wells", nargs="+", default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rep", type=int, default=0, help="repetition id (use with temperature > 0 for reproducibility runs)")
    ap.add_argument("--reasoning-effort", default=None, help="gpt-oss only: low | medium | high")
    a = ap.parse_args()

    kw = {"temperature": a.temperature, "seed": a.seed}
    if a.backend.startswith("openai:"):
        kw["max_tokens"] = 4096
        if a.reasoning_effort:
            kw["extra"] = {"reasoning_effort": a.reasoning_effort}
    else:
        kw["max_new_tokens"] = C.MAX_NEW_TOKENS
    backend = make_backend(a.backend, **kw)
    out = a.out or C.RESULTS_DIR / f"episodes_{re.sub(r'[^A-Za-z0-9.-]+', '_', backend.name)}.jsonl"
    wells = a.wells or list(pool())[: a.limit]
    print(f"model={backend.name} wells={len(wells)} conditions={a.conditions} -> {out}", flush=True)
    run_episodes(backend, EpisodeStore(out), wells=wells, conditions=a.conditions, rep=a.rep,
                 log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
