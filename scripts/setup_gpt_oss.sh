#!/usr/bin/env bash
# Install Ollama in user space (no sudo) and pull gpt-oss:20b (~13 GB) for the worker agent.
# Review before running. Needs ~15 GB of disk and ~14 GB of free VRAM.
#
#   bash scripts/setup_gpt_oss.sh            # install + start server + pull model
#   python scripts/run_episodes.py --backend "openai:http://localhost:11434/v1|gpt-oss:20b" --reasoning-effort low
set -euo pipefail

VER="${OLLAMA_VERSION:-v0.40.19}"
DEST="${OLLAMA_DIR:-$HOME/.local/ollama}"
MODEL="${MODEL:-gpt-oss:20b}"

if [ ! -x "$DEST/bin/ollama" ]; then
  mkdir -p "$DEST"
  tmp="$(mktemp -d)"
  curl -fL -o "$tmp/ollama.tar.zst" "https://github.com/ollama/ollama/releases/download/$VER/ollama-linux-amd64.tar.zst"
  tar --zstd -xf "$tmp/ollama.tar.zst" -C "$DEST"
  rm -rf "$tmp"
fi

if ! curl -sf http://localhost:11434/api/version >/dev/null; then
  # 16k context is enough for one well episode (~5k tokens) and still fits next to the model on 16 GB
  OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_KEEP_ALIVE=30m nohup "$DEST/bin/ollama" serve > "$DEST/serve.log" 2>&1 &
  for _ in $(seq 30); do curl -sf http://localhost:11434/api/version >/dev/null && break; sleep 1; done
fi

"$DEST/bin/ollama" pull "$MODEL"
echo "ready: OpenAI-compatible endpoint http://localhost:11434/v1, model $MODEL"
