#!/bin/bash
# Part 1 only. Use the existing local model. No forum or GitHub operations.
set -eu
cd "$(dirname "$0")"
export MODEL=ministral-3-8k
export OPENAI_BASE_URL=http://127.0.0.1:11434/v1
export OLLAMA_HOST=127.0.0.1:11434
if ! curl -fsS "$OPENAI_BASE_URL/models" >/dev/null 2>&1; then
    ollama serve >ollama.log 2>&1 &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true' EXIT
    for attempt in {1..20}; do
        if curl -fsS "$OPENAI_BASE_URL/models" >/dev/null 2>&1; then break; fi
        sleep 1
    done
fi
curl -fsS "$OPENAI_BASE_URL/models" | grep -q "$MODEL" || { echo "Start Ollama and check the ministral-3-8k model."; exit 1; }
python3 -B part1.py
