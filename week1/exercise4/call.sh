#!/usr/bin/env bash
# Adapted from the course starter by Marc Alier i Forment (UPC), CC BY-NC-SA 4.0.
# https://github.com/granludo/ludo-engsoft/tree/1bb4236b792bf5816e2b12588b3765295e5ab734/week-01/ex-04-call-the-llm
set -euo pipefail

cd -- "$(dirname -- "$0")"
if [[ -f .env ]]; then
  set -a
  source ./.env
  set +a
fi

body=$(python3 - "${MODEL:-ministral-3:14b}" "${TEMPERATURE:-0.7}" <<'PY'
import json
import sys

print(json.dumps({
    "model": sys.argv[1],
    "messages": [
        {"role": "system", "content": "You are a terse assistant."},
        {"role": "user", "content": "Say hello in one sentence."},
    ],
    "temperature": float(sys.argv[2]),
}))
PY
)

curl --fail-with-body --silent --show-error --max-time 120 \
  "${OPENAI_ENDPOINT:-http://127.0.0.1:11434/v1}/chat/completions" \
  -H "Authorization: Bearer ${OPENAI_API_KEY:-ollama}" \
  -H "Content-Type: application/json" \
  --data-binary "$body"
