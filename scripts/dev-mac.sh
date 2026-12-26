#!/usr/bin/env bash
# Start the backend and frontend on this Mac. Ollama should already be serving the local model.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/backend"
if [[ ! -x .venv/bin/uvicorn ]]; then
  echo "Backend environment missing. Run ./scripts/setup-mac.sh"
  exit 1
fi
if [[ ! -d "$ROOT/frontend/node_modules" ]]; then
  echo "Frontend dependencies missing. From frontend/: npm install"
  exit 1
fi

.venv/bin/uvicorn app.main:app --reload --port 8000 &
BACK_PID=$!
cd "$ROOT/frontend"
npm run dev &
FRONT_PID=$!

cleanup() {
  kill "$BACK_PID" "$FRONT_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
echo "API  http://localhost:8000/docs"
echo "App  http://localhost:5173"
wait
