#!/usr/bin/env bash
# Write stock reports for the live site with this Mac's model.
#   ./scripts/live-reports.sh save      ask for the database URL in a private box, keep it in Keychain
#   ./scripts/live-reports.sh publish   write the watchlist reports to the live database
#   ./scripts/live-reports.sh chat      answer the chatbot, write reports and rate companies until Ctrl+C (8 hours; or --hours 2)
#   ./scripts/live-reports.sh screens   copy this Mac's saved business quality screens to the live database
#   ./scripts/live-reports.sh remove    delete the saved URL
# The URL is never printed and never written to a file. Only `publish`, `chat` and `screens` receive it, so the
# local app keeps using local data.
set -euo pipefail
SERVICE="${LIVE_REPORTS_SERVICE:-investment-analyst-live-database}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

store() { # URL on stdin, so it does not show up in the process list
  local url
  IFS= read -r url || true
  url="${url#PAPER_DATABASE_URL=}"
  url="${url//\"/}"
  if [[ ! "$url" =~ ^postgres(ql)?://[^[:space:]\'\\]+@[^[:space:]\'\\]+$ ]]; then
    echo "Not saved: that is not a full database URL (it starts with postgresql://)." >&2
    return 1
  fi
  printf 'add-generic-password -U -a "%s" -s "%s" -w "%s"\n' "$USER" "$SERVICE" "$url" | security -i >/dev/null
  [[ "$(security find-generic-password -a "$USER" -s "$SERVICE" -w)" == "$url" ]] || {
    echo "Not saved: Keychain did not keep the full URL." >&2
    return 1
  }
  echo "Saved in Keychain."
}

use_live_database() {
  cd "$ROOT/backend"
  if [[ ! -f app/chat/worker.py ]]; then
    echo "This copy of the code is too old for the live login. Run git pull on main first." >&2
    exit 1
  fi
  PAPER_DATABASE_URL="$(security find-generic-password -a "$USER" -s "$SERVICE" -w 2>/dev/null)" || {
    echo "No database URL saved. Run: ./scripts/live-reports.sh save" >&2
    exit 1
  }
  export PAPER_DATABASE_URL
  export LLM_PROVIDER=ollama LLM_MODEL=qwen4:35b-a3b LLM_SENTIMENT_MODELS='["qwen4:35b-a3b"]' LLM_TIMEOUT_SECONDS=300
}

case "${1:-}" in
  save)
    osascript -e 'text returned of (display dialog "Paste the live database URL. It is saved in your Mac Keychain and is not shown anywhere." default answer "" with hidden answer with title "Investment Analyst" buttons {"Cancel", "Save"} default button "Save" cancel button "Cancel")' | store
    ;;
  store) store ;; # for testing without the box
  publish)
    use_live_database
    # Always publish-only: the full job would add entries to the live site's track record.
    exec .venv/bin/python -m app.paper.daily --publish-only
    ;;
  chat)
    use_live_database
    # reads Indian annual reports; without it the worker still answers but does not rate companies
    .venv/bin/python -c 'import pypdf' 2>/dev/null || uv pip install --python .venv/bin/python 'pypdf>=5' || true
    # caffeinate: the Mac must not fall asleep while it answers
    exec caffeinate -i .venv/bin/python -m app.chat.worker "${@:2}"
    ;;
  screens)
    use_live_database
    exec .venv/bin/python -m app.screen.publish
    ;;
  remove)
    security delete-generic-password -a "$USER" -s "$SERVICE" >/dev/null 2>&1 && echo "Removed." || echo "Nothing was saved."
    ;;
  *)
    sed -n '2,9p' "$0"
    exit 1
    ;;
esac
