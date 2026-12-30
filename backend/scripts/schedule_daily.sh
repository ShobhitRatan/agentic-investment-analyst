#!/usr/bin/env bash
# Runs the daily paper-trading job on this Mac at 20:30 and 23:30 local time, Monday to Friday.
#   ./scripts/schedule_daily.sh            create or update (sets up Python the first time)
#   ./scripts/schedule_daily.sh 21:15      the same, with another first time
#   ./scripts/schedule_daily.sh setup      only set up Python
#   ./scripts/schedule_daily.sh status     is it scheduled, and how did the last run end
#   ./scripts/schedule_daily.sh remove     delete the schedule
# It is the backup for the Windows task (schedule_daily.ps1, 18:30): it skips every market that already has
# the day's decisions. Either computer does the monthly retraining, whichever gets to it first; new agents
# are shared through the database. That can take hours, and the Mac stays awake for it if the lid is open.
# The 23:30 run only does what is still missing: Yahoo can publish a day's Indian prices many hours late.
# If the Mac is asleep at that time, the job runs when it wakes; if it is shut down, that day is skipped.
set -euo pipefail
LABEL="com.invest-agent.daily"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME/Library/Logs/invest-agent-daily.log"
BACKEND="$(cd "$(dirname "$0")/.." && pwd)"
# Outside the project, so OneDrive does not upload it.
VENV="${INVEST_AGENT_VENV:-$HOME/.local/share/invest-agent/venv}"
MODEL="${INVEST_AGENT_MODEL:-qwen3.5:9b}" # the Ollama model that labels headlines and writes summaries
DOMAIN="gui/$(id -u)"

setup() {
  [[ -x "$VENV/bin/python" ]] || python3.13 -m venv "$VENV"
  local work
  work="$(mktemp -d)"
  "$VENV/bin/python" - "$BACKEND/pyproject.toml" "$work" <<'PY'
import sys, tomllib
from pathlib import Path
config = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out = Path(sys.argv[2])
(out / "requirements.txt").write_text("\n".join(
    config["project"]["dependencies"] + config["project"]["optional-dependencies"]["rl"]))  # rl: retraining
# The saved models need the versions they were trained with.
(out / "constraints.txt").write_text("\n".join(config["tool"]["uv"]["constraint-dependencies"]))
PY
  "$VENV/bin/python" -m pip install -q --disable-pip-version-check -r "$work/requirements.txt" -c "$work/constraints.txt"
  rm -r "$work"
  if ! "$VENV/bin/python" -c "import lightgbm" >/dev/null 2>&1; then
    # LightGBM needs OpenMP, which macOS lacks. scikit-learn ships a copy.
    local site
    site="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
    cp "$site/sklearn/.dylibs/libomp.dylib" "$site/lightgbm/lib/libomp.dylib"
    install_name_tool -change @rpath/libomp.dylib @loader_path/libomp.dylib "$site/lightgbm/lib/lib_lightgbm.dylib"
  fi
  (cd "$BACKEND" && "$VENV/bin/python" -c "import app.paper.daily; print('Python is ready')")
}

install() { # HH:MM
  [[ "$1" =~ ^([01]?[0-9]|2[0-3]):([0-5][0-9])$ ]] || { echo "Not a time: $1 (use HH:MM)" >&2; exit 1; }
  local time="$1"
  if ! grep -Eq '^PAPER_DATABASE_URL="?postgres' "$BACKEND/.env" 2>/dev/null; then
    echo "PAPER_DATABASE_URL is not set in backend/.env, so the live site would not see the results." >&2
    exit 1
  fi
  setup
  mkdir -p "$(dirname "$PLIST")" "$(dirname "$LOG")"
  "$VENV/bin/python" - "$PLIST" "$LABEL" "$BACKEND" "$VENV" "$LOG" "$MODEL" "$time" <<'PY'
import plistlib, sys
path, label, backend, venv, log, model, time = sys.argv[1:]
hour, minute = map(int, time.split(":"))
job = {
    "Label": label,
    # caffeinate: the Mac must not fall asleep during the job
    "ProgramArguments": ["/usr/bin/caffeinate", "-i", f"{venv}/bin/python", "-m", "app.paper.daily",
                         "--skip-if-done"],
    "WorkingDirectory": backend,
    # OneDrive keeps some files online only; without this, reading one fails in a background job.
    "MaterializeDatalessFiles": True,
    "EnvironmentVariables": {"LLM_PROVIDER": "ollama", "LLM_MODEL": model, "LLM_TIMEOUT_SECONDS": "300",
                             "LLM_SENTIMENT_MODELS": f'["{model}"]'},
    "StartCalendarInterval": [{"Weekday": d, "Hour": h, "Minute": m}
                              for d in range(1, 6) for h, m in ((hour, minute), (23, 30))],
    "StandardOutPath": log,
    "StandardErrorPath": log,
}
with open(path, "wb") as f:
    plistlib.dump(job, f)
PY
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  launchctl bootstrap "$DOMAIN" "$PLIST"
  echo "Scheduled for $time and 23:30, Monday to Friday. Log: $LOG"
}

case "${1:-20:30}" in
  setup) setup ;;
  status)
    launchctl print "$DOMAIN/$LABEL" 2>/dev/null | grep -E "^[[:space:]]*(state|runs|last exit code) =" || echo "Not scheduled."
    [[ ! -f "$LOG" ]] || tail -n 5 "$LOG"
    ;;
  remove)
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    rm -f "$PLIST"
    echo "Removed."
    ;;
  *) install "${1:-20:30}" ;;
esac
