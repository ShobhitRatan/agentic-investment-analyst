#!/usr/bin/env bash
# One-time Mac setup: Python 3.13 env, LightGBM's OpenMP runtime, frontend packages.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/backend"
uv venv --clear --python 3.13 .venv
uv pip install -e '.[dev,screen]'
if [[ ! -f .env ]]; then
  cp .env.example .env
fi

PYVER="$(.venv/bin/python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
LIBDIR=".venv/lib/python${PYVER}/site-packages/lightgbm/lib"
DYLIB="$LIBDIR/lib_lightgbm.dylib"
if ! .venv/bin/python -c "import lightgbm" >/dev/null 2>&1; then
  echo "LightGBM needs libomp. Fetching the Homebrew bottle into .vendor/libomp."
  VENDOR="$ROOT/.vendor/libomp"
  mkdir -p "$VENDOR"
  TOKEN="$(curl -fsSL "https://ghcr.io/token?scope=repository:homebrew/core/libomp:pull" | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["token"])')"
  # arm64 bottle for macOS 27 (Golden Gate). Update the digest if the formula version changes.
  DIGEST="81c2c3fbb09bbf5cebea7b86959f2629f1b50744311509c333323bc1720c6ac2"
  curl -fsSL -H "Authorization: Bearer $TOKEN" -o /tmp/libomp-bottle.tar.gz \
    "https://ghcr.io/v2/homebrew/core/libomp/blobs/sha256:${DIGEST}"
  echo "${DIGEST}  /tmp/libomp-bottle.tar.gz" | shasum -a 256 -c
  tar -xzf /tmp/libomp-bottle.tar.gz -C "$VENDOR"
  LIBOMP="$(find "$VENDOR" -name libomp.dylib | head -1)"
  cp "$LIBOMP" "$LIBDIR/libomp.dylib"
  install_name_tool -change @rpath/libomp.dylib @loader_path/libomp.dylib "$DYLIB"
fi
.venv/bin/python -c "import lightgbm, app.main; print('backend imports ok')"

cd "$ROOT/frontend"
npm install
echo "Setup complete. Start with ./scripts/dev-mac.sh"
echo "Then train the volatility models from backend/:"
echo "  .venv/bin/python -m app.models.train --market US --default-params"
echo "  .venv/bin/python -m app.models.train --market IN --default-params"
