#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -d ".venv/bin" ]]; then
  export PATH="$ROOT_DIR/.venv/bin:$PATH"
fi

ruff format --check .
ruff check .
mypy src/traffic_vn
pytest tests/unit -q
