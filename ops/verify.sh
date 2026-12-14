#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -d ".venv/bin" ]]; then
  export PATH="$ROOT_DIR/.venv/bin:$PATH"
fi

ruff format --check .
ruff check .
MYPYPATH=src:. mypy --explicit-package-bases --follow-imports=silent src/traffic_vn ops tests
pytest tests/unit -q
