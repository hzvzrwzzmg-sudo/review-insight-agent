#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export DEMO_MODE="${DEMO_MODE:-true}"
exec streamlit run streamlit_app.py --server.port "${PORT:-8501}" --server.address 0.0.0.0
