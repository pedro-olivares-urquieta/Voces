#!/usr/bin/env bash
# Setup Linux (desarrollo / cloud). El objetivo de producto es Windows.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt -e ".[dev]"
echo
echo "Stack ML opcional: pip install -r requirements-ml.txt"
echo "doctor: python -m assistant.doctor"
echo "tests:  pytest"
