#!/usr/bin/env bash
set -euo pipefail
if [ -x ".venv/bin/python" ]; then
  .venv/bin/python run.py
else
  python3 run.py
fi
