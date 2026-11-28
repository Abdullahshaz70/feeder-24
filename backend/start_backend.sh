#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
python_bin=python3
[ ! -x .venv/bin/python ] || python_bin=.venv/bin/python
exec "$python_bin" -B -m uvicorn app:app --host 127.0.0.1 --port 8000 --no-proxy-headers
