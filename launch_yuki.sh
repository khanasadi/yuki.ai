#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python bootstrap.py
exec .venv/bin/python app.py --open "$@"
