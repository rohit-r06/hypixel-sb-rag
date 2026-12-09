#!/usr/bin/env bash
set -euo pipefail
cd /home/rohitr06/personal_projects/hypixel-sb-rag
export PYTHONPATH=src
exec .venv/bin/python -m hypixel_sb_rag.query.rag --serve --host 127.0.0.1 --port 8000
