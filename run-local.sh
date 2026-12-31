#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec uv run --no-project --python 3.11.9 --with-requirements requirements.txt python -B scripts/verify_workspace.py --oof
