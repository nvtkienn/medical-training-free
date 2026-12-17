#!/usr/bin/env bash
# Episode manifests (K=1 by default; add more K for RQ1).  Usage: bash scripts/make_episodes.sh PATHS [K...]
set -euo pipefail
PATHS=${1:-configs/paths.local.yaml}; shift || true
python -m tfseg.data.episodes --paths "$PATHS" --data configs/data.yaml ${@:+--shots "$@"}
