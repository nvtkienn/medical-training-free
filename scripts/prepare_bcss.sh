#!/usr/bin/env bash
# Resample BCSS ROIs + cut tiles.  Usage: bash scripts/prepare_bcss.sh [configs/paths.server.yaml]
set -euo pipefail
PATHS=${1:-configs/paths.local.yaml}
python -m tfseg.data.prepare_patches --paths "$PATHS" --data configs/data.yaml
