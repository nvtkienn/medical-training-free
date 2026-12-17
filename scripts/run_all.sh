#!/usr/bin/env bash
# Server: run every method on every episode, one process per GPU (queries sharded), then evaluate.
#   bash scripts/run_all.sh configs/paths.server.yaml "prototype insid3 persam gfsam medpro" 8
set -euo pipefail
PATHS=${1:-configs/paths.server.yaml}
METHODS=${2:-"prototype insid3 persam gfsam medpro"}
NGPU=${3:-8}
EPI=$(python -c "import yaml;print(yaml.safe_load(open('$PATHS'))['episodes_dir'])")
OUT=$(python -c "import yaml;print(yaml.safe_load(open('$PATHS'))['out_dir'])")
mkdir -p "$OUT/logs"
for M in $METHODS; do
  echo "=== $M ==="
  for ((g=0; g<NGPU; g++)); do
    CUDA_VISIBLE_DEVICES=$g python -m tfseg.run --method "$M" --paths "$PATHS" \
      --episodes "$EPI/*.json" --shard $g --num-shards $NGPU > "$OUT/logs/${M}_gpu$g.log" 2>&1 &
  done
  wait
  python -m tfseg.eval.evaluate --runs "$OUT/$M/*" --paths "$PATHS"
done
python -m tfseg.eval.summarize --out-dir "$OUT" --metric dice
