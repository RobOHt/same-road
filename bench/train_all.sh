#!/bin/sh
# Three models from one seed, one after another. About 50 minutes each on an Apple M6.
set -e
cd "$(dirname "$0")/.."
mkdir -p runs
run() { out=$1; shift; .venv/bin/python -m same_road.train --steps 8000 --blocks 3 --batch 16 --out "runs/$out" "$@" > "runs/$out.txt" 2>&1; }
run fp32
run bf16 --attention bf16
run bf16_recentred --attention bf16 --recentre
