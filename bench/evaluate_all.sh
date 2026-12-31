#!/bin/sh
# Everything on the page, from the test scenes. About 25 minutes on an Apple M6.
set -e
cd "$(dirname "$0")/.."
[ -d runs ] && dir=runs || dir=trained
for r in fp32 bf16 mixed; do
  .venv/bin/python -m same_road.evaluate "$dir/$r" --n 512 --rollouts 128 --out "results/$r.json"
done
PYTHONPATH=. .venv/bin/python bench/cause.py "$dir/fp32" --data data/test.npz --n 64 --device mps --out results/cause.json
