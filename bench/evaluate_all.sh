#!/bin/sh
# Everything on the page, from the test scenes. Waits for training to end. About 20 minutes on an Apple M6.
set -e
cd "$(dirname "$0")/.."
while pgrep -f bench/train_all.sh > /dev/null; do sleep 20; done
for r in fp32 bf16 bf16_recentred; do
  grep -q '"step": 8000' "runs/$r/log.jsonl" || { echo "$r did not finish"; exit 1; }
done
for r in fp32 bf16 bf16_recentred; do
  .venv/bin/python -m same_road.evaluate "runs/$r" --n 512 --rollouts 128 --out "results/$r.json" > "runs/eval_$r.txt" 2>&1
done
PYTHONPATH=. .venv/bin/python bench/cause.py runs/fp32 --data data/test.npz --n 64 --device mps --out results/cause.json
tail -n 1 runs/eval_*.txt
