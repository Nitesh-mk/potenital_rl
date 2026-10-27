#!/bin/bash
# usage: run_info_eval.sh CONFIG [CONFIG...]
cd "$(dirname "$0")"
for c in "$@"; do
  for st in A B C select heldout; do
    python info_rule_eval.py $c --stage $st --out info_eval/$c.json || exit 1
  done
done
