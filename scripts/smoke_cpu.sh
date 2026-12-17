#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
SMOKE_ROOT="${1:-$(mktemp -d)}"
mkdir -p "$SMOKE_ROOT"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m vrr data build --output "$SMOKE_ROOT/data" --count-per-family 30 --holdout-families composition
python -m vrr data seed-candidates --tasks "$SMOKE_ROOT/data/train.jsonl" --output "$SMOKE_ROOT/candidates.jsonl"
python -m vrr infer --backend mock --data "$SMOKE_ROOT/data/dev.jsonl" --split dev --policy fixed --output "$SMOKE_ROOT/dev"
python -m vrr failure-profile --run "$SMOKE_ROOT/dev" --output "$SMOKE_ROOT/failures.json"
python -m vrr data select --input "$SMOKE_ROOT/candidates.jsonl" --strategy failure --failure-profile "$SMOKE_ROOT/failures.json" --count 30 --output "$SMOKE_ROOT/selected.jsonl"
python -m vrr data preferences --input "$SMOKE_ROOT/candidates.jsonl" --output "$SMOKE_ROOT/preferences.jsonl"
python -m vrr train --data "$SMOKE_ROOT/selected.jsonl" --output "$SMOKE_ROOT/not-trained" --dry-run
python -m vrr infer --backend mock --data "$SMOKE_ROOT/data/test.jsonl" --split test --policy adaptive --output "$SMOKE_ROOT/test"
python -m vrr profile --backend mock --operation inference --data "$SMOKE_ROOT/data/dev.jsonl" --output "$SMOKE_ROOT/profile.json"
python -m vrr analyze --runs "$SMOKE_ROOT/dev" "$SMOKE_ROOT/test" --output "$SMOKE_ROOT/report"
printf '\nInfrastructure-only smoke artifacts: %s\n' "$SMOKE_ROOT"
