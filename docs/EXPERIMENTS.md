# Experiment protocol and commands

Run from the repository root with the package installed. Data, runs, adapters, and reports are gitignored. Commands refuse to overwrite artifacts unless an explicit overwrite/resume option is used. Examples below assume `configs/qwen3_4b.json` and two training seeds, 42 and 43.

## 1. Freeze task partitions

```bash
vrr data build --output data/sandbox --count-per-family 150 --variants 2 \
  --seed 42 --holdout-families composition distance
vrr data check-splits --inputs data/sandbox/train.jsonl data/sandbox/dev.jsonl data/sandbox/test.jsonl
```

Sandbox families: arithmetic, temperature conversion, sorting, string transforms, distance conversion, inventory lookup, dependent compositions, and clarification requests. Scenario groups are assigned together before paraphrases. A held-out family is always test-only; held-out standalone tools are removed from training distractors. Generated prompts are template-based and are not a substitute for broad external evaluation. Inventory covers only three SKUs; clarification scoring checks the decision to clarify, not semantic quality of the follow-up question.

For public data:

```bash
# Requires acknowledging the dataset conditions and Hugging Face authentication.
vrr data download-xlam --output data/raw/xlam.jsonl
vrr data import-xlam --input data/raw/xlam.jsonl --output data/xlam --seed 42
```

The download resolves and logs the dataset commit. Import handles native arrays and JSON-encoded `tools`/`answers`, groups by full tool catalog, and normalizes primitive type labels. Catalog-disjoint is not necessarily individual-API-disjoint; use the sandbox's explicit holdout or a separately authored split for the latter claim. Imported APIs without local implementations are schema-checked, not executed. No arbitrary dataset/model code is executed.

## 2. Collect real failures and candidate responses

```bash
vrr infer --config configs/qwen3_4b.json --data data/sandbox/dev.jsonl --split dev \
  --policy fixed --limit 150 --output runs/baseline-dev
vrr failure-profile --run runs/baseline-dev --output data/failure-profile.json

vrr collect --config configs/qwen3_4b.json --data data/sandbox/train.jsonl \
  --policy fixed --samples 2 --max-retries 2 --output runs/collection
vrr data harvest --tasks data/sandbox/train.jsonl --run runs/collection \
  --output data/candidates/model.jsonl
```

`collect` accepts training-only files. Candidate selection inside inference uses public validation only; private scoring happens after the episode. `harvest` keeps successful completions, and creates preference pairs only when successful and unsuccessful candidates were sampled under the exact same prompt. A wrong initial answer and a later corrected answer have different contexts and are never directly paired.

With deterministic decoding, repeated candidates may be identical and yield no pairs; use non-zero temperature and inspect the pair count. A stronger teacher can use `--backend hf --model ...` or `--backend api --api-base https://HOST/v1 --model ... --api-key-env VRR_API_KEY`. API endpoints must return token usage. Keep credentials in environment variables. API and GPU generation are separate cost sources.

Bootstrap/debug candidates can be built without a model:

```bash
vrr data seed-candidates --tasks data/sandbox/train.jsonl --output data/candidates/seeds.jsonl
vrr data merge --inputs data/candidates/seeds.jsonl data/candidates/model.jsonl --output data/candidates/pool.jsonl
```

Constructed-corruption seeds carry an explicit origin tag; compare model-sampled-only data as an ablation. These seeds are not evidence of real self-correction. More varied tasks can be imported as canonical JSONL (see DATA_FORMAT.md) or obtained from xLAM.

## 3. Select B/C data and D preferences

```bash
vrr data select --input data/candidates/pool.jsonl --strategy uniform --count 2000 \
  --tokenizer Qwen/Qwen3-4B --token-budget 3000000 --seed 42 --output data/selected/uniform.jsonl
vrr data select --input data/candidates/pool.jsonl --strategy failure --count 2000 \
  --failure-profile data/failure-profile.json --tokenizer Qwen/Qwen3-4B --token-budget 3000000 \
  --seed 42 --output data/selected/failure.jsonl
vrr data preferences --input data/candidates/pool.jsonl --output data/selected/preferences.jsonl
```

The failure selector weights observed development error categories/families and balances family/category coverage. `--no-diversity` disables balancing. Example-count selection without `--tokenizer` is allowed for a pilot but explicitly reports that token matching was not performed. Token-budget selection uses the native serialized prompt+completion, never a word-count approximation. Because examples have different lengths, totals may undershoot the ceiling differently; inspect manifests and report the residual differences. Ensure the pool is large enough for the requested counts; the selector reports actual counts.

Inspect a sample of generated questions, completions, rejected candidates, and source/verification tags before the main training runs.

## 4. Train B, C, D, and E independently

```bash
vrr train --config configs/qwen3_4b.json --method sft --data data/selected/uniform.jsonl \
  --seed 42 --output runs/train/B/seed-42
vrr train --config configs/qwen3_4b.json --method sft --data data/selected/failure.jsonl \
  --seed 42 --output runs/train/C/seed-42
vrr train --config configs/qwen3_4b.json --method dpo --data data/selected/preferences.jsonl \
  --init-adapter runs/train/C/seed-42/adapter --learning-rate 0.000005 --max-steps 100 \
  --seed 42 --output runs/train/D/seed-42
vrr train --config configs/qwen3_4b.json --method extra-sft --data data/selected/failure.jsonl \
  --init-adapter runs/train/C/seed-42/adapter --learning-rate 0.000005 --max-steps 100 \
  --seed 42 --output runs/train/E/seed-42
```

Repeat with seed 43 or use `vrr experiment --mode training-only --conditions B C D E --seeds 42 43 --execute`. `--dry-run` on an individual training command checks inputs without importing the training stack. Training is completion-only: prompts and tool feedback are not optimization targets. Long examples are rejected by default rather than silently truncating the correct response.

DPO has two adapters over the same base: trainable C and a frozen copy of C as reference. Reference log probabilities are precomputed. Saving the final model excludes the reference adapter. E continues C with supervised learning. Equal steps in D/E are not equal compute; use the reported timings and run a separately named E control with `--max-train-seconds` set from D's measured training time. This ceiling is checked after optimizer steps, so report overshoot. Data loading and reference precomputation overhead also need reporting.

For a time-matched D/E comparison, give E the chosen examples from D's preference file and use the same continuation learning rate. Set `--warmup-ratio 0 --lr-scheduler-type constant` for both runs: otherwise E's large step ceiling can create a long warmup that suppresses its learning during the short time allowance. Give E enough maximum steps to reach the time allowance, and report actual steps and elapsed time rather than assuming exact equality. The default schedule remains cosine with a 3% warmup for ordinary runs.

## 5. Inference and adaptive repair

```bash
vrr infer --config configs/qwen3_4b.json --adapter runs/train/C/seed-42/adapter \
  --data data/sandbox/test.jsonl --split test --policy single --output runs/C-single
vrr infer --config configs/qwen3_4b.json --adapter runs/train/C/seed-42/adapter \
  --data data/sandbox/test.jsonl --split test --policy fixed --max-retries 2 --output runs/C-fixed
vrr infer --config configs/qwen3_4b.json --adapter runs/train/C/seed-42/adapter \
  --data data/sandbox/test.jsonl --split test --policy adaptive --max-retries 2 --output runs/C-adaptive
```

Without a gate file, adaptive repair retries only on runtime validation errors or truncated generations. It cannot detect all well-formed semantic errors. The fixed policy continues reviewing even when validation passes, exposing unnecessary or harmful repairs. Both policies select the first runtime-valid candidate when sampling multiple candidates, never the gold-correct one.

For a learned CPU controller:

```bash
vrr calibrate --run runs/baseline-dev --output data/gate.json
vrr infer --config configs/qwen3_4b.json --data data/sandbox/test.jsonl --split test \
  --policy adaptive --gate data/gate.json --threshold 0.5 --output runs/A-learned-gate
```

The logistic controller uses public validity/error flags, truncation, self-reported confidence, output length, and repetition. Training labels come only from development trajectories collected under the fixed policy. It estimates benefit under that collection policy, not guaranteed correctness. Collect enough examples with both beneficial and non-beneficial repairs. Tune thresholds on development data only; freeze them before final test runs. Refit on each adapted checkpoint's development traces for a checkpoint-specific gate, or explicitly study transfer of a frozen gate.

## 6. Compute-only, analysis, audit, and retention

```bash
vrr profile --operation inference --config configs/qwen3_4b.json --data data/sandbox/dev.jsonl \
  --iterations 10 --warmup 2 --output runs/profile/base-inference.json
vrr profile --operation training --method dpo --config configs/qwen3_4b.json \
  --data data/selected/preferences.jsonl --init-adapter runs/train/C/seed-42/adapter \
  --steps 3 --output runs/profile/dpo.json
vrr analyze --runs runs/C-single runs/C-fixed runs/C-adaptive --output runs/report
vrr compare --left runs/C-single --right runs/C-adaptive --output runs/comparison.json
vrr audit --run runs/C-adaptive --count 100 --output runs/audit.jsonl
```

Compute-only training uses disposable optimizer steps in a temporary directory and saves no deployable adapter. Inference profiling excludes warmup/model load; do not extrapolate prompt-length-independent throughput from a tiny sample. The HTML report is a standalone escaped trace viewer; compare accuracy, token use, invalid calls, harmful repairs, and latency. Paired bootstrap resamples task families; few families limit interval reliability. Report training-seed variation separately.

For capability retention:

```bash
vrr data download-retention --output data/retention.jsonl --limit 150
vrr infer --config configs/qwen3_4b.json --data data/retention.jsonl --split retention \
  --policy single --output runs/retention-A
vrr infer --config configs/qwen3_4b.json --adapter runs/train/C/seed-42/adapter \
  --data data/retention.jsonl --split retention --policy single --output runs/retention-C
vrr compare --left runs/retention-A --right runs/retention-C --output runs/retention-comparison.json
```

The default is a version-pinned MMLU high-school-biology subset. It requests the final option letter and uses strict normalized letter matching; explain this scoring limitation. Add separately sourced subjects for broader retention claims. Never train on these retention questions.

## 7. External BFCL evaluation

Use a pinned official BFCL checkout and a single-turn category file. Stateful multi-turn categories are deliberately rejected by this adapter.

```bash
vrr data import-bfcl --input /path/to/pinned/BFCL_CATEGORY.json --category simple_python \
  --source-revision PINNED_GIT_COMMIT --output data/bfcl/simple.jsonl
vrr infer --config configs/qwen3_4b.json --data data/bfcl/simple.jsonl --split test \
  --policy single --output runs/bfcl-A
vrr export-bfcl --run runs/bfcl-A --output runs/bfcl_predictions.jsonl
```

Imported BFCL tasks have no gold answers in the runtime. Local task-success scores remain null. The exporter produces prompting-style call strings keyed by official task IDs; malformed output is preserved. Configure the official release's registered handler/result path and run its evaluator. BFCL interfaces and formats vary by release: this bridge is not a claim that its output has passed every official category/evaluator. Report the exact category, checkout commit, model settings, sample count, and official score. Never present a local sandbox score as BFCL.

## Interpretation boundaries

No scientific results are bundled. All mock metrics are infrastructure tests. Constructed data, narrow tool families, exact-match external checks, small retention subsets, two-seed studies, and template-generated queries require explicit limitations. Verified execution does not prove user-intent correctness; audit semantics. API teacher/judge use, reference precomputation, failed runs, and rental idle time belong in the final cost accounting.
