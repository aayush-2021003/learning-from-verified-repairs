# Data and artifact contracts

All task/candidate files are UTF-8 JSONL. One object per line. File hashes, model settings, software versions, and Git commit are recorded with run artifacts; no credentials or full environment dumps are recorded.

## Task

```json
{"id":"example-1","family":"arithmetic","group_id":"scenario-1","split":"train","query":"Add 2 and 3.","tools":[{"name":"calculator","description":"Apply an operation.","parameters":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"},"operation":{"type":"string","enum":["add","subtract","multiply","divide"]}},"required":["a","b","operation"],"additionalProperties":false}}],"expected":[{"name":"calculator","arguments":{"a":2,"b":3,"operation":"add"}}],"source":"custom"}
```

Use `train`, `dev`, `test`, or `retention` for split. All paraphrases of one scenario share `group_id`. `expected` is private grading information. The public inference function accepts only query/tools, never an entire labeled task. Tool implementations run only when their contracts exactly match the registered deterministic sandbox tools; arbitrary function names or model code are never executed.

Response contract:

```json
{"calls":[{"name":"calculator","arguments":{"a":2,"b":3,"operation":"add"}}],"confidence":0.8}
```

For dependent calls, an argument can reference `"$0"` or `"$0.field"`, where the index is a preceding call. Use `{"clarification":"..."}` when inputs are missing. Confidence is optional, model-reported, and not trusted as calibrated accuracy.

Supported validator schema types: object, array, string, number, integer, boolean, and null, with nested properties/items, required fields, enums, and `additionalProperties=false`. This is a subset, not a full JSON Schema implementation. Imported APIs can require an external semantic validator/evaluator. The runtime does not use gold outcomes to manufacture execution feedback.

## Candidate / preference example

Created by `data seed-candidates` or `data harvest`, with:

- `id`, `task_id`, `family`, `group_id`, `split`.
- `messages`: exact public conversation ending in the user request/feedback.
- `completion`: verified successful assistant response.
- `rejected`: optional unsuccessful response sampled/constructed under that same context.
- `context_hash`: hash of the shared messages; validated before DPO.
- `verified`, `rejected_verified`, `failure_category`, and `origin`.

Only `train` records are accepted by selection, preference construction, and training. A preference pair never combines a pre-feedback output with a post-feedback output. Constructed corruptions are tagged; audit and report their proportion. Use `data verify --input CANDIDATES --tasks ORIGINAL_TRAIN_TASKS --output REPORT.json` to re-grade completions against their source tasks.

## Run directory

```text
manifest.json          # Exact configuration and dataset fingerprint
traces.jsonl           # One completed task per line, candidates/feedback/token/time/grade
summary.json          # Aggregate metrics; unlabeled external scores remain null
```

Private scores are added after the inference episode finishes. They cannot change model inputs, feedback, candidate selection, or stopping decisions.

Training directories contain `manifest.json`, `training_metrics.json`, final `adapter/`, and optional `checkpoint-N/` optimizer snapshots. The final DPO adapter excludes its frozen reference. Profile artifacts store timings and peak allocated/reserved memory, with warmup limitations stated. Never commit model weights, raw datasets, secrets, or private user data.
