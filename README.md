# Learning from Verified Repairs

Studying how small language models can learn from execution-verified repairs and allocate inference computation more effectively.

**Status:** Modular experiment implementation. No full-model scientific results are claimed. CPU infrastructure tests and tiny-model ML smoke tests are provided; validate CUDA memory and throughput on your rented GPU before running the study.

**Starting model:** [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B). We will start with this checkpoint, establish the pipeline, and then replicate the main comparison on another model family.

## Running the code

The `vrr` CLI keeps data preparation, training, inference, compute profiling, and analysis independent. It never rents GPUs or starts a paid service.

```bash
# Inside an already rented Linux/CUDA Vast.ai instance:
bash scripts/bootstrap_vast.sh
source .venv/bin/activate

# Infrastructure smoke test: no model download or GPU required.
bash scripts/smoke_cpu.sh

# Print an experiment matrix; add --execute when the inputs are prepared.
vrr experiment --mode training-only --conditions B C D E --seeds 42 43
vrr experiment --mode inference-only --conditions A B C D E --seeds 42 43
vrr experiment --mode compute-only --conditions A --seeds 42
vrr experiment --mode analysis-only --conditions A B C D E --seeds 42 43
```

| Stage | Independent commands | Outputs |
| --- | --- | --- |
| Data | `vrr data build`, `download-xlam`, `import-xlam`, `select`, `preferences` | Grouped splits, verified candidate records, selection manifests |
| Model trace collection | `vrr collect`, `vrr data harvest` | Training-only successes/failures and same-context preference pairs |
| Post-training | `vrr train --method sft\|dpo\|extra-sft` | Adapters, optimizer checkpoints, measured training metrics |
| Inference | `vrr infer --policy single\|fixed\|adaptive` | Resumable task traces, grades, tokens, latency |
| Compute only | `vrr profile --operation inference\|training` | Timing and memory probes; no saved deployable training adapter |
| CPU analysis | `vrr analyze`, `compare`, `audit`, `failure-profile`, `calibrate` | HTML trace viewer, CSV/JSON metrics, paired intervals, audits, gate |
| Demonstration | `vrr serve` | Local `/health` and `/repair` API, accessible through an SSH tunnel |

Read **[Vast.ai setup](docs/VAST_AI.md)**, **[the command-by-command experiment protocol](docs/EXPERIMENTS.md)**, and **[data/artifact formats](docs/DATA_FORMAT.md)** before the main experiments. Qwen3-4B is the primary target; other model configs are starting points requiring their own GPU validation. BFCL interchange is restricted to single-turn categories and requires the pinned official evaluator for an official score.

For CPU-only development:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
bash scripts/smoke_cpu.sh
# Optional actual HF/PEFT/TRL smoke tests with a locally created tiny model:
python -m pip install -e '.[ml]'
VRR_RUN_ML_TESTS=1 python -m unittest discover -s tests -p test_ml.py -v
```

## Research question

**Can post-training on verified repairs reduce inference-time retries while preserving general capability and generalizing to unseen tools?**

We will investigate:

- Whether failure-aware selection of verified examples improves learning over uniform selection.
- Whether preference optimization adds value beyond supervised fine-tuning and additional SFT compute.
- When an inference-time repair is useful, unnecessary, or harmful.
- Whether improvements transfer to unfamiliar tool compositions and another model family.

The study connects synthetic-data generation, supervised and preference-based post-training, evaluation, adaptive inference, and deployment.

## Models

The models below are candidates and reference baselines, not a commitment to run the full experiment matrix on every checkpoint. The first complete study will use **Qwen3-4B**.

| Family / checkpoint | Planned role | Considerations |
| --- | --- | --- |
| **Qwen3-4B** | **Initial primary student** | Use the original `Qwen/Qwen3-4B` checkpoint. Pin its revision and explicitly control thinking mode. |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | Smaller-model comparison | Repeat the central comparison if a size study is useful. |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Optional stronger baseline or teacher | Run separately from student training; account for generation cost. |
| [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | Cross-family replication candidate | Use its native chat/tool template and the common task evaluator. |
| [Gemma-3-4B-it](https://huggingface.co/google/gemma-3-4b-it) | Cross-family replication candidate | Use a text-only training path and measure actual memory use. |
| [Gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) / [Gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | Additional Gemma candidates | Effective model names differ from total weight counts: approximately 5.1B / 8B including embeddings. Profile before selecting. |
| [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | Cross-family replication candidate | Open supervised and preference-training recipes make it useful for reproducible experiments. |
| [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | Additional compact-model candidate | Evaluate tool use, repair behaviour, throughput, and training support in a small pilot. |
| [FunctionGemma-270M-it](https://huggingface.co/google/functiongemma-270m-it) | Optional specialized small-model baseline | Function-calling specialization; its scope differs from a general-purpose assistant. |

<details>
<summary>Other models discussed as development or literature baselines</summary>

- **Qwen3-0.6B:** very small development or scaling baseline.
- **Qwen3-4B-Instruct-2507:** alternative instruction checkpoint; do not treat it as identical to the original Qwen3-4B or attribute revision differences solely to size.
- **Qwen2.5-0.5B / 1.5B / 3B / 7B Instruct:** earlier compact instruction-model baselines. License terms vary by checkpoint.
- **Qwen2.5-Math-1.5B / 7B:** reasoning-specific baselines for a possible mathematics extension.
- **Llama-3.2-1B-Instruct** and **Llama-3.1-8B-Instruct:** smaller and larger Llama comparisons.
- **Gemma-3-270M / 1B** and **SmolLM2-1.7B:** smaller development or scaling references; distinguish base and instruction-tuned checkpoints.
- **Phi-3-mini (3.8B):** historical compact reasoning-model reference.
- **TinyAgent-1.1B / 7B** and **xLAM-1B / 7B:** specialized tool-use checkpoints from related work, useful as task-specific references.

These are optional extensions. Their mention does not imply that their original training recipes fit a single consumer GPU.

</details>

## Data and task environment

### Training and development

- **Public seeds:** [Salesforce xLAM / APIGen function-calling data](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k). Access requires acknowledging its conditions.
- **Synthetic pool:** start with approximately **3,000-5,000 candidate examples** combining public seeds and generated tool-use/repair conversations.
- **SFT budget:** approximately **1,500-2,000 selected examples** per condition, with matched training-token budgets.
- **Preference data:** approximately **500 verified chosen/rejected pairs**. Both responses must be evaluated under the **same prompt and feedback context**.
- **Environment:** a small sandbox of deterministic executable tools for checking arguments, outputs, dependencies, and final task outcomes. Use simulated tasks rather than live external accounts.

Generate variation in constraints, argument structures, ambiguity, tool combinations, and error categories. Log which examples fail verification and why. Check schema validity, execute runnable tools, and audit semantic correctness; valid formatting alone is insufficient.

### Evaluation

- A separate executable task suite with held-out tool families and task compositions.
- A pinned, clearly identified subset of [Berkeley Function Calling Leaderboard (BFCL)](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) categories as an external check. Report subset scores as subset scores, not official overall leaderboard results.
- A fixed **100-200-prompt capability-retention set** drawn from disjoint public instruction/reasoning examples. Finalize and version its exact sources before training.

Split by underlying scenario/tool family **before** paraphrase expansion and deduplicate across partitions. Keep final test prompts and answers outside data generation, example selection, controller fitting, and hyperparameter tuning.

## Experimental design

### 1. Establish the Qwen3-4B baseline

Evaluate first attempts and one feedback-driven repair on approximately **150 development tasks**. Run a short SFT smoke test, recording peak VRAM and throughput. Freeze data splits, evaluation rules, and the initial recipe before the main comparisons.

### 2. Compare post-training conditions

| ID | Condition | Purpose |
| --- | --- | --- |
| A | Original checkpoint | Establish initial capability and repair behaviour. |
| B | Uniform-data SFT | Randomly select verified examples from the common candidate pool. |
| C | Failure-aware SFT | Select verified repairs for failure coverage and diversity from the same pool. |
| D | C followed by DPO | Test whether preference learning adds value over repair-focused SFT. |
| E | C followed by additional SFT | Control for the additional optimization budget used by DPO. |

Fix the starting checkpoint and training recipe for B versus C. Match SFT training-token budgets and report example lengths, total tokens, GPU time, and generation/verification cost. For D versus E, predeclare the compute-matching rule and report any residual token or wall-clock differences.

Use **two training seeds** initially; add a third to the main comparison if affordable. Report variability rather than treating a single run as conclusive.

### 3. Compare inference policies

Across the relevant checkpoints, compare:

1. **Single attempt:** no repair.
2. **Fixed retries:** a predetermined repair budget.
3. **Adaptive repair:** accept, repair, or stop using available validation signals, with a maximum of two retries.

Fit thresholds/controllers only on development data. Test answers must not guide candidate selection or stopping. Include verifier calls, input/output tokens, and latency in the budget. Evaluate quality-cost curves rather than assuming that equal retry counts imply equal compute.

### 4. Run focused ablations and replication

- Remove diversity-aware selection while retaining failure targeting.
- Compare detailed execution feedback with generic feedback.
- Separate formatting improvements from semantic/task improvements.
- Repeat **B versus C** on one of Llama, Gemma, SmolLM3, or Phi after a small capability/memory pilot.
- Keep task semantics and evaluation consistent while using each model's native template. Report tokenizer, architecture, and checkpoint differences as potential confounds.

## Metrics and analysis

**Primary outcome:** held-out task success versus total inference tokens and cost.

Additional measures:

- First-attempt success and the fraction of errors recovered by repair.
- Harmful repairs that turn correct outputs into incorrect ones.
- Invalid calls, unnecessary calls, and errors by category.
- Generalization to unfamiliar tools/compositions and capability retention.
- p50/p95 latency, GPU time, and generation/verification/training costs.
- Paired bootstrap confidence intervals clustered by task family, with seed-level results reported separately.
- Human audit of approximately **100 generated or evaluated examples**, including verifier mistakes.

Analyze how post-training changes the need for inference-time repairs. Validate latency with live runs; cached replay alone does not establish wall-clock savings. SFT and DPO demonstrate supervised and preference-based post-training; online RL is an optional extension, not part of the initial claim.

## Compute and timeline

- **Hardware:** one RTX 3090, 24 GB VRAM; start with QLoRA, short sequences, small microbatches, gradient accumulation, and gradient checkpointing. Keep teacher generation separate from student training.
- **GPU planning envelope:** **150-250 GPU-hours**, or **$60-100 at an assumed $0.40/hour**.
- **Total planning budget:** approximately **$100-180**, including modest teacher/API use, storage, and reruns. These are unmeasured estimates; update after the Qwen3-4B pilot. Sustained serving costs are outside this envelope.
- **Weeks 1-2:** baseline, smoke test, frozen splits, verified data, and evaluator.
- **Weeks 3-4:** SFT/DPO and inference-policy comparisons.
- **Week 5:** focused ablations, cross-family replication, analysis, and report.

## Deliverables

- Versioned datasets, verification records, configurations, and adapters.
- Reproducible evaluation scripts and per-task traces.
- Ablation tables, quality-cost curves, retention results, and failure analysis.
- A concise research report with limitations and negative results.
- A small inference API and trace viewer showing repair decisions and cost.

The repository contains the implementation and protocol. Dataset files, trained adapters, and run outputs are gitignored; record actual study results after completing and auditing the experiments.

## References

- [APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets](https://arxiv.org/abs/2406.18518)
- [ToolRL: Reward is All Tool Learning Needs](https://arxiv.org/abs/2504.13958)
- [TinyAgent: Function Calling at the Edge](https://arxiv.org/abs/2409.00608)
- [Internalizing Tool Knowledge in Small Language Models via QLoRA Fine-Tuning](https://arxiv.org/abs/2605.17774)
- [SmolLM3 training recipe](https://huggingface.co/blog/smollm3)
- [Hugging Face PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization)
- [TRL DPO trainer](https://huggingface.co/docs/trl/dpo_trainer)
