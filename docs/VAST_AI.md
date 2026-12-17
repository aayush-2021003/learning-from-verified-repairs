# Running on Vast.ai

This project never creates or rents an instance. Rent a GPU yourself, connect using the SSH command shown in the Vast.ai console, and run the commands below inside it.

## Instance and installation

Start with one RTX 3090 (24 GB), at least 32 GB host RAM, and approximately 80-100 GB disk. Use a Linux x86-64 CUDA/PyTorch-compatible image with Python 3.10-3.12 and a driver supporting CUDA 12.6. Run `nvidia-smi` before installing. Profile before committing to long runs: a model that fits in inference does not establish that DPO or your chosen sequence length fits in training.

```bash
git clone https://github.com/aayush-2021003/learning-from-verified-repairs.git
cd learning-from-verified-repairs
bash scripts/bootstrap_vast.sh
source .venv/bin/activate
```

The bootstrap script creates an isolated environment, installs an explicit CUDA 12.6 PyTorch wheel and the pinned ML stack, verifies CUDA, and runs CPU/core tests. It does not modify your system driver. Avoid mixing this environment with an image's preinstalled global packages.

For gated datasets/checkpoints, accept their conditions on Hugging Face and use `hf auth login` inside the instance. Do not put tokens in configurations, Git remotes, or shell scripts. Public Qwen3-4B experiments do not require a GitHub token.

## Start with a smoke run

```bash
bash scripts/smoke_cpu.sh
vrr data build --output data/sandbox --count-per-family 150 --holdout-families composition distance
vrr data seed-candidates --tasks data/sandbox/train.jsonl --output data/candidates/seeds.jsonl
vrr profile --operation inference --config configs/qwen3_4b.json \
  --data data/sandbox/dev.jsonl --iterations 5 --output runs/profile/inference.json
vrr data select --input data/candidates/seeds.jsonl --count 32 --output data/selected/smoke.jsonl
vrr profile --operation training --method sft --config configs/qwen3_4b.json \
  --data data/selected/smoke.jsonl --steps 3 --output runs/profile/sft.json
```

The mock backend exercises infrastructure only. Synthetic-corruption seeds are a bootstrap/debug dataset. For the research study, collect actual model failures and same-context candidate pairs; follow [EXPERIMENTS.md](EXPERIMENTS.md).

## Separate experiment modes

Each command does only its named stage. Nothing starts training as a side effect of inference or analysis.

```bash
# Inference only: original model, no adapter training
vrr infer --config configs/qwen3_4b.json --data data/sandbox/dev.jsonl \
  --split dev --policy fixed --max-retries 2 --limit 150 --output runs/baseline-dev

# Compute only: timings/memory, no persistent trained adapter
vrr profile --operation training --method sft --config configs/qwen3_4b.json \
  --data data/selected/smoke.jsonl --steps 3 --output runs/profile/sft-probe.json

# Training only: no benchmark inference is automatically launched
vrr train --config configs/qwen3_4b.json --method sft \
  --data data/selected/uniform.jsonl --output runs/train/B/seed-42 --seed 42

# Analysis only: no model load, GPU, or network required
vrr analyze --runs runs/baseline-dev --output runs/report-baseline
```

For a matrix with explicit mode flags:

```bash
# Prints commands by default. Add --execute only when ready to run them.
vrr experiment --mode training-only --conditions B C D E --seeds 42 43
vrr experiment --mode inference-only --conditions A B C D E --seeds 42 43
vrr experiment --mode compute-only --conditions A --seeds 42
vrr experiment --mode analysis-only --conditions A B C D E --seeds 42 43
```

The matrix expects the dataset and adapter locations documented in EXPERIMENTS.md. D/E require the C checkpoint for the corresponding seed. Analysis requires the requested inference runs to exist. The matrix's adaptive setting uses the runtime-validator rule; run `vrr infer --gate ...` explicitly to evaluate a learned gate.

## Persistence, resume, and budget

Use `tmux` or another persistent shell for long jobs. Use a persistent instance disk and copy artifacts off the instance before destroying it.

```bash
tmux new -s repair
# Run your chosen command; detach with Ctrl-b d and reconnect with tmux attach -t repair.
```

Inference `--resume` requires identical data, model configuration, policy, seed, and task limit. It skips completed task IDs. If a hard interruption leaves an incomplete final JSONL line, the reader fails loudly: back up the file and remove only that partial trailing line before resuming. Never delete complete traces to improve a score.

Training saves optimizer checkpoints at `--save-steps` intervals. Resume with the same command/config/output plus `--resume-from runs/train/C/seed-42/checkpoint-100`. A final `adapter/` folder is for inference or a new continuation experiment; it is not an optimizer/RNG resume checkpoint.

At the assumed $0.40/hour, multiply actual rented hours by 0.40. Episode-cost estimates exclude loading and idle time. Training metrics include separate training and end-to-end timing. API invoices, disk charges, downloads, and idle rental remain additional costs. A token ceiling is checked before each generation call and can overshoot by the final call; compare actual token use.

Before a long run:

- Inspect profile artifacts for peak VRAM and throughput.
- Reduce `--max-length`, `--max-new-tokens`, or microbatch size if needed. Gradient accumulation changes effective batch size, not activation memory per microbatch.
- Preflight training using `--dry-run`; this validates records without loading model weights.
- Verify that examples are not dropped for length unless you intentionally choose `--drop-long`; report all dropped IDs.

## Local API and trace viewer

```bash
vrr serve --config configs/qwen3_4b.json --adapter runs/train/C/seed-42/adapter --port 8000
```

The service binds to `127.0.0.1` by default. Forward port 8000 over SSH to access `GET /health` and `POST /repair`. Supply `query`, `tools`, and optionally `policy` and `seed`; the endpoint rejects `expected` answers. It performs no private benchmark grading.

`vrr analyze` writes a standalone `index.html`, summary CSV, and JSON. Download the report and open it locally to inspect per-task traces. All model text is HTML-escaped.

## Supported scope

Qwen3-4B is the primary target. Core tests run without ML packages; tiny CPU-model tests exercise actual SFT, DPO, continuation, and inference APIs. A CUDA/3090 run must still validate bitsandbytes kernels, exact memory, and real-model throughput. Other model-family configs are starting points, not claims of completed GPU validation.

References: [Vast.ai SSH](https://docs.vast.ai/guides/instances/connect/ssh), [PyTorch wheels](https://pytorch.org/get-started/previous-versions/), [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization).
