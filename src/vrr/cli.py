"""Independent data, training, inference, profiling, and analysis commands."""
import argparse
from dataclasses import fields
import json
from pathlib import Path
import sys

from .io import assert_disjoint, environment, read_jsonl, write_json
from .training import TrainingConfig


def model_flags(parser):
    parser.add_argument("--config", help="Flat JSON configuration; explicit flags take precedence")
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--quantization", choices=["none", "4bit", "8bit"])
    parser.add_argument("--device", choices=["cuda", "cpu"])
    parser.add_argument("--attention", choices=["sdpa", "eager", "flash_attention_2"])
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--hourly-price", type=float)


def generation_flags(parser):
    model_flags(parser)
    parser.add_argument("--backend", choices=["hf", "mock", "api"])
    parser.add_argument("--adapter")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--max-input-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--api-base")
    parser.add_argument("--api-key-env", default="VRR_API_KEY")


def training_flags(parser):
    parser.add_argument("--warmup-ratio", type=float)
    parser.add_argument("--lr-scheduler-type", choices=["constant", "cosine", "linear"])
    parser.add_argument("--method", choices=["sft", "dpo", "extra-sft"], default="sft")
    parser.add_argument("--init-adapter")
    for name, kind in [("max-length", int), ("learning-rate", float), ("epochs", float), ("max-steps", int),
                       ("batch-size", int), ("gradient-accumulation", int), ("lora-rank", int),
                       ("lora-alpha", int), ("lora-dropout", float), ("beta", float), ("save-steps", int),
                       ("max-train-seconds", float)]:
        parser.add_argument("--" + name, type=kind)
    parser.add_argument("--target-modules")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--drop-long", action=argparse.BooleanOptionalAction, default=None)


def parser():
    root = argparse.ArgumentParser(description="Verified Repair Learning: independent, reproducible experiments")
    root.add_argument("--debug", action="store_true")
    commands = root.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Inspect environment without loading a model")
    doctor.add_argument("--require-cuda", action="store_true")
    data = commands.add_parser("data", help="CPU data preparation and optional public dataset download")
    actions = data.add_subparsers(dest="action", required=True)
    build = actions.add_parser("build")
    build.add_argument("--output", required=True)
    build.add_argument("--count-per-family", type=int, default=100)
    build.add_argument("--variants", type=int, default=2)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--holdout-families", nargs="*", default=[])
    imported = actions.add_parser("import-xlam")
    imported.add_argument("--input", required=True)
    imported.add_argument("--output", required=True)
    imported.add_argument("--seed", type=int, default=42)
    imported.add_argument("--limit", type=int)
    for action in ("download-xlam", "download-retention"):
        download = actions.add_parser(action)
        download.add_argument("--output", required=True)
        download.add_argument("--dataset", default="cais/mmlu" if action.endswith("retention") else "Salesforce/xlam-function-calling-60k")
        download.add_argument("--subset", default="high_school_biology" if action.endswith("retention") else None)
        download.add_argument("--revision", default="main")
        download.add_argument("--source-split", default="test" if action.endswith("retention") else "train")
        download.add_argument("--limit", type=int, default=150 if action.endswith("retention") else None)
    bfcl = actions.add_parser("import-bfcl")
    bfcl.add_argument("--input", required=True)
    bfcl.add_argument("--output", required=True)
    bfcl.add_argument("--category", required=True)
    bfcl.add_argument("--source-revision", required=True)
    seeds = actions.add_parser("seed-candidates")
    seeds.add_argument("--tasks", required=True)
    seeds.add_argument("--output", required=True)
    harvest = actions.add_parser("harvest")
    harvest.add_argument("--tasks", required=True)
    harvest.add_argument("--run", required=True)
    harvest.add_argument("--output", required=True)
    merge = actions.add_parser("merge")
    merge.add_argument("--inputs", nargs="+", required=True)
    merge.add_argument("--output", required=True)
    select = actions.add_parser("select")
    select.add_argument("--input", required=True)
    select.add_argument("--output", required=True)
    select.add_argument("--strategy", choices=["uniform", "failure"], default="uniform")
    select.add_argument("--count", type=int, default=1000)
    select.add_argument("--seed", type=int, default=42)
    select.add_argument("--failure-profile")
    select.add_argument("--diversity", action=argparse.BooleanOptionalAction, default=True)
    select.add_argument("--tokenizer")
    select.add_argument("--token-budget", type=int)
    prefs = actions.add_parser("preferences")
    prefs.add_argument("--input", required=True)
    prefs.add_argument("--output", required=True)
    validate = actions.add_parser("verify")
    validate.add_argument("--input", required=True)
    validate.add_argument("--output", required=True)
    validate.add_argument("--tasks", help="Required to re-grade candidate completions")
    check = actions.add_parser("check-splits")
    check.add_argument("--inputs", nargs="+", required=True)
    for sub in actions.choices.values():
        if "--overwrite" not in sub._option_string_actions:
            sub.add_argument("--overwrite", action="store_true")
    train = commands.add_parser("train", help="Training only; SFT, DPO, or extra-SFT control")
    model_flags(train)
    training_flags(train)
    train.add_argument("--data", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--resume-from")
    train.add_argument("--dry-run", action="store_true")
    for name in ("infer", "collect"):
        inference = commands.add_parser(name, help="Inference only" if name == "infer" else "Collect training-only model traces")
        generation_flags(inference)
        inference.add_argument("--data", required=True)
        inference.add_argument("--output", required=True)
        inference.add_argument("--split", choices=["train", "dev", "test", "retention"], required=name == "infer")
        inference.add_argument("--policy", choices=["single", "fixed", "adaptive"], default="fixed" if name == "collect" else "single")
        inference.add_argument("--max-retries", type=int, default=2)
        inference.add_argument("--samples", type=int, default=2 if name == "collect" else 1)
        inference.add_argument("--gate")
        inference.add_argument("--threshold", type=float, default=.5)
        inference.add_argument("--feedback", choices=["detailed", "generic"], default="detailed")
        inference.add_argument("--max-total-tokens", type=int)
        inference.add_argument("--input-price", type=float, help="API input cost per million tokens")
        inference.add_argument("--output-price", type=float, help="API output cost per million tokens")
        inference.add_argument("--limit", type=int)
        inference.add_argument("--resume", action="store_true")
        if name == "collect":
            inference.set_defaults(split="train")
    profile = commands.add_parser("profile", help="Compute-only; inference timings or disposable training steps")
    generation_flags(profile)
    training_flags(profile)
    profile.add_argument("--operation", choices=["inference", "training"], required=True)
    profile.add_argument("--data", required=True)
    profile.add_argument("--output", required=True)
    profile.add_argument("--steps", type=int, default=3)
    profile.add_argument("--iterations", type=int, default=5)
    profile.add_argument("--warmup", type=int, default=1)
    profile.add_argument("--overwrite", action="store_true")
    for name in ("calibrate", "failure-profile", "audit", "export-bfcl"):
        p = commands.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--overwrite", action="store_true")
        if name == "audit":
            p.add_argument("--count", type=int, default=100)
            p.add_argument("--seed", type=int, default=42)
    compare = commands.add_parser("compare", help="CPU paired clustered bootstrap")
    compare.add_argument("--left", required=True)
    compare.add_argument("--right", required=True)
    compare.add_argument("--iterations", type=int, default=2000)
    compare.add_argument("--output", required=True)
    compare.add_argument("--overwrite", action="store_true")
    analyze = commands.add_parser("analyze", help="CPU-only report and trace viewer")
    analyze.add_argument("--runs", nargs="+", required=True)
    analyze.add_argument("--output", required=True)
    analyze.add_argument("--overwrite", action="store_true")
    experiment = commands.add_parser("experiment", help="Print/execute a separable A-E experiment matrix")
    experiment.add_argument("--mode", choices=["training-only", "inference-only", "compute-only", "analysis-only"], required=True)
    experiment.add_argument("--conditions", nargs="+", default=["A", "B", "C", "D", "E"])
    experiment.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    experiment.add_argument("--policies", nargs="+", choices=["single", "fixed", "adaptive"], default=["single", "fixed", "adaptive"])
    experiment.add_argument("--data-root", default="data")
    experiment.add_argument("--run-root", default="runs")
    experiment.add_argument("--config", default="configs/qwen3_4b.json")
    experiment.add_argument("--eval-data")
    experiment.add_argument("--split", choices=["dev", "test", "retention"], default="test")
    experiment.add_argument("--backend", choices=["hf", "mock", "api"], default="hf")
    experiment.add_argument("--limit", type=int)
    experiment.add_argument("--execute", action="store_true", help="Actually launch commands; default prints only")
    server = commands.add_parser("serve", help="Local inference API, no hidden test labels")
    generation_flags(server)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--max-retries", type=int, default=2)
    return root


def configure(args):
    config = json.loads(Path(args.config).read_text()) if getattr(args, "config", None) else {}
    allowed = {f.name for f in fields(TrainingConfig)} | {"max_new_tokens", "max_input_tokens", "temperature", "backend"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    defaults = {f.name: getattr(TrainingConfig(), f.name) for f in fields(TrainingConfig)}
    defaults.update(max_new_tokens=384, max_input_tokens=4096, temperature=.6, backend="hf")
    for key, default in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, config.get(key, default))
    if args.hourly_price < 0:
        raise ValueError("hourly_price cannot be negative")
    return args


def training_config(args):
    return TrainingConfig(**{f.name: getattr(args, f.name) for f in fields(TrainingConfig)})


def dispatch(args):
    if args.command == "doctor":
        result = environment()
        try:
            import torch
            result.update(cuda=torch.cuda.is_available(), torch_version=torch.__version__)
            if result["cuda"]:
                result["gpu"] = torch.cuda.get_device_name(0)
                result["vram_gb"] = torch.cuda.get_device_properties(0).total_memory / 1e9
        except ImportError:
            result["cuda"] = False
        if args.require_cuda and not result["cuda"]:
            raise ValueError("CUDA is unavailable; check the rented instance/driver/PyTorch wheel")
        return result
    if args.command == "data":
        from . import data
        a = args.action
        if a == "build":
            return data.build_tasks(args.output, args.count_per_family, args.variants, args.seed,
                                    args.holdout_families, args.overwrite)
        if a == "import-xlam":
            return data.import_xlam(args.input, args.output, args.seed, args.limit, args.overwrite)
        if a in ("download-xlam", "download-retention"):
            from .external import download_dataset
            return download_dataset(args.dataset, args.subset, args.revision, args.source_split,
                                    args.output, args.limit, a.endswith("retention"), args.overwrite)
        if a == "import-bfcl":
            from .external import import_bfcl
            return import_bfcl(args.input, args.output, args.category, args.source_revision, args.overwrite)
        if a == "seed-candidates":
            return data.seed_candidates(read_jsonl(args.tasks), args.output, args.overwrite)
        if a == "harvest":
            return data.harvest(args.run, read_jsonl(args.tasks), args.output, args.overwrite)
        if a == "merge":
            return data.merge_candidates(args.inputs, args.output, args.overwrite)
        if a == "preferences":
            return data.preferences(read_jsonl(args.input), args.output, args.overwrite)
        if a == "select":
            tokenizer = None
            if args.tokenizer:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
            profile = json.loads(Path(args.failure_profile).read_text()) if args.failure_profile else None
            return data.select_candidates(read_jsonl(args.input), args.output, args.strategy, args.count,
                         args.seed, profile, args.diversity, tokenizer, args.token_budget, args.overwrite)
        if a == "check-splits":
            partitions = [read_jsonl(p) for p in args.inputs]
            assert_disjoint(*partitions)
            return {"disjoint": True, "counts": [len(p) for p in partitions]}
        if a == "verify":
            from .tools import runtime_verify, score_task
            rows = read_jsonl(args.input)
            if args.tasks:
                tasks = {r["id"]: r for r in read_jsonl(args.tasks)}
                result = [{"id": r["id"], "score": score_task(r["completion"], tasks[r["task_id"]])} for r in rows]
            else:
                result = [{"id": r["id"], "verification": runtime_verify(
                    json.dumps(r["expected"] if isinstance(r["expected"], dict) else {"calls": r["expected"]}),
                    r["tools"])} for r in rows if r["expected"] is not None]
            write_json(args.output, result, args.overwrite)
            return {"checked": len(result)}
    if args.command in ("train", "infer", "collect", "profile", "serve"):
        configure(args)
        if args.command == "train":
            from .training import train
            return train(args.data, args.output, args.method, training_config(args), args.init_adapter,
                         args.resume_from, args.dry_run)
        if args.command == "profile" and args.operation == "training":
            from .profiling import profile_training
            return profile_training(args.data, args.output, training_config(args), args.method,
                                    args.init_adapter, args.steps, args.overwrite)
        from .backends import create_backend
        backend = create_backend(args)
        if args.command == "profile":
            from .profiling import profile_inference
            return profile_inference(backend, args.data, args.output, args.iterations, args.warmup,
                                     args.hourly_price, args.overwrite)
        if args.command == "serve":
            from .server import serve
            return serve(backend, args.host, args.port, args.max_retries)
        if args.command == "collect" and args.split != "train":
            raise ValueError("collect only accepts --split train")
        from .runner import run_inference
        gate = json.loads(Path(args.gate).read_text()) if args.gate else None
        return run_inference(args.data, args.output, backend, args.split, args.policy, args.max_retries,
            args.samples, args.seed, gate, args.threshold, args.feedback, args.max_total_tokens,
            args.limit, args.resume, args.hourly_price, args.input_price, args.output_price)
    if args.command == "experiment":
        from .experiments import experiment_commands, launch
        return launch(experiment_commands(args.mode, args.conditions, args.seeds, args.policies,
            args.data_root, args.run_root, args.config, args.eval_data, args.split, args.backend, args.limit), args.execute)
    if args.command == "export-bfcl":
        from .external import export_bfcl
        return export_bfcl(args.run, args.output, args.overwrite)
    from . import analysis
    if args.command == "analyze":
        return analysis.report(args.runs, args.output, args.overwrite)
    if args.command == "audit":
        return analysis.audit_sample(args.run, args.output, args.count, args.seed, args.overwrite)
    if args.command == "failure-profile":
        result = analysis.failure_profile(args.run)
    elif args.command == "calibrate":
        from .policies import fit_gate
        result = fit_gate(read_jsonl(Path(args.run) / "traces.jsonl"),
                          json.loads((Path(args.run) / "manifest.json").read_text()))
    elif args.command == "compare":
        left = json.loads((Path(args.left) / "manifest.json").read_text())
        right = json.loads((Path(args.right) / "manifest.json").read_text())
        if left["dataset_hash"] != right["dataset_hash"]:
            raise ValueError("Paired runs have different dataset fingerprints")
        result = analysis.paired_bootstrap(read_jsonl(Path(args.left) / "traces.jsonl"),
                                           read_jsonl(Path(args.right) / "traces.jsonl"), args.iterations)
    else:
        raise ValueError("Unhandled command")
    write_json(args.output, result, args.overwrite)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = dispatch(args)
        if result is not None:
            print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, OSError, ImportError, KeyError) as exc:
        if args.debug:
            raise
        print(f"Error: {exc}", file=sys.stderr)
        if isinstance(exc, ImportError):
            print("Install the relevant extras: pip install -e '.[ml,gpu]' on Linux/CUDA.", file=sys.stderr)
        raise SystemExit(2) from None
