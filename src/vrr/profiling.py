"""Compute-only probes do not write deployable training adapters or scientific benchmark scores."""
from dataclasses import replace
import statistics
import tempfile
import time

from .io import environment, read_jsonl, write_json
from .prompts import initial_messages


def profile_inference(backend, data_path, output, iterations=5, warmup=1, hourly_price=.4, overwrite=False):
    if iterations < 1 or warmup < 0:
        raise ValueError("Invalid profiling counts")
    tasks = read_jsonl(data_path)
    if not tasks:
        raise ValueError("Empty profiling input")
    if any(t["split"] == "test" for t in tasks):
        raise ValueError("Use train/dev data for compute calibration; do not repeatedly inspect the final test set")
    torch = None
    if backend.info["backend"] == "hf":
        import torch
    prompts = [initial_messages(t["query"], t["tools"]) for t in tasks]
    for i in range(warmup):
        backend.generate(prompts[i % len(prompts)], 1000+i)
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    responses = [backend.generate(prompts[i % len(prompts)], 2000+i) for i in range(iterations)]
    elapsed = time.perf_counter() - start
    result = {"operation": "inference", "backend": backend.info, "iterations": iterations, "warmup": warmup,
        "seconds": elapsed, "output_tokens": sum(r.output_tokens for r in responses),
        "input_tokens": sum(r.input_tokens for r in responses),
        "output_tokens_per_second": sum(r.output_tokens for r in responses)/elapsed,
        "median_call_seconds": statistics.median(r.seconds for r in responses),
        "rental_cost_estimate": elapsed/3600*hourly_price if backend.info["backend"] == "hf" else None,
        "peak_allocated_gb": torch.cuda.max_memory_allocated()/1e9 if torch is not None and torch.cuda.is_available() else None,
        "peak_reserved_gb": torch.cuda.max_memory_reserved()/1e9 if torch is not None and torch.cuda.is_available() else None,
        "environment": environment(), "note": "Warmup/model loading excluded. Tokens/s includes prompt processing. "
        "Mock token counts are whitespace estimates and are not GPU measurements."}
    write_json(output, result, overwrite)
    return result


def profile_training(data_path, output, config, method="sft", init_adapter=None, steps=3, overwrite=False):
    from .training import train
    if steps < 2:
        raise ValueError("Use at least two steps to expose warmup/steady-state differences")
    probe = replace(config, max_steps=steps, max_train_seconds=None)
    with tempfile.TemporaryDirectory(prefix="vrr-profile-") as temp:
        result = train(data_path, temp, method, probe, init_adapter=init_adapter, profile=True)
    times = result["step_seconds"]
    result.update(operation="training", steady_step_median_seconds=statistics.median(times[1:]) if len(times)>1 else None,
                  note="Disposable optimizer steps; no deployable adapter is saved. First step separated as warmup.")
    write_json(output, result, overwrite)
    return result
