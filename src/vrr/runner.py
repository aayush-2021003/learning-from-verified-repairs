"""Resumable inference experiments; public policy first, private scoring afterwards."""
import json
from pathlib import Path
import time

from .io import canonical, digest, environment, file_hash, read_jsonl, validate_task, write_json
from .policies import should_retry
from .prompts import initial_messages, repair_messages
from .tools import runtime_verify, score_task


def episode(query, tools, backend, policy="single", max_retries=2, samples=1, seed=42,
            gate=None, threshold=.5, feedback="detailed", max_total_tokens=None):
    """No task/gold parameter: decisions use only the request, tools, and runtime feedback."""
    if policy not in ("single", "fixed", "adaptive") or max_retries < 0 or samples < 1:
        raise ValueError("Invalid inference policy or sampling budget")
    messages, attempts = initial_messages(query, tools), []
    started, spent, previous, trigger = time.perf_counter(), 0, None, "initial"
    for turn in range(1 + (0 if policy == "single" else max_retries)):
        candidates = []
        for index in range(samples):
            if max_total_tokens is not None and spent >= max_total_tokens:
                break
            output = backend.generate(messages, seed + turn * 10007 + index * 101)
            candidate = output.record()
            check_start = time.perf_counter()
            candidate["validation"] = runtime_verify(output.text, tools)
            candidate["verification_seconds"] = time.perf_counter() - check_start
            spent += output.input_tokens + output.output_tokens
            candidates.append(candidate)
        if not candidates:
            break
        # No answer-based ranking, even during training trace collection.
        selected = next((i for i, c in enumerate(candidates) if c["validation"]["valid"]), 0)
        chosen = candidates[selected]
        attempts.append({"turn": turn, "messages": messages, "candidates": candidates,
                         "selected_index": selected, "trigger_category": trigger})
        if policy == "adaptive" and not should_retry(chosen, gate, threshold, previous):
            break
        previous = chosen["text"]
        trigger = chosen["validation"]["category"]
        messages = repair_messages(messages, previous, chosen["validation"]["feedback"], feedback)
    if not attempts:
        raise ValueError("No generation fit the supplied budget")
    return {"attempts": attempts, "seconds": time.perf_counter() - started,
            "input_tokens": sum(c["input_tokens"] for a in attempts for c in a["candidates"]),
            "output_tokens": sum(c["output_tokens"] for a in attempts for c in a["candidates"]),
            "model_calls": sum(len(a["candidates"]) for a in attempts),
            "budget_note": "Token ceiling is checked before each call; the final call can overshoot. "
                           "Report actual tokens and compare quality-cost curves."}


def grade_episode(trace, task):
    # This separate pass cannot influence generation, acceptance, feedback, or stopping.
    for attempt in trace["attempts"]:
        for candidate in attempt["candidates"]:
            if task.get("kind") == "qa":
                answer = candidate["text"].strip().casefold().rstrip(".")
                expected = str(task["expected"]["answer"]).strip().casefold()
                candidate["score"] = {"success": answer == expected, "exact_calls": None,
                                      "execution_success": None, "category": "ok" if answer == expected else "retention"}
            elif task["expected"] is None:
                candidate["score"] = {"success": None, "exact_calls": None, "execution_success": None,
                                      "category": "external_ungraded"}
            else:
                candidate["score"] = score_task(candidate["text"], task)
    first = trace["attempts"][0]
    final = trace["attempts"][-1]
    trace["first_success"] = first["candidates"][first["selected_index"]]["score"]["success"]
    trace["success"] = final["candidates"][final["selected_index"]]["score"]["success"]
    return trace


def run_inference(tasks_path, output, backend, split, policy="single", max_retries=2, samples=1,
                  seed=42, gate=None, threshold=.5, feedback="detailed", max_total_tokens=None,
                  limit=None, resume=False, hourly_price=.4, input_price=None, output_price=None):
    if gate:
        import math
        weights = gate.get("weights", [])
        if gate.get("split") != "dev" or len(weights) != 7 or not all(isinstance(w, (int, float)) and math.isfinite(w) for w in weights):
            raise ValueError("Gate must be a development-trained controller with seven finite weights")
    tasks = read_jsonl(tasks_path)
    for task in tasks:
        validate_task(task)
        if task["split"] != split:
            raise ValueError("Input contains mixed/unexpected splits; use a dedicated split file")
    if limit is not None:
        # Stable subset across models and training seeds; not simply the first task family in a file.
        tasks = sorted(tasks, key=lambda t: digest(t["id"]))[:limit]
    if not tasks:
        raise ValueError("No input tasks")
    ids = [t["id"] for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate task IDs")
    spec = {"dataset_hash": file_hash(tasks_path), "task_ids": ids, "backend": backend.info,
            "split": split, "policy": policy, "max_retries": max_retries, "samples": samples,
            "seed": seed, "gate": gate, "threshold": threshold, "feedback": feedback,
            "max_total_tokens": max_total_tokens, "hourly_price": hourly_price,
            "input_price": input_price, "output_price": output_price}
    output = Path(output)
    manifest_path, trace_path = output / "manifest.json", output / "traces.jsonl"
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f"Run directory already contains artifacts: {output}; use --resume")
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = digest(spec)
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["experiment_hash"] != fingerprint:
            raise ValueError("Resume configuration/data mismatch; use a new output directory")
    else:
        write_json(manifest_path, {**spec, "experiment_hash": fingerprint, "environment": environment()})
    done = {r["task_id"] for r in read_jsonl(trace_path)} if trace_path.exists() else set()
    if not done <= set(ids):
        raise ValueError("Trace file contains unexpected task IDs")
    started = time.perf_counter()
    with trace_path.open("a", encoding="utf-8") as stream:
        for task in tasks:
            if task["id"] in done:
                continue
            task_seed = seed + int(digest(task["id"])[:6], 16)
            if task.get("kind") == "qa":
                if policy != "single" or samples != 1:
                    raise ValueError("Retention QA uses --policy single --samples 1")
                messages = [{"role": "user", "content": task["query"]}]
                start = time.perf_counter()
                response = backend.generate(messages, task_seed).record()
                response.update(validation={"valid": True, "category": "qa", "executable": False},
                                verification_seconds=0.)
                trace = {"attempts": [{"turn": 0, "messages": messages, "candidates": [response],
                                       "selected_index": 0, "trigger_category": "initial"}],
                         "seconds": time.perf_counter()-start, "input_tokens": response["input_tokens"],
                         "output_tokens": response["output_tokens"], "model_calls": 1}
            else:
                trace = episode(task["query"], task["tools"], backend, policy, max_retries, samples,
                                task_seed, gate, threshold, feedback, max_total_tokens)
            grade_episode(trace, task)
            trace.update(task_id=task["id"], family=task["family"], group_id=task["group_id"],
                         split=split, experiment_hash=fingerprint)
            stream.write(canonical(trace) + "\n")
            stream.flush()
            done.add(task["id"])
    elapsed = time.perf_counter() - started
    from .analysis import summarize
    summary = summarize(read_jsonl(trace_path), hourly_price, backend.info["backend"], input_price, output_price)
    summary.update(experiment_hash=fingerprint, tasks_completed=len(done), latest_session_seconds=elapsed,
                   backend=backend.info)
    write_json(output / "summary.json", summary, overwrite=True)
    return summary
