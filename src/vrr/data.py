"""Grouped sandbox tasks, public-data import, verified candidates, and controlled selection."""
from collections import Counter
import copy
import json
from pathlib import Path
import random

from .io import assert_disjoint, canonical, digest, read_jsonl, require_split, validate_task, write_json, write_jsonl
from .prompts import initial_messages, repair_messages
from .tools import SCHEMAS, runtime_verify, score_task

FAMILIES = ("arithmetic", "temperature", "sorting", "text", "distance", "inventory", "composition", "clarification")


def normalize_schema(spec):
    """Convert public Python-style primitive type labels to the JSON-schema subset we validate."""
    if not isinstance(spec, dict):
        return spec
    result = copy.deepcopy(spec)
    aliases = {"str": "string", "int": "integer", "float": "number", "bool": "boolean",
               "list": "array", "dict": "object", "tuple": "array"}
    if isinstance(result.get("type"), str):
        result["type"] = aliases.get(result["type"], result["type"])
    if "properties" in result:
        result["properties"] = {k: normalize_schema(v) for k, v in result["properties"].items()}
    if "items" in result:
        result["items"] = normalize_schema(result["items"])
    return result


def _instance(family, rng, serial):
    a, b = rng.randint(1, 999), rng.randint(1, 999)
    if family == "arithmetic":
        op = rng.choice(["add", "subtract", "multiply", "divide"])
        query = f"Calculate {a} {op} {b}."
        calls = [{"name": "calculator", "arguments": {"a": a, "b": b, "operation": op}}]
    elif family in ("temperature", "distance"):
        units = ("C", "F") if family == "temperature" else ("km", "mile")
        fr, to = units if rng.random() < .5 else units[::-1]
        name = "convert_temperature" if family == "temperature" else "convert_distance"
        query = f"Convert {a} {fr} to {to}."
        calls = [{"name": name, "arguments": {"value": a, "from_unit": fr, "to_unit": to}}]
    elif family == "sorting":
        numbers = rng.sample(range(-1000, 1000), 6)
        descending = rng.random() < .5
        query = f"Sort {numbers} in {'descending' if descending else 'ascending'} order."
        calls = [{"name": "sort_numbers", "arguments": {"numbers": numbers, "descending": descending}}]
    elif family == "text":
        text = f"Order-{serial}-{a} AbC"
        op = rng.choice(["upper", "lower", "reverse"])
        query = f"Apply {op} to the exact text: {text}"
        calls = [{"name": "text_transform", "arguments": {"text": text, "operation": op}}]
    elif family == "inventory":
        # Contextual text varies; group all questions for one SKU together to prevent paraphrase leakage.
        sku = rng.choice(["A1", "B2", "C3"])
        query = f"For request {a}, look up the inventory details for SKU {sku}."
        calls = [{"name": "lookup_inventory", "arguments": {"sku": sku}}]
    elif family == "composition":
        query = f"First add {a} and {b}, then multiply that result by 3."
        calls = [{"name": "calculator", "arguments": {"a": a, "b": b, "operation": "add"}},
                 {"name": "calculator", "arguments": {"a": "$0", "b": 3, "operation": "multiply"}}]
    else:
        query = f"For request {a}, convert a distance to miles, but I have not provided its value or source unit."
        calls = {"clarification": "What distance value and source unit should I convert?"}
    return query, calls


def build_tasks(output, count_per_family=100, variants=2, seed=42, holdout_families=(), overwrite=False):
    if count_per_family < 1 or variants < 1:
        raise ValueError("Counts must be positive")
    if set(holdout_families) - set(FAMILIES):
        raise ValueError("Unknown holdout family")
    rng, partitions = random.Random(seed), {key: [] for key in ("train", "dev", "test")}
    held_tools = {"distance": "convert_distance", "temperature": "convert_temperature",
                  "sorting": "sort_numbers", "text": "text_transform", "inventory": "lookup_inventory"}
    excluded_tools = {held_tools[f] for f in holdout_families if f in held_tools}
    for family in FAMILIES:
        for i in range(count_per_family):
            query, expected = _instance(family, rng, i)
            group = digest({"family": family, "expected": expected,
                            "instance": None if family == "inventory" else query})[:20]
            bucket = int(digest({"group": group, "seed": seed})[:8], 16) % 100
            split = "test" if family in holdout_families else "train" if bucket < 80 else "dev" if bucket < 90 else "test"
            names = set(SCHEMAS) if split == "test" else set(SCHEMAS) - excluded_tools
            # Never silently emit a training task whose gold tool was held out.
            needed = {c["name"] for c in expected} if isinstance(expected, list) else set()
            if not needed <= names:
                continue
            tools = [copy.deepcopy(SCHEMAS[n]) for n in sorted(names)]
            for variant in range(variants):
                q = query if variant == 0 else f"Please complete this task precisely (version {variant}): {query}"
                task_id = digest({"group": group, "query": q})[:24]
                partitions[split].append({"id": task_id, "family": family, "group_id": group,
                    "split": split, "query": q, "tools": tools, "expected": expected,
                    "source": "sandbox-v1", "metadata": {"variant": variant}})
    # Duplicate SKU/query scenarios may be sampled repeatedly.
    for key in partitions:
        partitions[key] = list({r["id"]: r for r in partitions[key]}.values())
    assert_disjoint(*partitions.values())
    folder = Path(output)
    if folder.exists() and any(folder.iterdir()) and not overwrite:
        raise FileExistsError(f"Data directory is not empty: {folder}")
    for key, rows in partitions.items():
        write_jsonl(folder / f"{key}.jsonl", rows, overwrite)
    manifest = {"source": "sandbox-v1", "seed": seed, "holdout_families": list(holdout_families),
                "counts": {k: len(v) for k, v in partitions.items()},
                "fingerprints": {k: digest(v) for k, v in partitions.items()},
                "limitations": "Template-generated tasks; results require external evaluation. "
                                "Clarification scoring checks action type, not question quality."}
    write_json(folder / "manifest.json", manifest, overwrite)
    return manifest


def import_xlam(source, output, seed=42, limit=None, overwrite=False):
    source = Path(source)
    if source.suffix == ".jsonl":
        raw = read_jsonl(source)
    else:
        raw = json.loads(source.read_text())
    if not isinstance(raw, list):
        raise ValueError("xLAM input must be a JSON array or JSONL of records")
    partitions = {k: [] for k in ("train", "dev", "test")}
    seen = set()
    for item in raw[:limit]:
        tools = item["tools"]
        calls = item["answers"]
        tools = json.loads(tools) if isinstance(tools, str) else tools
        calls = json.loads(calls) if isinstance(calls, str) else calls
        converted = []
        for tool in tools:
            tool = tool.get("function", tool)
            params = tool["parameters"]
            if isinstance(params, dict) and "type" not in params:
                props = copy.deepcopy(params)
                required = [k for k, v in props.items() if v.pop("required", False)]
                params = {"type": "object", "properties": props, "required": required}
            converted.append({"name": tool["name"], "description": tool.get("description", ""),
                              "parameters": normalize_schema(params)})
        # Group by the full tool catalog, not row id; related APIs cannot cross partitions.
        catalog = digest(sorted(converted, key=lambda t: t["name"]))
        family = "xlam-" + catalog[:12]
        bucket = int(digest({"catalog": catalog, "seed": seed})[:8], 16) % 100
        split = "train" if bucket < 80 else "dev" if bucket < 90 else "test"
        query = item["query"]
        key = digest({"query": query.strip().casefold(), "tools": converted})[:24]
        if key in seen:
            continue
        seen.add(key)
        row = {"id": key, "family": family, "group_id": catalog, "split": split,
               "query": query, "tools": converted, "expected": calls, "source": "xlam-public",
               "metadata": {"original_id": item.get("id"), "execution": "schema-only unless a compatible tool exists"}}
        validate_task(row)
        partitions[split].append(row)
    assert_disjoint(*partitions.values())
    for key, rows in partitions.items():
        write_jsonl(Path(output) / f"{key}.jsonl", rows, overwrite)
    manifest = {"source": "xlam-public", "seed": seed, "split_unit": "full tool catalog",
                "counts": {k: len(v) for k, v in partitions.items()}, "source_hash": digest(raw)}
    write_json(Path(output) / "manifest.json", manifest, overwrite)
    return manifest


def candidate(task, messages, completion, rejected=None, tag="initial", origin="constructed"):
    checked = score_task(completion, task)
    bad = score_task(rejected, task) if rejected else None
    return {"id": digest({"task": task["id"], "messages": messages, "completion": completion})[:24],
            "task_id": task["id"], "family": task["family"], "group_id": task["group_id"],
            "split": task["split"], "messages": messages, "completion": completion,
            "rejected": rejected, "verified": checked["success"],
            "rejected_verified": bad["success"] if bad else None, "failure_category": tag,
            "context_hash": digest(messages), "origin": origin}


def seed_candidates(tasks, output, overwrite=False):
    require_split(tasks, {"train"})
    rows = []
    for task in tasks:
        gold = task["expected"]
        completion = canonical(gold if isinstance(gold, dict) else {"calls": gold})
        messages = initial_messages(task["query"], task["tools"])
        rows.append(candidate(task, messages, completion, tag="initial", origin="public-or-sandbox-gold"))
        if not isinstance(gold, list) or not gold:
            continue
        wrong = copy.deepcopy(gold)
        wrong[0]["arguments"]["unexpected_parameter"] = "invalid"
        # Public schemas may allow additional fields, so force an invalid tool instead when needed.
        bad = canonical({"calls": wrong})
        if score_task(bad, task)["success"]:
            wrong[0]["name"] = "unknown_function"
            bad = canonical({"calls": wrong})
        check = runtime_verify(bad, task["tools"])
        prompt = repair_messages(messages, bad, check["feedback"])
        rows.append(candidate(task, prompt, completion, bad, check["category"], "synthetic-corruption"))
    write_jsonl(output, rows, overwrite)
    return {"examples": len(rows), "warning": "Constructed corruptions are pipeline seeds, not evidence of real model repair gains."}


def harvest(run_dir, tasks, output, overwrite=False):
    require_split(tasks, {"train"})
    manifest = json.loads((Path(run_dir) / "manifest.json").read_text())
    if manifest["split"] != "train":
        raise ValueError("Only training traces can become training data")
    catalog = {r["id"]: r for r in tasks}
    rows = []
    for trace in read_jsonl(Path(run_dir) / "traces.jsonl"):
        task = catalog[trace["task_id"]]
        for attempt in trace["attempts"]:
            good = [r for r in attempt["candidates"] if r["score"]["success"]]
            bad = [r for r in attempt["candidates"] if r["score"]["success"] is False]
            # Pair only responses sampled under this exact prompt; never pair across repair turns.
            for response in good:
                row = candidate(task, attempt["messages"], response["text"],
                    bad[0]["text"] if bad else None, attempt["trigger_category"], "model-sampled")
                row["provenance"] = {"source_run": manifest["experiment_hash"], "backend": manifest["backend"],
                                     "seed": manifest["seed"]}
                rows.append(row)
    rows = list({r["id"]: r for r in rows}.values())
    write_jsonl(output, rows, overwrite)
    return {"verified_examples": len(rows), "preference_pairs": sum(r["rejected"] is not None for r in rows)}


def merge_candidates(inputs, output, overwrite=False):
    rows = [r for path in inputs for r in read_jsonl(path)]
    require_split(rows, {"train"})
    dedup = {r["id"]: r for r in rows}
    write_jsonl(output, dedup.values(), overwrite)
    return {"input_rows": len(rows), "unique_rows": len(dedup)}


def select_candidates(rows, output, strategy="uniform", count=1000, seed=42, failure_profile=None,
                      diversity=True, tokenizer=None, token_budget=None, overwrite=False):
    require_split(rows, {"train"})
    if count < 1:
        raise ValueError("count must be positive")
    if token_budget is not None and tokenizer is None:
        raise ValueError("A tokenizer is required for a real training-token budget")
    pool = list({r["id"]: r for r in rows if r.get("verified") is True}.values())
    random.Random(seed).shuffle(pool)
    counts, selected, tokens = Counter(), [], 0
    profile = failure_profile or {}
    if profile and profile.get("split") != "dev":
        raise ValueError("Failure targeting requires a development-only profile")
    if strategy not in ("uniform", "failure"):
        raise ValueError("strategy must be uniform or failure")
    if tokenizer:
        from .prompts import render_completion
        costs = {}
        for r in pool:
            prompt, completion = render_completion(tokenizer, r["messages"], r["completion"])
            costs[r["id"]] = len(tokenizer(prompt + completion, add_special_tokens=False)["input_ids"])
    else:
        costs = {r["id"]: 0 for r in pool}
    while pool and len(selected) < count:
        if strategy == "failure":
            def priority(r):
                weight = 1 + profile.get("categories", {}).get(r["failure_category"], 0)
                weight += profile.get("families", {}).get(r["family"], 0)
                return weight / (1 + counts[(r["family"], r["failure_category"])]) if diversity else weight
            index = max(range(len(pool)), key=lambda i: priority(pool[i]))
        else:
            index = 0
        row = pool.pop(index)
        cost = costs[row["id"]]
        if token_budget is not None and tokens + cost > token_budget:
            continue
        selected.append(row)
        tokens += cost
        counts[(row["family"], row["failure_category"])] += 1
    if not selected:
        raise ValueError("No verified examples fit the selection budget")
    write_jsonl(output, selected, overwrite)
    result = {"strategy": strategy, "seed": seed, "examples": len(selected), "requested_examples": count,
              "token_budget": token_budget, "actual_tokens": tokens if tokenizer else None,
              "token_matching": "measured" if tokenizer else "not performed; example-count selection only",
              "diversity": diversity, "candidate_pool": digest(rows)}
    write_json(str(output) + ".manifest.json", result, overwrite)
    return result


def preferences(rows, output, overwrite=False):
    require_split(rows, {"train"})
    selected = [r for r in rows if r.get("verified") is True and r.get("rejected_verified") is False
                and r.get("rejected") and r["completion"] != r["rejected"]]
    for row in selected:
        if row.get("context_hash") != digest(row["messages"]):
            raise ValueError("Preference pair context hash mismatch")
    if not selected:
        raise ValueError("No verified same-context preference pairs. Collect with --samples >= 2 or build seeds.")
    write_jsonl(output, selected, overwrite)
    return {"pairs": len(selected)}
