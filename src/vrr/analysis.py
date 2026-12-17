"""CPU-only summaries, paired clustered bootstrap, audits, and an escaped HTML trace viewer."""
from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path
import random
import statistics

from .io import atomic_text, read_jsonl, write_json


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * q
    lower = int(position)
    upper = min(len(values)-1, lower+1)
    return values[lower] + (values[upper] - values[lower]) * (position-lower)


def summarize(traces, hourly_price=.4, backend="hf", input_price=None, output_price=None):
    if not traces:
        raise ValueError("No traces to summarize")
    labeled = [t for t in traces if t["success"] is not None]
    final_candidates = [t["attempts"][-1]["candidates"][t["attempts"][-1]["selected_index"]] for t in traces]
    input_tokens = sum(t["input_tokens"] for t in traces)
    output_tokens = sum(t["output_tokens"] for t in traces)
    wall = sum(t["seconds"] for t in traces)
    successes = sum(t["success"] for t in labeled)
    failed_first = [t for t in labeled if t["first_success"] is False]
    return {"tasks": len(traces), "labeled_tasks": len(labeled), "successes": successes,
        "success_rate": successes/len(labeled) if labeled else None,
        "first_attempt_success": statistics.mean(t["first_success"] for t in labeled) if labeled else None,
        "recovery_rate": sum(t["success"] for t in failed_first)/len(failed_first) if failed_first else None,
        "harmful_repairs": sum(t["first_success"] and not t["success"] for t in labeled),
        "invalid_final": sum(not c["validation"]["valid"] for c in final_candidates),
        "execution_graded_tasks": sum(c["score"]["execution_success"] is not None for c in final_candidates),
        "final_tool_calls": sum(c["score"].get("tool_calls", 0) for c in final_candidates),
        "excess_final_tool_calls": sum(c["score"].get("excess_tool_calls", 0) for c in final_candidates),
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "mean_total_tokens": (input_tokens+output_tokens)/len(traces),
        "model_calls": sum(t["model_calls"] for t in traces),
        "verification_seconds": sum(c["verification_seconds"] for t in traces for a in t["attempts"] for c in a["candidates"]),
        "task_seconds": wall, "p50_seconds": percentile([t["seconds"] for t in traces], .5),
        "p95_seconds": percentile([t["seconds"] for t in traces], .95),
        "rental_cost_estimate": wall/3600*hourly_price if backend == "hf" else None,
        "cost_per_success_estimate": wall/3600*hourly_price/successes if successes and backend == "hf" else None,
        "api_cost_estimate": (input_tokens*input_price + output_tokens*output_price)/1e6
            if backend == "api" and input_price is not None and output_price is not None else None,
        "cost_note": "Active episode wall time only; excludes model loading, idle rental, API bills, and storage.",
        "failure_categories": dict(Counter(c["score"]["category"] for c in final_candidates))}


def failure_profile(run_dir):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if manifest["split"] != "dev":
        raise ValueError("Failure profiles must be derived exclusively from development data")
    traces = read_jsonl(run_dir / "traces.jsonl")
    families, errors = Counter(), Counter()
    for t in traces:
        a = t["attempts"][0]
        c = a["candidates"][a["selected_index"]]
        if c["score"]["success"] is False:
            families[t["family"]] += 1
            errors[c["score"]["category"]] += 1
    return {"split": "dev", "source_run": manifest["experiment_hash"], "families": dict(families),
            "categories": dict(errors)}


def paired_bootstrap(left, right, iterations=2000, seed=42):
    if iterations < 1:
        raise ValueError("iterations must be positive")
    a, b = {r["task_id"]: r for r in left}, {r["task_id"]: r for r in right}
    if a.keys() != b.keys():
        raise ValueError("Paired comparison requires identical task ID sets")
    clusters = defaultdict(list)
    for key in sorted(a):
        if a[key]["family"] != b[key]["family"] or a[key]["split"] != b[key]["split"]:
            raise ValueError("Task metadata mismatch")
        if a[key]["success"] is None or b[key]["success"] is None:
            raise ValueError("Cannot compare unlabeled external tasks; use official benchmark scores")
        clusters[a[key]["family"]].append(int(b[key]["success"]) - int(a[key]["success"]))
    names, rng, values = sorted(clusters), random.Random(seed), []
    if not names:
        raise ValueError("No paired observations")
    for _ in range(iterations):
        sample = [v for name in rng.choices(names, k=len(names)) for v in clusters[name]]
        values.append(statistics.mean(sample))
    return {"tasks": len(a), "clusters": len(names), "cluster_unit": "task family",
            "success_rate_delta_right_minus_left": statistics.mean(v for group in clusters.values() for v in group),
            "ci95": [percentile(values, .025), percentile(values, .975)], "iterations": iterations,
            "warning": "Few families produce unstable intervals; these intervals do not replace training-seed replication."}


def audit_sample(run_dir, output, count=100, seed=42, overwrite=False):
    rows = read_jsonl(Path(run_dir) / "traces.jsonl")
    chosen = random.Random(seed).sample(rows, min(count, len(rows)))
    from .io import write_jsonl
    audit = []
    for t in chosen:
        a = t["attempts"][-1]
        c = a["candidates"][a["selected_index"]]
        audit.append({"task_id": t["task_id"], "family": t["family"], "messages": a["messages"],
                      "response": c["text"], "automatic_score": c["score"], "human_correct": None,
                      "human_feedback_appropriate": None, "notes": ""})
    write_jsonl(output, audit, overwrite)
    return {"audit_examples": len(audit)}


def report(run_dirs, output, overwrite=False):
    output = Path(output)
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError("Report output is non-empty")
    output.mkdir(parents=True, exist_ok=True)
    summaries, sections = [], []
    for folder in map(Path, run_dirs):
        manifest = json.loads((folder / "manifest.json").read_text())
        traces = read_jsonl(folder / "traces.jsonl")
        summary = summarize(traces, manifest["hourly_price"], manifest["backend"]["backend"],
                            manifest.get("input_price"), manifest.get("output_price"))
        summary.update(run=str(folder), policy=manifest["policy"], split=manifest["split"],
                       model=manifest["backend"]["model"], backend=manifest["backend"]["backend"])
        summaries.append(summary)
        details = []
        for trace in traces:
            escaped = html.escape(json.dumps(trace, indent=2, ensure_ascii=False))
            details.append(f'<details><summary>{html.escape(trace["task_id"])} | '
                           f'{html.escape(trace["family"])} | success={trace["success"]}</summary><pre>{escaped}</pre></details>')
        sections.append(f'<h2>{html.escape(str(folder))}</h2>' + "".join(details))
    columns = ["run", "model", "backend", "split", "policy", "tasks", "success_rate", "mean_total_tokens",
               "p50_seconds", "p95_seconds", "rental_cost_estimate", "harmful_repairs"]
    csv_path = output / "summary.csv"
    if csv_path.exists() and not overwrite:
        raise FileExistsError(csv_path)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    table = "<tr>" + "".join(f"<th>{c}</th>" for c in columns) + "</tr>"
    for row in summaries:
        table += "<tr>" + "".join(f'<td>{html.escape(str(row[c]))}</td>' for c in columns) + "</tr>"
    document = '''<!doctype html><meta charset="utf-8"><title>Verified Repair Experiments</title>
<style>body{font:15px system-ui;margin:32px;color:#172c43}table{border-collapse:collapse;display:block;overflow:auto}
td,th{padding:9px;border:1px solid #ddd;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f6f8;padding:16px}
details{margin:10px 0}summary{cursor:pointer}th{background:#edf5f6}</style>
<h1>Verified Repair Experiments</h1><p>Mock runs validate infrastructure only. Rental estimates exclude idle/loading time,
API charges and storage. Unlabeled external tasks need the official benchmark evaluator.</p>'''
    atomic_text(output / "index.html", document + "<table>" + table + "</table>" + "".join(sections), overwrite)
    write_json(output / "summary.json", summaries, overwrite)
    return {"report": str(output / "index.html"), "runs": len(summaries)}
