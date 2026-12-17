"""Optional public-data download and restricted BFCL interchange. No external labels enter inference."""
import ast
import json
from pathlib import Path
import re

from .io import digest, file_hash, read_jsonl, write_json, write_jsonl
from .tools import parse_response


def download_dataset(dataset_id, subset, revision, split, output, limit=None, retention=False, overwrite=False):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    resolved = HfApi().dataset_info(dataset_id, revision=revision).sha
    dataset = load_dataset(dataset_id, subset, revision=resolved, split=split)
    rows = []
    for i, r in enumerate(dataset):
        if limit is not None and i >= limit:
            break
        if retention:
            if not {"question", "choices", "answer"} <= set(r):
                raise ValueError("Retention download expects MMLU-style question/choices/integer answer fields")
            label = int(r["answer"])
            if label < 0 or label >= len(r["choices"]):
                raise ValueError("Invalid multiple-choice label")
            choices = "\n".join(f"{chr(65+j)}. {s}" for j, s in enumerate(r["choices"]))
            query = r["question"] + "\n" + choices + "\nReturn only the correct option letter."
            key = digest({"dataset": dataset_id, "subset": subset, "question": r["question"]})[:24]
            rows.append({"id": key, "family": f"retention-{subset}", "group_id": key, "split": "retention",
                         "query": query, "tools": [], "expected": {"answer": chr(65+label)}, "kind": "qa",
                         "source": dataset_id, "metadata": {"revision": resolved, "source_split": split}})
        else:
            rows.append(dict(r))
    write_jsonl(output, rows, overwrite)
    meta = {"dataset": dataset_id, "subset": subset, "resolved_revision": resolved, "split": split,
            "rows": len(rows), "sha256": file_hash(output)}
    write_json(str(output) + ".source.json", meta, overwrite)
    return meta


def import_bfcl(source, output, category, revision, overwrite=False):
    rows = []
    for r in read_jsonl(source):
        question = r["question"]
        if question and isinstance(question[0], list):
            if len(question) != 1:
                raise ValueError("This adapter supports single-turn BFCL categories only, not multi-turn stateful tasks")
            question = question[0]
        if not question or any(m.get("role") != "user" for m in question):
            raise ValueError("BFCL adapter expects a single user-only question turn")
        tools = [t.get("function", t) for t in r["function"]]
        rows.append({"id": str(r["id"]), "family": "bfcl-" + category, "group_id": str(r["id"]),
                     "split": "test", "query": "\n".join(m["content"] for m in question),
                     "tools": tools, "expected": None, "source": "bfcl-external",
                     "metadata": {"category": category, "source_revision": revision}})
    write_jsonl(output, rows, overwrite)
    return {"tasks": len(rows), "category": category, "revision": revision,
            "grading": "External/unlabeled. Run the pinned official BFCL evaluator; this tool does not invent gold scores."}


def export_bfcl(run_dir, output, overwrite=False):
    rows = []
    for trace in read_jsonl(Path(run_dir) / "traces.jsonl"):
        if not trace["family"].startswith("bfcl-"):
            raise ValueError("BFCL export requires BFCL-imported tasks")
        a = trace["attempts"][-1]
        text = a["candidates"][a["selected_index"]]["text"]
        try:
            parsed = parse_response(text)
            expressions = []
            for call in parsed.get("calls", []):
                if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", call["name"]):
                    raise ValueError("Function name is not a valid Python call name")
                if not all(re.fullmatch(r"[A-Za-z_]\w*", key) for key in call["arguments"]):
                    raise ValueError("Argument name is not a valid identifier")
                expr = call["name"] + "(" + ", ".join(f"{k}={v!r}" for k, v in call["arguments"].items()) + ")"
                ast.parse(expr, mode="eval")  # syntax check only; never execute benchmark/model text
                expressions.append(expr)
            result = "[" + ", ".join(expressions) + "]" if expressions else "[]"
        except (ValueError, TypeError, KeyError, SyntaxError, json.JSONDecodeError):
            result = text  # preserve malformed model output so the official parser can mark it wrong
        rows.append({"id": trace["task_id"], "result": result})
    write_jsonl(output, rows, overwrite)
    return {"predictions": len(rows), "note": "Prompting-format single-turn predictions. Configure a compatible "
            "registered handler/result path in the pinned BFCL release; no official score is computed here."}
