"""Strict JSONL I/O, atomic artifacts, and reproducibility metadata."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from datetime import datetime, timezone


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            except (ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{number}: expected an object")
            rows.append(value)
    return rows


def atomic_text(path, content, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {path}; use --overwrite explicitly")
    fd, tmp = tempfile.mkstemp(prefix=".vrr-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path, value, overwrite=False):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", overwrite)


def write_jsonl(path, rows, overwrite=False):
    atomic_text(path, "".join(canonical(row) + "\n" for row in rows), overwrite)


def environment():
    packages = {}
    for name in ("torch", "transformers", "trl", "peft", "datasets", "accelerate", "bitsandbytes"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                          text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git_sha = None
    return {"utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "platform": platform.platform(), "packages": packages, "git_commit": git_sha}


def validate_task(task):
    for key in ("id", "family", "group_id", "split", "query", "tools"):
        if key not in task:
            raise ValueError(f"Task missing {key}")
    if task["split"] not in ("train", "dev", "test", "retention"):
        raise ValueError("Task split must be train/dev/test/retention")
    if not isinstance(task["query"], str) or not task["query"].strip():
        raise ValueError("Task query must be non-empty")
    if not isinstance(task["tools"], list):
        raise ValueError("Task tools must be a list")
    names = []
    for tool in task["tools"]:
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str) or not isinstance(tool.get("parameters"), dict):
            raise ValueError("Each tool needs a string name and parameter schema object")
        names.append(tool["name"])
    if len(names) != len(set(names)):
        raise ValueError("Duplicate tool names")
    if "expected" not in task:
        raise ValueError("Evaluation tasks must carry private expected labels")
    return task


def require_split(rows, allowed):
    for row in rows:
        if row.get("split") not in allowed:
            raise ValueError(f"Row {row.get('id')} has split={row.get('split')}; expected {sorted(allowed)}")


def assert_disjoint(*partitions):
    seen_ids, seen_groups, seen_content = set(), set(), set()
    for rows in partitions:
        ids = {r["id"] for r in rows}
        groups = {r["group_id"] for r in rows}
        content = {digest({"query": r["query"].strip().casefold(), "tools": r["tools"]}) for r in rows}
        if len(ids) != len(rows):
            raise ValueError("Duplicate task ids inside a partition")
        if ids & seen_ids or groups & seen_groups or content & seen_content:
            raise ValueError("Cross-partition ID, scenario group, or prompt duplication")
        seen_ids |= ids
        seen_groups |= groups
        seen_content |= content
