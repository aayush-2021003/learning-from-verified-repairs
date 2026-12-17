"""Repair policies and a small calibrated controller; no gold input is accepted."""
import math
import random

from .io import digest
from .tools import parse_response


def features(candidate, previous=None):
    check = candidate["validation"]
    try:
        confidence = parse_response(candidate["text"]).get("confidence", .5)
        confidence = float(confidence)
        confidence = min(1., max(0., confidence)) if math.isfinite(confidence) else .5
    except (ValueError, TypeError):
        confidence = .5
    return [1., float(not check["valid"]), float(check["category"] == "execution"),
            float(candidate["finish_reason"] == "length"), confidence,
            min(candidate["output_tokens"] / 512., 4.), float(previous == candidate["text"])]


def probability(weights, x):
    z = max(-30., min(30., sum(a * b for a, b in zip(weights, x))))
    return 1 / (1 + math.exp(-z))


def should_retry(candidate, gate=None, threshold=.5, previous=None):
    if gate:
        return probability(gate["weights"], features(candidate, previous)) >= threshold
    # Public validator cannot detect a well-formed but semantically wrong call.
    return not candidate["validation"]["valid"] or candidate["finish_reason"] == "length"


def fit_gate(traces, manifest, epochs=150, learning_rate=.05, seed=42):
    if manifest.get("split") != "dev" or manifest.get("policy") != "fixed":
        raise ValueError("Calibrate only on development traces collected using the fixed retry policy")
    examples = []
    for trace in traces:
        attempts = trace["attempts"]
        for i, attempt in enumerate(attempts[:-1]):
            chosen = attempt["candidates"][attempt["selected_index"]]
            success = chosen["score"]["success"]
            later = [a["candidates"][a["selected_index"]]["score"]["success"] for a in attempts[i+1:]]
            if success is None or any(v is None for v in later):
                continue
            label = float(not success and any(later))
            previous = attempts[i-1]["candidates"][attempts[i-1]["selected_index"]]["text"] if i else None
            examples.append((features(chosen, previous), label))
    if len(examples) < 4 or len({y for _, y in examples}) != 2:
        raise ValueError("Need at least four labeled development decisions and both beneficial/non-beneficial repairs")
    weights, rng = [0.] * 7, random.Random(seed)
    for _ in range(epochs):
        rng.shuffle(examples)
        for x, y in examples:
            delta = probability(weights, x) - y
            weights = [w - learning_rate * (delta * v + .001 * w) for w, v in zip(weights, x)]
    return {"version": 1, "split": "dev", "source_run": manifest["experiment_hash"],
            "weights": weights, "features": ["bias", "invalid", "execution_error", "truncated",
                "self_confidence", "output_length", "repeated"], "decisions": len(examples),
            "beneficial_rate": sum(y for _, y in examples) / len(examples), "seed": seed,
            "data_digest": digest(examples), "threshold": .5,
            "note": "This learns benefit under the collection policy, not a calibrated correctness guarantee."}
