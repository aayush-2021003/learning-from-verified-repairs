"""Deterministic tools. No eval, network access, filesystem access, or arbitrary code execution."""
import json
import math
import re


def schema(name, description, properties, required):
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False}}


NUMBER = {"type": "number"}
TEXT = {"type": "string"}
SCHEMAS = {
    "calculator": schema("calculator", "Apply a numeric operation to a and b.",
                         {"a": NUMBER, "b": NUMBER, "operation": {"type": "string", "enum":
                          ["add", "subtract", "multiply", "divide"]}}, ["a", "b", "operation"]),
    "convert_temperature": schema("convert_temperature", "Convert temperature between C and F.",
        {"value": NUMBER, "from_unit": {"type": "string", "enum": ["C", "F"]},
         "to_unit": {"type": "string", "enum": ["C", "F"]}}, ["value", "from_unit", "to_unit"]),
    "sort_numbers": schema("sort_numbers", "Sort a list of numbers; descending=false means ascending.",
        {"numbers": {"type": "array", "items": NUMBER}, "descending": {"type": "boolean"}},
        ["numbers", "descending"]),
    "text_transform": schema("text_transform", "Transform the text without changing its other contents.",
        {"text": TEXT, "operation": {"type": "string", "enum": ["upper", "lower", "reverse"]}},
        ["text", "operation"]),
    "convert_distance": schema("convert_distance", "Convert a distance using 1 mile = 1.609344 km.",
        {"value": NUMBER, "from_unit": {"type": "string", "enum": ["km", "mile"]},
         "to_unit": {"type": "string", "enum": ["km", "mile"]}}, ["value", "from_unit", "to_unit"]),
    "lookup_inventory": schema("lookup_inventory", "Look up a simulated SKU; supported SKUs: A1, B2, C3.",
        {"sku": {"type": "string", "enum": ["A1", "B2", "C3"]}}, ["sku"]),
}
INVENTORY = {"A1": {"stock": 12, "price": 9.5}, "B2": {"stock": 0, "price": 19.0},
             "C3": {"stock": 7, "price": 4.25}}


def execute(name, args):
    if name == "calculator":
        a, b, op = args["a"], args["b"], args["operation"]
        if op == "add":
            return a + b
        if op == "subtract":
            return a - b
        if op == "multiply":
            return a * b
        if b == 0:
            raise ValueError("Division by zero")
        return a / b
    if name == "convert_temperature":
        v, a, b = args["value"], args["from_unit"], args["to_unit"]
        return v if a == b else (v * 9 / 5 + 32 if a == "C" else (v - 32) * 5 / 9)
    if name == "convert_distance":
        v, a, b = args["value"], args["from_unit"], args["to_unit"]
        return v if a == b else (v * 1.609344 if a == "mile" else v / 1.609344)
    if name == "sort_numbers":
        return sorted(args["numbers"], reverse=args["descending"])
    if name == "text_transform":
        text, op = args["text"], args["operation"]
        return text.upper() if op == "upper" else text.lower() if op == "lower" else text[::-1]
    if name == "lookup_inventory":
        return INVENTORY[args["sku"]].copy()
    raise ValueError("Tool execution unavailable")


def parse_response(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if text.startswith("```") and text.endswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)[:-3].strip()
    value = json.loads(text, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    if not isinstance(value, dict):
        raise ValueError("Response must be a JSON object")
    if "clarification" in value:
        if "calls" in value or not isinstance(value["clarification"], str) or not value["clarification"].strip():
            raise ValueError("Use either non-empty clarification or calls")
    elif not isinstance(value.get("calls"), list) or not value["calls"]:
        raise ValueError("Response needs a non-empty calls list")
    if len(value.get("calls", [])) > 8:
        raise ValueError("At most eight calls are allowed")
    return value


def _validate(value, spec, path):
    kind = spec.get("type")
    valid = {"string": lambda x: isinstance(x, str), "number": lambda x: isinstance(x, (float, int))
             and not isinstance(x, bool) and math.isfinite(x),
             "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
             "boolean": lambda x: isinstance(x, bool), "array": lambda x: isinstance(x, list),
             "object": lambda x: isinstance(x, dict), "null": lambda x: x is None}
    kinds = kind if isinstance(kind, list) else [kind]
    if kind is not None and not any(k in valid and valid[k](value) for k in kinds):
        raise ValueError(f"{path}: expected {kind}")
    if "enum" in spec and value not in spec["enum"]:
        raise ValueError(f"{path}: expected one of {spec['enum']}")
    if isinstance(value, dict):
        props = spec.get("properties", {})
        for key in spec.get("required", []):
            if key not in value:
                raise ValueError(f"{path}: missing required argument {key}")
        if spec.get("additionalProperties") is False and set(value) - set(props):
            raise ValueError(f"{path}: unknown arguments {sorted(set(value) - set(props))}")
        for key, item in value.items():
            if key in props:
                _validate(item, props[key], f"{path}.{key}")
    if isinstance(value, list):
        if len(value) > 200:
            raise ValueError("Input list too large")
        for i, item in enumerate(value):
            _validate(item, spec.get("items", {}), f"{path}[{i}]")


def _resolve(value, results):
    if isinstance(value, str) and re.fullmatch(r"\$\d+(?:\.[a-zA-Z_]+)?", value):
        parts = value[1:].split(".")
        index = int(parts[0])
        if index >= len(results):
            raise ValueError("Reference must point to a preceding executable call")
        result = results[index]
        return result if len(parts) == 1 else result[parts[1]]
    if isinstance(value, list):
        return [_resolve(v, results) for v in value]
    if isinstance(value, dict):
        return {k: _resolve(v, results) for k, v in value.items()}
    return value


def runtime_verify(text, tools):
    """Only public input + proposed response. Never accepts gold labels or a complete task."""
    try:
        response = parse_response(text)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return {"valid": False, "category": "format", "feedback": str(exc), "executable": False}
    if "clarification" in response:
        return {"valid": True, "category": "clarification", "feedback": "Clarification emitted.",
                "executable": False, "response": response}
    catalog = {t["name"]: t for t in tools}
    results, executable = [], True
    for call in response["calls"]:
        if not isinstance(call, dict) or not isinstance(call.get("arguments"), dict):
            return {"valid": False, "category": "schema", "feedback": "Each call needs name and arguments object.",
                    "executable": False}
        name = call.get("name")
        if not isinstance(name, str):
            return {"valid": False, "category": "schema", "feedback": "Tool name must be a string.",
                    "executable": False}
        if name not in catalog:
            return {"valid": False, "category": "tool", "feedback": f"Unknown tool {name}; use a supplied tool.",
                    "executable": False}
        try:
            args = _resolve(call["arguments"], results)
            _validate(args, catalog[name]["parameters"], name)
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
            return {"valid": False, "category": "schema", "feedback": str(exc), "executable": False}
        # A public dataset can use the same tool name with a different contract.
        if name in SCHEMAS and catalog[name]["parameters"] == SCHEMAS[name]["parameters"]:
            try:
                results.append(execute(name, args))
            except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
                return {"valid": False, "category": "execution", "feedback": str(exc), "executable": True}
        else:
            executable = False
            results.append(None)
    return {"valid": True, "category": "ok", "feedback": "Schema checks passed." +
            (" Tool execution succeeded." if executable else " Execution unavailable; semantics unverified."),
            "executable": executable, "results": results, "response": response}


def equivalent(a, b):
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    return a == b


def score_task(text, task):
    """Private offline grader; its output is never passed to the policy or feedback generator."""
    check = runtime_verify(text, task["tools"])
    expected = task["expected"]
    if isinstance(expected, dict) and "clarification" in expected:
        # This is an action-level check, not a semantic judge of clarification quality.
        return {"success": check["valid"] and check["category"] == "clarification",
                "exact_calls": False, "execution_success": None, "category": check["category"]}
    gold = runtime_verify(json.dumps({"calls": expected}), task["tools"])
    predicted_calls = check.get("response", {}).get("calls")
    exact = check["valid"] and equivalent(predicted_calls, expected)
    executed = None
    if check.get("executable") and gold.get("executable") and check["valid"] and gold["valid"]:
        executed = equivalent(check.get("results", [])[-1:], gold.get("results", [])[-1:])
    success = bool(exact or executed)
    return {"success": success, "exact_calls": bool(exact), "execution_success": executed,
            "tool_calls": len(predicted_calls) if isinstance(predicted_calls, list) else 0,
            "reference_tool_calls": len(expected),
            "excess_tool_calls": max(0, len(predicted_calls) - len(expected)) if isinstance(predicted_calls, list) else 0,
            "category": "ok" if success else check["category"] if not check["valid"] else "semantic"}
