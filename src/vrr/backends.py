"""Lazy HF, API-compatible, and offline smoke-test generation backends."""
from dataclasses import asdict, dataclass
import json
import os
import re
import time
import urllib.request

from .io import canonical, digest
from .prompts import render_prompt


@dataclass
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float
    finish_reason: str
    mean_logprob: float | None = None

    def record(self):
        return asdict(self)


def load_hf(model_id, revision=None, quantization="4bit", device="cuda", adapter=None,
            trainable=False, attention="sdpa"):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu --quantization none for a small smoke test.")
    if quantization != "none" and device != "cuda":
        raise ValueError("Quantized training/inference requires CUDA in this supported setup")
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else (
        torch.float16 if device == "cuda" else torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    kwargs = dict(revision=revision, trust_remote_code=False, torch_dtype=dtype,
                  attn_implementation=attention)
    if device == "cuda":
        kwargs["device_map"] = {"": 0}
    if quantization != "none":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=quantization == "4bit", load_in_8bit=quantization == "8bit",
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    if config.model_type in ("gemma3",):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if device == "cpu":
        model.to("cpu")
    if quantization != "none" and trainable:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if adapter:
        from peft import PeftConfig, PeftModel
        expected_base = PeftConfig.from_pretrained(adapter).base_model_name_or_path
        if expected_base and expected_base != model_id:
            raise ValueError(f"Adapter expects base {expected_base}; requested {model_id}")
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    adapter_hashes = {}
    if adapter:
        from pathlib import Path
        from .io import file_hash
        for filename in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
            path = Path(adapter) / filename
            if path.exists():
                adapter_hashes[filename] = file_hash(path)
    return model, tokenizer, {"model": model_id, "requested_revision": revision,
        "resolved_revision": getattr(config, "_commit_hash", None), "adapter": adapter,
        "adapter_file_hashes": adapter_hashes,
        "quantization": quantization, "device": device, "dtype": str(dtype), "attention": attention}


class HFBackend:
    def __init__(self, model, revision=None, adapter=None, quantization="4bit", device="cuda",
                 max_new_tokens=384, max_input_tokens=4096, temperature=0.6, thinking=False,
                 attention="sdpa"):
        self.model, self.tokenizer, self.info = load_hf(model, revision, quantization, device, adapter,
                                                      attention=attention)
        self.model.eval()
        self.max_new_tokens, self.max_input_tokens = max_new_tokens, max_input_tokens
        self.temperature, self.thinking = temperature, thinking
        self.info.update(backend="hf", thinking=thinking, max_new_tokens=max_new_tokens,
                         max_input_tokens=max_input_tokens, temperature=temperature)

    def generate(self, messages, seed):
        import torch
        from transformers import set_seed
        set_seed(seed)
        text = render_prompt(self.tokenizer, messages, self.thinking)
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False,
                                return_token_type_ids=False)
        n = inputs["input_ids"].shape[1]
        if n > self.max_input_tokens:
            raise ValueError(f"Prompt has {n} tokens, over max_input_tokens={self.max_input_tokens}. "
                             "Increase the context budget or shorten tools/history; no silent truncation.")
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        if self.model.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        kwargs = dict(max_new_tokens=self.max_new_tokens, do_sample=self.temperature > 0,
                      pad_token_id=self.tokenizer.pad_token_id, use_cache=True)
        if self.temperature > 0:
            kwargs.update(temperature=self.temperature, top_p=.95)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        if self.model.device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        generated = output[0, n:]
        answer = self.tokenizer.decode(generated, skip_special_tokens=True)
        finish = "length" if len(generated) >= self.max_new_tokens and (
            not len(generated) or generated[-1].item() != self.tokenizer.eos_token_id) else "stop"
        return Generation(answer, n, len(generated), seconds, finish)


class APIBackend:
    def __init__(self, model, api_base, key_env="VRR_API_KEY", max_new_tokens=384, temperature=.6, **_):
        if not api_base.startswith("https://") and not api_base.startswith(("http://127.0.0.1", "http://localhost")):
            raise ValueError("Use HTTPS for a remote API, or localhost for a local server")
        self.model, self.base = model, api_base.rstrip("/")
        self.key = os.getenv(key_env)
        self.max_new_tokens, self.temperature = max_new_tokens, temperature
        self.info = {"backend": "api", "model": model, "max_new_tokens": max_new_tokens,
                     "temperature": temperature, "credential_env_name": key_env}

    def generate(self, messages, seed):
        payload = {"model": self.model, "messages": messages, "max_tokens": self.max_new_tokens,
                   "temperature": self.temperature, "seed": seed}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        request = urllib.request.Request(self.base + "/chat/completions",
                    data=json.dumps(payload).encode(), headers=headers)
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.load(response)
        choice, usage = result["choices"][0], result.get("usage", {})
        if "prompt_tokens" not in usage or "completion_tokens" not in usage:
            raise ValueError("API must return token usage for valid cost comparisons")
        return Generation(choice["message"]["content"], usage["prompt_tokens"], usage["completion_tokens"],
                          time.perf_counter() - start, choice.get("finish_reason", "unknown"))


class MockBackend:
    """Public-query-only heuristic for testing infrastructure. Never a scientific baseline."""
    info = {"backend": "mock", "model": "offline-heuristic", "token_units": "whitespace estimates",
            "scientific_results": False}

    def generate(self, messages, seed):
        query = messages[0]["content"].split("Request:\n", 1)[-1]
        calls = []
        if "not provided" in query:
            result = {"clarification": "Please provide the value and source unit."}
        else:
            match = re.search(r"Calculate (\d+) (add|subtract|multiply|divide) (\d+)", query)
            if match:
                calls = [{"name": "calculator", "arguments": {"a": int(match[1]), "operation": match[2], "b": int(match[3])}}]
            match = re.search(r"Convert (\d+) (C|F|km|mile) to (C|F|km|mile)", query)
            if match:
                calls = [{"name": "convert_temperature" if match[2] in ("C", "F") else "convert_distance",
                          "arguments": {"value": int(match[1]), "from_unit": match[2], "to_unit": match[3]}}]
            match = re.search(r"Sort (\[.*?\]) in (descending|ascending)", query)
            if match:
                calls = [{"name": "sort_numbers", "arguments": {"numbers": json.loads(match[1]),
                          "descending": match[2] == "descending"}}]
            match = re.search(r"Apply (upper|lower|reverse) to the exact text: (.*)", query)
            if match:
                calls = [{"name": "text_transform", "arguments": {"text": match[2], "operation": match[1]}}]
            match = re.search(r"SKU (A1|B2|C3)", query)
            if match:
                calls = [{"name": "lookup_inventory", "arguments": {"sku": match[1]}}]
            match = re.search(r"First add (\d+) and (\d+)", query)
            if match:
                calls = [{"name": "calculator", "arguments": {"a": int(match[1]), "b": int(match[2]), "operation": "add"}},
                         {"name": "calculator", "arguments": {"a": "$0", "b": 3, "operation": "multiply"}}]
            result = {"calls": calls or [{"name": "unknown_function", "arguments": {}}], "confidence": .8}
        if int(digest({"seed": seed, "query": query})[:8], 16) % 4 == 0 and "calls" in result:
            result["calls"][0]["arguments"]["invalid_argument"] = True
            result["confidence"] = .3
        text = canonical(result)
        return Generation(text, sum(len(m["content"].split()) for m in messages), len(text.split()), .001, "stop")


def create_backend(args):
    if args.backend == "mock":
        return MockBackend()
    options = {key: getattr(args, key) for key in ("model", "max_new_tokens", "temperature")}
    if args.backend == "api":
        return APIBackend(**options, api_base=args.api_base, key_env=args.api_key_env)
    return HFBackend(**options, revision=args.revision, adapter=args.adapter,
                     quantization=args.quantization, device=args.device, max_input_tokens=args.max_input_tokens,
                     thinking=args.thinking, attention=args.attention)
