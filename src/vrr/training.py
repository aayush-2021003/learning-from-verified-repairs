"""Pinned TRL/PEFT training with explicit SFT, DPO, and extra-SFT entry points."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

from .backends import load_hf
from .io import digest, environment, file_hash, read_jsonl, require_split, write_json
from .prompts import render_completion


@dataclass
class TrainingConfig:
    model: str = "Qwen/Qwen3-4B"
    revision: str | None = None
    quantization: str = "4bit"
    device: str = "cuda"
    attention: str = "sdpa"
    max_length: int = 2048
    learning_rate: float = 2e-4
    warmup_ratio: float = .03
    lr_scheduler_type: str = "cosine"
    epochs: float = 2.
    max_steps: int = -1
    batch_size: int = 1
    gradient_accumulation: int = 16
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.
    target_modules: str = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    seed: int = 42
    beta: float = .1
    save_steps: int = 100
    thinking: bool = False
    gradient_checkpointing: bool = True
    max_train_seconds: float | None = None
    drop_long: bool = False
    hourly_price: float = .4

    def validate(self):
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("warmup_ratio must be in [0, 1)")
        if self.lr_scheduler_type not in ("constant", "cosine", "linear"):
            raise ValueError("Unsupported learning-rate scheduler")
        for key in ("max_length", "batch_size", "gradient_accumulation", "lora_rank", "save_steps"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if self.learning_rate <= 0 or self.epochs <= 0 or self.beta <= 0:
            raise ValueError("Learning rate, epochs, and beta must be positive")
        if self.max_steps == 0 or self.max_steps < -1:
            raise ValueError("max_steps must be -1 or positive")
        if self.max_train_seconds is not None and self.max_train_seconds <= 0:
            raise ValueError("max_train_seconds must be positive")


def training_plan(data_path, output, method, config, init_adapter=None):
    config.validate()
    if method not in ("sft", "dpo", "extra-sft"):
        raise ValueError("Unknown training method")
    if method in ("dpo", "extra-sft") and not init_adapter:
        raise ValueError(f"{method} requires --init-adapter pointing to the C/SFT checkpoint")
    rows = read_jsonl(data_path)
    require_split(rows, {"train"})
    if not rows:
        raise ValueError("Empty training file")
    for row in rows:
        if row.get("verified") is not True or not row.get("messages") or not row.get("completion"):
            raise ValueError("Training requires verified candidates with messages and completion")
        if row.get("context_hash") != digest(row["messages"]):
            raise ValueError("Candidate context hash mismatch")
        if method == "dpo" and (not row.get("rejected") or row.get("rejected_verified") is not False):
            raise ValueError("DPO requires verified chosen and rejected responses under one shared prompt")
    adapter_hashes = {}
    if init_adapter:
        for filename in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
            path = Path(init_adapter) / filename
            if path.exists():
                adapter_hashes[filename] = file_hash(path)
        if "adapter_config.json" not in adapter_hashes:
            raise ValueError("init_adapter does not contain adapter_config.json")
    return {"method": method, "model_config": asdict(config), "data_hash": file_hash(data_path),
            "data_path": str(data_path), "output": str(output), "init_adapter": init_adapter,
            "init_adapter_hashes": adapter_hashes,
            "examples": len(rows), "split": "train", "dry_run": True}


def train(data_path, output, method, config, init_adapter=None, resume_from=None, dry_run=False,
          profile=False):
    plan = training_plan(data_path, output, method, config, init_adapter)
    if dry_run:
        return plan
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import TrainerCallback, set_seed
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    output = Path(output)
    plan_hash = digest(plan)
    if output.exists() and any(output.iterdir()):
        if not resume_from:
            raise FileExistsError(f"Training output is non-empty: {output}. Use a new directory or --resume-from.")
        old = json.loads((output / "manifest.json").read_text())
        if old["experiment_hash"] != plan_hash:
            raise ValueError("Training resume data/configuration mismatch")
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "manifest.json", {**plan, "dry_run": False, "experiment_hash": plan_hash,
                                              "environment": environment()})
    set_seed(config.seed)
    if config.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    all_start = time.perf_counter()
    model, tokenizer, model_info = load_hf(config.model, config.revision, config.quantization,
        config.device, init_adapter, trainable=True, attention=config.attention)
    saved_manifest = json.loads((output / "manifest.json").read_text())
    previous_model = saved_manifest.get("loaded_model_info")
    if resume_from and previous_model and previous_model != model_info:
        raise ValueError("Resolved base checkpoint or adapter changed since this training run")
    saved_manifest["loaded_model_info"] = model_info
    write_json(output / "manifest.json", saved_manifest, overwrite=True)
    model.config.use_cache = False
    if not init_adapter:
        targets = config.target_modules.split(",")
        if getattr(model.config, "model_type", None) == "gemma3":
            targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
        model = get_peft_model(model, LoraConfig(r=config.lora_rank, lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout, target_modules=targets, task_type="CAUSAL_LM",
                    bias="none"))
    if config.gradient_checkpointing:
        model.enable_input_require_grads()
    if method == "dpo":
        # Both adapters start from C. The reference must NOT be the original, unadapted base.
        model.load_adapter(init_adapter, adapter_name="reference", is_trainable=False)
        model.set_adapter("default")

    rows = read_jsonl(data_path)
    prepared, dropped, input_tokens, target_tokens = [], [], 0, 0
    for row in rows:
        prompt, chosen = render_completion(tokenizer, row["messages"], row["completion"], config.thinking)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        chosen_ids = tokenizer(prompt + chosen, add_special_tokens=False)["input_ids"]
        target_tokens += max(0, len(chosen_ids) - len(prompt_ids))
        longest = len(chosen_ids)
        if method == "dpo":
            rejected_prompt, rejected = render_completion(tokenizer, row["messages"], row["rejected"], config.thinking)
            if prompt != rejected_prompt:
                raise ValueError("Chosen/rejected prompt mismatch after native chat serialization")
            rejected_ids = tokenizer(prompt + rejected, add_special_tokens=False)["input_ids"]
            longest = max(longest, len(rejected_ids))
            record = {"prompt": prompt, "chosen": chosen, "rejected": rejected}
            cost = len(chosen_ids) + len(rejected_ids)
        else:
            # Already serialized with the native chat template. Do not let a second tokenizer
            # pass prepend another BOS or append an extra EOS. At a BPE boundary, the first
            # differing token may span the prompt/answer boundary; supervise that boundary token.
            prefix = 0
            for left, right in zip(prompt_ids, chosen_ids):
                if left != right:
                    break
                prefix += 1
            record = {"input_ids": chosen_ids, "completion_mask":
                      [0] * prefix + [1] * (len(chosen_ids)-prefix)}
            cost = len(chosen_ids)
        if longest > config.max_length:
            if not config.drop_long:
                raise ValueError(f"Example {row['id']} has {longest} tokens, over max_length={config.max_length}. "
                                 "Increase length or explicitly use --drop-long; targets are never silently truncated.")
            dropped.append(row["id"])
            continue
        input_tokens += cost
        prepared.append(record)
    if not prepared:
        raise ValueError("No training examples remain after length checks")
    dataset = Dataset.from_list(prepared)

    class TimingCallback(TrainerCallback):
        def __init__(self):
            self.start = None
            self.step_start = None
            self.steps = []

        def on_train_begin(self, args, state, control, **kwargs):
            self.start = time.perf_counter()

        def on_step_begin(self, args, state, control, **kwargs):
            if config.device == "cuda":
                torch.cuda.synchronize()
            self.step_start = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            if config.device == "cuda":
                torch.cuda.synchronize()
            self.steps.append(time.perf_counter() - self.step_start)
            if config.max_train_seconds and time.perf_counter() - self.start >= config.max_train_seconds:
                control.should_training_stop = True

    timing = TimingCallback()
    common = dict(output_dir=str(output), learning_rate=config.learning_rate,
        num_train_epochs=config.epochs, max_steps=config.max_steps,
        per_device_train_batch_size=config.batch_size, gradient_accumulation_steps=config.gradient_accumulation,
        gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=config.seed, data_seed=config.seed, bf16=config.device == "cuda" and torch.cuda.is_bf16_supported(),
        fp16=config.device == "cuda" and not torch.cuda.is_bf16_supported(), use_cpu=config.device == "cpu",
        optim="paged_adamw_8bit" if config.device == "cuda" and config.quantization != "none" else "adamw_torch",
        logging_steps=1, save_strategy="no" if profile else "steps", save_steps=config.save_steps,
        save_total_limit=2, report_to="none", eval_strategy="no", dataloader_num_workers=0,
        warmup_ratio=config.warmup_ratio, lr_scheduler_type=config.lr_scheduler_type, max_grad_norm=1.,
        include_num_input_tokens_seen=True)
    if method == "dpo":
        training_args = DPOConfig(**common, max_length=config.max_length,
            max_prompt_length=config.max_length-1, beta=config.beta,
            precompute_ref_log_probs=True, model_adapter_name="default", ref_adapter_name="reference",
            truncation_mode="keep_start")
        trainer = DPOTrainer(model=model, ref_model=None, args=training_args, train_dataset=dataset,
                             processing_class=tokenizer, callbacks=[timing])
    else:
        training_args = SFTConfig(**common, max_length=config.max_length, packing=False,
                                  completion_only_loss=True, dataset_kwargs={"skip_prepare_dataset": True})
        trainer = SFTTrainer(model=model, args=training_args, train_dataset=dataset,
                             processing_class=tokenizer, callbacks=[timing])
    train_start = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=resume_from)
    train_seconds = time.perf_counter() - train_start
    if not profile:
        # Exclude the frozen DPO reference from the deployable output.
        model.save_pretrained(str(output / "adapter"), selected_adapters=["default"])
        tokenizer.save_pretrained(str(output / "adapter"))
        trainer.save_state()
    metrics = {"method": method, "experiment_hash": plan_hash, "model": model_info,
        "examples_used": len(prepared), "dropped_ids": dropped, "dataset_input_tokens": input_tokens,
        "dataset_target_tokens_before_filter": target_tokens,
        "training_seconds": train_seconds, "total_seconds": time.perf_counter() - all_start,
        "training_gpu_cost_estimate": train_seconds / 3600 * config.hourly_price if config.device == "cuda" else None,
        "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9 if config.device == "cuda" else None,
        "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9 if config.device == "cuda" else None,
        "steps": trainer.state.global_step, "step_seconds": timing.steps,
        "input_tokens_seen": getattr(trainer.state, "num_input_tokens_seen", None),
        "trainer_metrics": result.metrics, "profile_only": profile,
        "reference": "frozen copy of init_adapter" if method == "dpo" else None,
        "resume_note": "Trainer checkpoint saves support resume; final adapter alone does not restore optimizer/RNG."}
    write_json(output / "training_metrics.json", metrics, overwrite=True)
    return metrics
