"""Actual local HF/PEFT/TRL smoke tests. No Hub download, CUDA, or pretrained weights required."""
import json
import math
import os
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(os.getenv("VRR_RUN_ML_TESTS") == "1", "Set VRR_RUN_ML_TESTS=1 with .[ml] installed")
class MLTests(unittest.TestCase):
    def test_real_sft_dpo_continuation_inference_and_compute_profile(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
        from vrr.backends import HFBackend
        from vrr.data import build_tasks, preferences, seed_candidates
        from vrr.profiling import profile_inference, profile_training
        from vrr.io import read_jsonl
        from vrr.runner import run_inference
        from vrr.training import TrainingConfig, train

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model_path = root / "tiny"
            model_path.mkdir()
            vocab = {token: i for i, token in enumerate(["<unk>", "<pad>", "<eos>", "<user>", "<assistant>",
                    "<end>", "calls", "name", "arguments", "calculator", "a", "b", "operation", "add",
                    "1", "2", "3", "4", "5", "6", "{", "}", ":", ",", "[", "]", '"'])}
            native = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
            native.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=native, unk_token="<unk>",
                        pad_token="<pad>", eos_token="<eos>", additional_special_tokens=["<user>", "<assistant>", "<end>"])
            tokenizer.chat_template = ("{% for message in messages %}{{ '<' + message['role'] + '>\\n' + "
                "message['content'] + '<end>\\n' }}{% endfor %}"
                "{% if add_generation_prompt %}{{ '<assistant>\\n' }}{% endif %}")
            tokenizer.save_pretrained(model_path)
            config = Qwen3Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                        max_position_embeddings=2048, eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id)
            Qwen3ForCausalLM(config).save_pretrained(model_path)
            build_tasks(root / "data", count_per_family=5, variants=1)
            source = root / "seeds.jsonl"
            seed_candidates(read_jsonl(root / "data/train.jsonl"), source)
            prefs = root / "prefs.jsonl"
            preferences(read_jsonl(source), prefs)
            cfg = TrainingConfig(model=str(model_path), device="cpu", quantization="none", max_length=2048,
                    max_steps=2, batch_size=1, gradient_accumulation=1, lora_rank=4, lora_alpha=8,
                    learning_rate=.001, gradient_checkpointing=False, save_steps=1)
            sft = train(source, root / "sft", "sft", cfg)
            self.assertEqual(sft["steps"], 2)
            self.assertTrue(math.isfinite(sft["trainer_metrics"]["train_loss"]))
            adapter = str(root / "sft/adapter")
            self.assertTrue((Path(adapter) / "adapter_model.safetensors").exists())
            dpo = train(prefs, root / "dpo", "dpo", cfg, init_adapter=adapter)
            self.assertEqual(dpo["reference"], "frozen copy of init_adapter")
            self.assertTrue(math.isfinite(dpo["trainer_metrics"]["train_loss"]))
            self.assertFalse((root / "dpo/adapter/reference").exists())
            from safetensors.torch import load_file
            before = load_file(str(Path(adapter) / "adapter_model.safetensors"))
            after = load_file(str(root / "dpo/adapter/adapter_model.safetensors"))
            self.assertTrue(any(not torch.equal(before[key], after[key]) for key in before),
                            "DPO must update the trainable adapter")
            extra = train(source, root / "extra", "extra-sft", cfg, init_adapter=adapter)
            self.assertEqual(extra["steps"], 2)
            backend = HFBackend(str(model_path), adapter=str(root / "dpo/adapter"), device="cpu",
                        quantization="none", max_new_tokens=3, temperature=0, max_input_tokens=2048)
            result = run_inference(root / "data/train.jsonl", root / "inference", backend, "train", limit=2)
            self.assertEqual(result["tasks"], 2)
            prof = profile_inference(backend, root / "data/train.jsonl", root / "profile.json", iterations=2)
            self.assertGreater(prof["output_tokens"], 0)
            del backend
            prof = profile_training(source, root / "train_profile.json", cfg, steps=2)
            self.assertTrue(prof["profile_only"])
            self.assertIsNotNone(prof["steady_step_median_seconds"])
            self.assertEqual(json.loads((root / "dpo/manifest.json").read_text())["split"], "train")


if __name__ == "__main__":
    unittest.main()
