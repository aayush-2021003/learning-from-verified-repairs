"""Print or execute independent A-E experiment stages. Never rents a GPU."""
from pathlib import Path
import shlex
import subprocess
import sys


def experiment_commands(mode, conditions, seeds, policies, data_root, run_root, config,
                        eval_data=None, split="test", backend="hf", limit=None):
    data, runs = Path(data_root), Path(run_root)
    base = [sys.executable, "-m", "vrr"]
    commands = []
    for seed in seeds:
        for condition in conditions:
            if condition not in "ABCDE" or len(condition) != 1:
                raise ValueError("Conditions must be A/B/C/D/E")
            adapter = runs / "train" / condition / f"seed-{seed}" / "adapter"
            init = runs / "train" / "C" / f"seed-{seed}" / "adapter"
            selected = data / "selected" / ("uniform.jsonl" if condition == "B" else
                        "preferences.jsonl" if condition == "D" else "failure.jsonl")
            if mode == "training-only":
                if condition == "A":
                    continue
                method = "dpo" if condition == "D" else "extra-sft" if condition == "E" else "sft"
                cmd = base + ["train", "--config", config, "--method", method, "--data", str(selected),
                              "--output", str(adapter.parent), "--seed", str(seed)]
                if condition in "DE":
                    cmd += ["--init-adapter", str(init), "--learning-rate", "0.000005"]
                # Equal steps are a starting protocol, not equal FLOPs or wall-clock; report measurements.
                if condition in "DE":
                    cmd += ["--max-steps", "100"]
                commands.append(cmd)
            elif mode in ("inference-only", "compute-only"):
                path = eval_data or str(data / "sandbox" / f"{split}.jsonl")
                for policy in (policies if mode == "inference-only" else ["single"]):
                    if mode == "inference-only":
                        cmd = base + ["infer", "--data", path, "--split", split,
                            "--output", str(runs / "eval" / split / condition / f"seed-{seed}" / policy),
                            "--policy", policy, "--seed", str(seed)]
                    else:
                        # Compute calibration always uses dev rather than final test data.
                        cmd = base + ["profile", "--operation", "inference", "--data",
                            str(data / "sandbox" / "dev.jsonl"), "--output",
                            str(runs / "profiles" / f"{condition}-seed-{seed}.json"), "--iterations", "5"]
                    cmd += ["--config", config, "--backend", backend]
                    if condition != "A":
                        cmd += ["--adapter", str(adapter)]
                    if limit is not None and mode == "inference-only":
                        cmd += ["--limit", str(limit)]
                    commands.append(cmd)
            elif mode != "analysis-only":
                raise ValueError("Unknown experiment mode")
    if mode == "analysis-only":
        folders = [str(runs / "eval" / split / c / f"seed-{s}" / p)
                   for s in seeds for c in conditions for p in policies]
        commands.append(base + ["analyze", "--runs", *folders, "--output", str(runs / "report")])
    return commands


def launch(commands, execute=False):
    for command in commands:
        print(shlex.join(command), flush=True)
        if execute:
            subprocess.run(command, check=True)
    return {"commands": len(commands), "executed": execute,
            "note": "D/E use equal optimizer steps, NOT guaranteed equal compute. Use measured profiling and "
                    "--max-train-seconds for a separately named wall-clock-matched control."}
