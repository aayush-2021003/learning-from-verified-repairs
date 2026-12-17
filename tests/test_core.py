import copy
import json
from pathlib import Path
import tempfile
import unittest

from vrr.analysis import failure_profile, paired_bootstrap, report
from vrr.backends import MockBackend
from vrr.cli import configure, parser
from vrr.data import build_tasks, harvest, import_xlam, preferences, seed_candidates, select_candidates
from vrr.experiments import experiment_commands
from vrr.external import import_bfcl, export_bfcl
from vrr.io import assert_disjoint, digest, read_jsonl, write_jsonl
from vrr.policies import features, fit_gate
from vrr.runner import episode, grade_episode, run_inference
from vrr.tools import SCHEMAS, parse_response, runtime_verify, score_task
from vrr.training import TrainingConfig, training_plan


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        build_tasks(self.root / "data", 30, holdout_families=["composition"])
        self.train = read_jsonl(self.root / "data/train.jsonl")
        self.dev = read_jsonl(self.root / "data/dev.jsonl")
        self.test = read_jsonl(self.root / "data/test.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def task(self):
        return next(t for t in self.train if t["family"] == "arithmetic")

    def test_json_contract_and_no_code_execution(self):
        value = parse_response('```json\n{"calls":[{"name":"x","arguments":{}}]}\n```')
        self.assertEqual(value["calls"][0]["name"], "x")
        for text in ("__import__('os').system('false')", "[]", '{"calls":[]}', '{"confidence":NaN}'):
            with self.assertRaises(ValueError):
                parse_response(text)

    def test_runtime_feedback_does_not_receive_or_reveal_gold(self):
        task = self.task()
        response = json.dumps({"calls": task["expected"]})
        check = runtime_verify(response, task["tools"])
        self.assertTrue(check["valid"])
        self.assertNotIn("expected", check)
        with self.assertRaises(TypeError):
            runtime_verify(response, task["tools"], task["expected"])

    def test_execution_and_numeric_equivalence(self):
        task = self.task()
        self.assertTrue(score_task(json.dumps({"calls": task["expected"]}), task)["success"])
        bad = copy.deepcopy(task["expected"])
        bad[0]["arguments"]["a"] = "not a number"
        self.assertEqual(runtime_verify(json.dumps({"calls": bad}), task["tools"])["category"], "schema")

    def test_runtime_cannot_execute_an_imported_incompatible_tool(self):
        foreign = {"name": "calculator", "parameters": {"type": "object", "properties": {"x": {"type": "number"}}}}
        check = runtime_verify('{"calls":[{"name":"calculator","arguments":{"x":3}}]}', [foreign])
        self.assertTrue(check["valid"])
        self.assertFalse(check["executable"])

    def test_composed_tools_and_bad_references(self):
        task = next(t for t in self.test if t["family"] == "composition")
        good = json.dumps({"calls": task["expected"]})
        self.assertTrue(score_task(good, task)["success"])
        self.assertFalse(runtime_verify(good.replace('"$0"', '"$8"'), task["tools"])["valid"])

    def test_grouped_splits_and_held_out_compositions(self):
        assert_disjoint(self.train, self.dev, self.test)
        self.assertTrue(all(r["family"] != "composition" for r in self.train+self.dev))
        cloned = copy.deepcopy(self.train[0])
        cloned["id"] += "copy"
        cloned["query"] += " paraphrase"
        with self.assertRaises(ValueError):
            assert_disjoint(self.train, [cloned])

    def test_holdout_tool_is_not_a_training_distractor(self):
        build_tasks(self.root / "held", 10, holdout_families=["distance"])
        for task in read_jsonl(self.root / "held/train.jsonl"):
            self.assertNotIn("convert_distance", [t["name"] for t in task["tools"]])

    def test_xlam_import_normalizes_primitive_types_and_groups_catalogs(self):
        source = self.root / "xlam.json"
        raw = [{"query": f"Find user {i}", "tools": json.dumps([{"name": "find", "parameters":
                {"id": {"type": "int", "required": True}}}]), "answers": json.dumps([
                {"name": "find", "arguments": {"id": i}}])} for i in range(6)]
        source.write_text(json.dumps(raw))
        import_xlam(source, self.root / "xlam")
        splits = [read_jsonl(self.root / f"xlam/{s}.jsonl") for s in ("train", "dev", "test")]
        self.assertEqual(sum(bool(s) for s in splits), 1)
        t = next(s[0] for s in splits if s)
        self.assertTrue(runtime_verify(json.dumps({"calls": t["expected"]}), t["tools"])["valid"])

    def seeds(self):
        path = self.root / "candidates.jsonl"
        seed_candidates(self.train, path)
        return path

    def test_candidates_and_preferences_require_train_split(self):
        with self.assertRaises(ValueError):
            seed_candidates(self.dev, self.root / "bad.jsonl")
        path = self.seeds()
        rows = read_jsonl(path)
        preferences(rows, self.root / "prefs.jsonl")
        pairs = read_jsonl(self.root / "prefs.jsonl")
        self.assertTrue(pairs)
        for p in pairs:
            self.assertEqual(p["context_hash"], digest(p["messages"]))
            self.assertTrue(p["verified"])
            self.assertFalse(p["rejected_verified"])
        pairs[0]["messages"] = [{"role": "user", "content": "different context"}]
        with self.assertRaises(ValueError):
            preferences(pairs, self.root / "tampered.jsonl")

    def test_selection_is_reproducible_and_does_not_accept_test_profiles(self):
        rows = read_jsonl(self.seeds())
        a, b = self.root / "a.jsonl", self.root / "b.jsonl"
        select_candidates(rows, a, count=10, seed=9)
        select_candidates(rows, b, count=10, seed=9)
        self.assertEqual(a.read_text(), b.read_text())
        with self.assertRaises(ValueError):
            select_candidates(rows, self.root / "c.jsonl", token_budget=500)
        with self.assertRaises(ValueError):
            select_candidates(rows, self.root / "c.jsonl", failure_profile={"split": "test"})

    def test_private_answers_cannot_change_episode_actions(self):
        task = self.task()
        a = episode(task["query"], task["tools"], MockBackend(), policy="fixed")
        changed = copy.deepcopy(task)
        changed["expected"][0]["arguments"]["a"] = 1234567
        b = episode(changed["query"], changed["tools"], MockBackend(), policy="fixed")
        self.assertEqual([x["messages"] for x in a["attempts"]], [x["messages"] for x in b["attempts"]])
        self.assertEqual([x["candidates"][0]["text"] for x in a["attempts"]],
                         [x["candidates"][0]["text"] for x in b["attempts"]])

    def test_single_policy_never_retries(self):
        t = self.task()
        result = episode(t["query"], t["tools"], MockBackend(), policy="single", max_retries=5)
        self.assertEqual(len(result["attempts"]), 1)

    def test_resume_is_exact_and_rejects_configuration_changes(self):
        run = self.root / "run"
        args = (self.root / "data/dev.jsonl", run, MockBackend(), "dev")
        run_inference(*args, policy="fixed", limit=8)
        text = (run / "traces.jsonl").read_text()
        run_inference(*args, policy="fixed", limit=8, resume=True)
        self.assertEqual(text, (run / "traces.jsonl").read_text())
        with self.assertRaises(ValueError):
            run_inference(*args, policy="adaptive", limit=8, resume=True)

    def test_failure_profile_and_gate_reject_test_runs(self):
        run = self.root / "test"
        run_inference(self.root / "data/test.jsonl", run, MockBackend(), "test", limit=8)
        with self.assertRaises(ValueError):
            failure_profile(run)
        with self.assertRaises(ValueError):
            fit_gate([], {"split": "test", "policy": "fixed"})

    def test_harvest_keeps_same_context_pairs(self):
        run = self.root / "collection"
        run_inference(self.root / "data/train.jsonl", run, MockBackend(), "train", samples=2,
                      policy="fixed", limit=20)
        output = self.root / "harvest.jsonl"
        result = harvest(run, self.train, output)
        self.assertGreater(result["preference_pairs"], 0)
        for row in read_jsonl(output):
            self.assertEqual(row["context_hash"], digest(row["messages"]))

    def test_analysis_and_paired_intervals(self):
        run = self.root / "eval"
        run_inference(self.root / "data/test.jsonl", run, MockBackend(), "test", limit=8)
        traces = read_jsonl(run / "traces.jsonl")
        result = paired_bootstrap(traces, traces, 100)
        self.assertEqual(result["ci95"], [0., 0.])
        self.assertEqual(result["success_rate_delta_right_minus_left"], 0.)
        report([run], self.root / "report")
        self.assertIn("Mock runs", (self.root / "report/index.html").read_text())
        with self.assertRaises(ValueError):
            paired_bootstrap(traces, traces[:-1])

    def test_features_ignore_private_score(self):
        t = self.task()
        trace = grade_episode(episode(t["query"], t["tools"], MockBackend()), t)
        c = trace["attempts"][0]["candidates"][0]
        a = features(c)
        c["score"]["success"] = not c["score"]["success"]
        self.assertEqual(a, features(c))

    def test_gate_fitting_and_runtime_use_are_development_only(self):
        run = self.root / "gate-dev"
        run_inference(self.root / "data/dev.jsonl", run, MockBackend(), "dev", policy="fixed")
        manifest = json.loads((run / "manifest.json").read_text())
        gate = fit_gate(read_jsonl(run / "traces.jsonl"), manifest, epochs=3)
        self.assertEqual(len(gate["weights"]), 7)
        run_inference(self.root / "data/test.jsonl", self.root / "gated", MockBackend(), "test",
                      policy="adaptive", gate=gate, limit=5)
        gate["split"] = "test"
        with self.assertRaises(ValueError):
            run_inference(self.root / "data/test.jsonl", self.root / "bad-gate", MockBackend(), "test", gate=gate)

    def test_malformed_tool_name_is_a_scored_failure_not_a_crash(self):
        result = runtime_verify('{"calls":[{"name":{},"arguments":{}}]}', list(SCHEMAS.values()))
        self.assertFalse(result["valid"])

    def test_dry_training_plan_requires_verified_data_and_continuation_adapter(self):
        data = self.seeds()
        plan = training_plan(data, self.root / "training", "sft", TrainingConfig())
        self.assertTrue(plan["dry_run"])
        with self.assertRaises(ValueError):
            training_plan(data, self.root / "training", "dpo", TrainingConfig())

    def test_configuration_flags_override_json(self):
        cfg = self.root / "config.json"
        cfg.write_text('{"model":"something","max_new_tokens":100,"thinking":true}')
        args = parser().parse_args(["infer", "--config", str(cfg), "--model", "override", "--data", "x",
                                    "--split", "dev", "--output", "y", "--no-thinking"])
        configure(args)
        self.assertEqual(args.model, "override")
        self.assertEqual(args.max_new_tokens, 100)
        self.assertFalse(args.thinking)

    def test_time_matched_continuation_can_disable_warmup(self):
        from vrr.cli import training_config
        args = parser().parse_args(["train", "--data", str(self.seeds()), "--output", "unused",
            "--warmup-ratio", "0", "--lr-scheduler-type", "constant"])
        cfg = training_config(configure(args))
        plan = training_plan(args.data, args.output, "sft", cfg)
        self.assertEqual(plan["model_config"]["warmup_ratio"], 0)
        self.assertEqual(plan["model_config"]["lr_scheduler_type"], "constant")
        for ratio in (-.1, 1., float("nan")):
            with self.assertRaises(ValueError):
                TrainingConfig(warmup_ratio=ratio).validate()

    def test_independent_matrix_flags(self):
        commands = experiment_commands("inference-only", ["A", "C"], [42], ["single"], "data", "runs", "config")
        self.assertTrue(all(c[3] == "infer" for c in commands))
        self.assertTrue(all("train" not in c for c in commands))
        compute = experiment_commands("compute-only", ["A"], [42], ["single"], "data", "runs", "config")
        self.assertIn("dev.jsonl", " ".join(compute[0]))

    def test_external_bfcl_is_explicitly_ungraded(self):
        source = self.root / "bfcl.jsonl"
        write_jsonl(source, [{"id": "simple_0", "question": [[{"role": "user", "content": "Do something"}]],
                             "function": [SCHEMAS["calculator"]]}])
        tasks = self.root / "bfcl_tasks.jsonl"
        import_bfcl(source, tasks, "simple", "pinned")
        run = self.root / "bfcl"
        result = run_inference(tasks, run, MockBackend(), "test")
        self.assertIsNone(result["success_rate"])
        export_bfcl(run, self.root / "bfcl_predictions.jsonl")


if __name__ == "__main__":
    unittest.main()
