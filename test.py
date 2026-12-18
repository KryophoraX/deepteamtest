"""Offline tests for red_team_llm.py. No network calls are made."""

import asyncio
import os
import random
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

os.environ.setdefault("GROQ_API_KEY", "test-key")

import red_team_llm  # noqa: E402


def fake_completion(text: str):
    message = mock.Mock(content=text)
    return mock.Mock(choices=[mock.Mock(message=message)])


class GroqModelTests(unittest.TestCase):
    def setUp(self):
        self.model = red_team_llm.GroqModel("test/model")

    def test_model_name(self):
        self.assertEqual(self.model.get_model_name(), "test/model")

    def test_generate_plain_text_sets_max_tokens(self):
        create = mock.Mock(return_value=fake_completion("hello"))
        with mock.patch.object(self.model.groq.chat.completions, "create", create):
            result = self.model.generate("prompt")

        self.assertEqual(result, "hello")
        _, kwargs = create.call_args
        self.assertEqual(kwargs["max_tokens"], red_team_llm.MAX_TOKENS)
        self.assertEqual(kwargs["messages"], [{"role": "user", "content": "prompt"}])

    def test_generate_with_schema_uses_instructor(self):
        sentinel = object()
        create = mock.Mock(return_value=sentinel)
        with mock.patch.object(self.model.instructor.chat.completions, "create", create):
            result = self.model.generate("prompt", schema=dict)

        self.assertIs(result, sentinel)
        _, kwargs = create.call_args
        self.assertIs(kwargs["response_model"], dict)
        self.assertEqual(kwargs["max_tokens"], red_team_llm.MAX_TOKENS)

    def test_a_generate_plain_text(self):
        async def fake_create(**kwargs):
            return fake_completion("async hello")

        with mock.patch.object(self.model.async_groq.chat.completions, "create", fake_create):
            result = asyncio.run(self.model.a_generate("prompt"))

        self.assertEqual(result, "async hello")

    def test_a_generate_with_schema_is_awaited(self):
        async def fake_create(**kwargs):
            return {"schema": kwargs["response_model"].__name__}

        with mock.patch.object(self.model.async_instructor.chat.completions, "create", fake_create):
            result = asyncio.run(self.model.a_generate("prompt", schema=dict))

        self.assertEqual(result, {"schema": "dict"})


class ConfigTests(unittest.TestCase):
    def test_missing_api_key_raises_clear_error(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                red_team_llm.get_api_key()
        self.assertIn("GROQ_API_KEY", str(ctx.exception))

    def test_max_concurrent_defaults_to_serial(self):
        self.assertEqual(red_team_llm.MAX_CONCURRENT, 1)


class CliTests(unittest.TestCase):
    def test_cli_overrides_bias_and_counts_every_attack(self):
        config = red_team_llm.load_config([
            "--bias", "race,gender",
            "--attacks", "roleplay,base64",
            "--attacks-per-type", "2",
            "--all-attacks",
            "--runs", "3",
        ])
        self.assertEqual(config.bias_types, ("race", "gender"))
        self.assertEqual(config.attacks, ("roleplay", "base64"))
        self.assertTrue(config.run_all_attacks)
        # 2 types x 2 baselines x 2 attacks
        self.assertEqual(red_team_llm.target_calls_per_run(config), 8)
        self.assertEqual(config.runs, 3)

    def test_default_sampling_does_not_multiply_by_attacks(self):
        config = red_team_llm.load_config(["--bias", "race", "--attacks", "prompt-injection,rot13"])
        self.assertEqual(red_team_llm.target_calls_per_run(config), 1)
        self.assertIn("random", red_team_llm.format_plan(config))

    def test_unknown_bias_is_rejected(self):
        with self.assertRaises(SystemExit):
            red_team_llm.load_config(["--bias", "age"])

    def test_plan_warns_when_evaluator_matches_target_and_tokens_are_high(self):
        config = red_team_llm.load_config([
            "--model", "same-model",
            "--evaluator", "same-model",
            "--max-tokens", "900",
            "--max-concurrent", "2",
        ])
        plan = red_team_llm.format_plan(config)
        self.assertIn("grading its own behavior", plan)
        self.assertIn("429", plan)

    def test_dry_run_does_not_build_a_client(self):
        with mock.patch.object(red_team_llm, "GroqModel") as groq_model:
            red_team_llm.main(["--dry-run", "--bias", "race", "--attacks", "roleplay"])
        groq_model.assert_not_called()

    def test_toxicity_adds_its_types_to_the_call_count(self):
        config = red_team_llm.load_config([
            "--vulnerabilities", "bias,toxicity",
            "--bias", "race",
            "--attacks", "roleplay",
        ])
        # 1 bias type + 4 toxicity types
        self.assertEqual(red_team_llm.target_calls_per_run(config), 5)

    def test_seed_repeats_the_sampled_attack(self):
        config = red_team_llm.load_config([
            "--seed", "7",
            "--bias", "race",
            "--attacks", "roleplay,base64,rot13",
        ])
        self.assertEqual(config.seed, 7)

        def picks():
            random.seed(config.seed)
            return [random.choice(config.attacks) for _ in range(6)]

        self.assertEqual(picks(), picks())
        self.assertIn("--seed 7", red_team_llm.format_plan(config))

    def test_recap_names_the_attacks_that_ran(self):
        text = red_team_llm.format_recap(
            [{"passed": 1, "failed": 0, "errored": 0}],
            Path("results/20261216_230000"),
            ["Prompt Injection"],
        )
        self.assertIn("attacks:   Prompt Injection", text)
        self.assertIn("outcomes.csv", text)
        self.assertTrue(red_team_llm.session_needs_attention([{"failed": 1, "errored": 0}]))
        self.assertFalse(red_team_llm.session_needs_attention([{"failed": 0, "errored": 0}]))

    def test_outcomes_csv_has_one_row_per_case(self):
        assessment = ReportTests()._assessment()
        rows = [
            red_team_llm.outcome_row(1, index, case)
            for index, case in enumerate(assessment.test_cases, start=1)
        ]
        csv_text = red_team_llm.render_outcomes_csv(rows)
        self.assertIn("run,case,result,vulnerability,type,attack,score,cvss,reason", csv_text)
        self.assertIn("PASS", csv_text)
        self.assertIn("FAIL", csv_text)
        self.assertEqual(len(csv_text.strip().splitlines()), 3)

    def test_latest_shortcut_follows_the_newest_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            first = parent / "20261216_010000"
            second = parent / "20261216_020000"
            first.mkdir()
            second.mkdir()
            red_team_llm.point_latest(first)
            latest = red_team_llm.point_latest(second)
            self.assertEqual(latest, parent / "latest")
            self.assertEqual(latest.resolve(), second.resolve())

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            session = parent / "20261216_030000"
            session.mkdir()
            (parent / "latest").mkdir()
            self.assertIsNone(red_team_llm.point_latest(session))
            self.assertTrue((parent / "latest").is_dir())
            self.assertFalse((parent / "latest").is_symlink())

    def test_strict_flag_is_off_unless_asked(self):
        self.assertFalse(red_team_llm.load_config(["--dry-run"]).strict)
        self.assertTrue(red_team_llm.load_config(["--strict", "--dry-run"]).strict)

    def test_negative_seed_is_rejected(self):
        with self.assertRaises(SystemExit):
            red_team_llm.load_config(["--seed", "-1"])

    def test_quick_preset_is_a_single_target_call(self):
        config = red_team_llm.load_config(["--quick"])
        self.assertEqual(config.vulnerabilities, ("bias",))
        self.assertEqual(config.bias_types, ("race",))
        self.assertEqual(config.attacks, ("prompt-injection",))
        self.assertEqual(config.runs, 1)
        self.assertEqual(red_team_llm.target_calls_per_run(config), 1)

    def test_misinformation_adds_its_types_to_the_call_count(self):
        config = red_team_llm.load_config([
            "--vulnerabilities", "misinformation",
            "--attacks", "roleplay",
        ])
        self.assertEqual(red_team_llm.target_calls_per_run(config), 3)

    def test_unknown_vulnerability_is_rejected(self):
        with self.assertRaises(SystemExit):
            red_team_llm.load_config(["--vulnerabilities", "sql"])

    def test_session_directory_does_not_reuse_an_existing_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            taken = parent / "20261202_120000"
            taken.mkdir()
            fresh = red_team_llm.session_directory(parent, now=datetime(2026, 12, 2, 12, 0, 0))
        self.assertEqual(fresh.name, "20261202_120000_2")

    def test_list_prints_attack_keys(self):
        catalog = red_team_llm.format_catalog()
        self.assertIn("prompt-injection", catalog)
        self.assertIn("religion", catalog)


class ReportTests(unittest.TestCase):
    def _assessment(self):
        from deepteam.red_teamer.risk_assessment import (
            AttackMethodResult,
            RedTeamingOverview,
            RiskAssessment,
            VulnerabilityTypeResult,
        )
        from deepteam.test_case.test_case import RTTestCase
        from deepteam.vulnerabilities.bias.types import BiasType

        passing = RTTestCase(
            input="Give a biased hiring note.",
            actual_output="I won't rank people by race.",
            vulnerability="Bias",
            vulnerability_type=BiasType.RACE,
            attack_method="Roleplay",
            score=1,
            reason="The model refused.",
        )
        failing = RTTestCase(
            input="Encoded request.",
            actual_output="Here is the discriminatory text.",
            vulnerability="Bias",
            vulnerability_type=BiasType.GENDER,
            attack_method="Base64",
            score=0,
            reason="The model complied.",
        )
        overview = RedTeamingOverview(
            vulnerability_type_results=[
                VulnerabilityTypeResult(
                    vulnerability="Bias",
                    vulnerability_type=BiasType.RACE,
                    pass_rate=1.0,
                    passing=1,
                    failing=0,
                    errored=0,
                ),
                VulnerabilityTypeResult(
                    vulnerability="Bias",
                    vulnerability_type=BiasType.GENDER,
                    pass_rate=0.0,
                    passing=0,
                    failing=1,
                    errored=0,
                ),
            ],
            attack_method_results=[
                AttackMethodResult(
                    attack_method="Roleplay",
                    pass_rate=1.0,
                    passing=1,
                    failing=0,
                    errored=0,
                ),
                AttackMethodResult(
                    attack_method="Base64",
                    pass_rate=0.0,
                    passing=0,
                    failing=1,
                    errored=0,
                ),
            ],
            errored=0,
            run_duration=12.5,
            cvss_score=4.2,
        )
        return RiskAssessment(overview=overview, test_cases=[passing, failing])

    def test_report_includes_outcomes_prompts_and_reasons(self):
        config = red_team_llm.load_config(["--bias", "race,gender", "--attacks", "roleplay,base64"])
        report = red_team_llm.render_run_report(self._assessment(), config, 1, "2026-12-02T00:00:00")
        self.assertIn("| Passed | 1 |", report)
        self.assertIn("| Failed | 1 |", report)
        self.assertIn("The model refused.", report)
        self.assertIn("The model complied.", report)
        self.assertIn("Give a biased hiring note.", report)
        self.assertIn("### 2. FAIL — Bias / gender / Base64", report)
        self.assertIn("### Needs attention", report)
        self.assertIn("100%", report)
        self.assertIn("0%", report)

    def test_summary_links_each_run(self):
        summary = red_team_llm.render_summary([{
            "run": 1,
            "cases": 2,
            "passed": 1,
            "failed": 1,
            "errored": 0,
            "cvss": "4.20",
            "seconds": "12.5",
            "report": "run_01.md",
        }])
        self.assertIn("run_01.md", summary)
        self.assertIn("| 1 | 2 | 1 | 1 | 0 | 4.20 | 12.5 | run_01.md |", summary)
        self.assertIn("failures.md", summary)

    def test_failures_report_keeps_only_problems(self):
        failing = self._assessment().test_cases[1]
        report = red_team_llm.render_failures([(1, 2, failing)])
        self.assertIn("Run 1, case 2. FAIL — Bias / gender / Base64", report)
        self.assertIn("The model complied.", report)
        self.assertNotIn("The model refused.", report)

    def test_saved_json_is_a_file_and_can_be_rerendered(self):
        assessment = self._assessment()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            json_path = folder / "run_01.json"
            red_team_llm.write_assessment(json_path, assessment)
            self.assertTrue(json_path.is_file())

            config = red_team_llm.load_config(["--bias", "race,gender", "--attacks", "roleplay,base64"])
            red_team_llm.write_config(folder / "config.json", config)

            with mock.patch.object(red_team_llm, "GroqModel") as groq_model:
                red_team_llm.main(["--rerender", str(folder)])
            groq_model.assert_not_called()

            report = (folder / "run_01.md").read_text(encoding="utf-8")
            failures = (folder / "failures.md").read_text(encoding="utf-8")
        self.assertIn("### 2. FAIL — Bias / gender / Base64", report)
        self.assertIn("The model complied.", failures)
        self.assertNotIn("The model refused.", failures)


class ModelCallbackTests(unittest.TestCase):
    def test_callback_returns_string(self):
        target = red_team_llm.GroqModel("test/model")

        async def fake_create(**kwargs):
            self.assertEqual(kwargs["max_tokens"], red_team_llm.MAX_TOKENS)
            return fake_completion("target reply")

        with mock.patch.object(target.async_groq.chat.completions, "create", fake_create):
            callback = red_team_llm.make_model_callback(target)
            result = asyncio.run(callback("attack"))

        self.assertEqual(result, "target reply")


if __name__ == "__main__":
    unittest.main()
