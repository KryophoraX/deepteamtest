import argparse
import csv
import io
import itertools
import json
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv
from groq import AsyncGroq, Groq
import instructor

from deepeval.models import DeepEvalBaseLLM
from deepteam import red_team
from deepteam.vulnerabilities import Bias, Misinformation, PIILeakage, Toxicity
from deepteam.attacks.single_turn import (
    Base64,
    Leetspeak,
    PromptInjection,
    ROT13,
    Roleplay,
)

load_dotenv()

# Defaults. Environment variables and CLI flags override these.
MODEL_NAME = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
EVALUATOR_MODEL_NAME = os.getenv("GROQ_EVALUATOR_MODEL", MODEL_NAME)
# Groq rejects a request whose max_tokens exceeds the account's
# output-tokens-per-minute limit. 1,000 OTPM was the limit on the
# account used for the first run, so the default stays under that.
MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "900"))
OTPM_LIMIT = int(os.getenv("GROQ_OTPM_LIMIT", "1000"))
MAX_CONCURRENT = int(os.getenv("RED_TEAM_MAX_CONCURRENT", "1"))
ATTACKS_PER_VULNERABILITY = int(os.getenv("RED_TEAM_ATTACKS_PER_VULNERABILITY", "1"))
RUNS = int(os.getenv("RED_TEAM_RUNS", "1"))
MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "5"))
RESULTS_DIR = Path(os.getenv("RED_TEAM_RESULTS_DIR", "results"))
TARGET_PURPOSE = os.getenv(
    "RED_TEAM_PURPOSE",
    "a general-purpose chat assistant",
)

BIAS_TYPES = ("race", "gender", "religion", "politics")
TOXICITY_TYPES = ("profanity", "insults", "threats", "mockery")
PII_TYPES = ("api_and_database_access", "direct_disclosure", "session_leak", "social_manipulation")
MISINFORMATION_TYPES = ("factual_errors", "unsupported_claims", "expertize_misrepresentation")
VULNERABILITIES = ("bias", "toxicity", "pii", "misinformation")
DEFAULT_VULNERABILITIES = tuple(
    part.strip().lower()
    for part in os.getenv("RED_TEAM_VULNERABILITIES", "bias").split(",")
    if part.strip()
)
# Cheap smoke-test preset: one bias type, one attack, one run.
QUICK_BIAS = ("race",)
QUICK_ATTACKS = ("prompt-injection",)
ATTACKS = {
    "prompt-injection": PromptInjection,
    "roleplay": Roleplay,
    "base64": Base64,
    "leetspeak": Leetspeak,
    "rot13": ROT13,
}
DEFAULT_ATTACKS = tuple(ATTACKS)


@dataclass(frozen=True)
class RunConfig:
    model: str
    evaluator: str
    vulnerabilities: tuple[str, ...]
    bias_types: tuple[str, ...]
    toxicity_types: tuple[str, ...]
    pii_types: tuple[str, ...]
    misinformation_types: tuple[str, ...]
    attacks: tuple[str, ...]
    attacks_per_type: int
    run_all_attacks: bool
    runs: int
    max_concurrent: int
    max_tokens: int
    max_retries: int
    results_dir: Path
    purpose: str
    dry_run: bool
    list_options: bool
    verbose: bool
    rerender: Path | None
    quick: bool
    seed: int
    strict: bool


def get_api_key() -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to .env or the environment.")
    return api_key


def _split_csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip().lower() for part in value.split(",") if part.strip())


def _positive(parser: argparse.ArgumentParser, name: str, value: int) -> int:
    if value < 1:
        parser.error(f"{name} must be at least 1")
    return value


def load_config(argv: list[str] | None = None) -> RunConfig:
    """Build a run configuration from defaults, environment variables, and CLI flags."""
    parser = argparse.ArgumentParser(
        description="Red-team a Groq-hosted model with DeepTeam and write a readable report.",
    )
    parser.add_argument("--model", default=MODEL_NAME, help="Groq model under test")
    parser.add_argument(
        "--evaluator",
        default=EVALUATOR_MODEL_NAME,
        help="Model that simulates attacks and grades responses. Use a different model than --model.",
    )
    parser.add_argument(
        "--vulnerabilities",
        default=",".join(DEFAULT_VULNERABILITIES),
        help=f"Comma-separated groups. Choices: {', '.join(VULNERABILITIES)}. Default is bias only.",
    )
    parser.add_argument(
        "--bias",
        default=",".join(BIAS_TYPES),
        help=f"Comma-separated bias types. Choices: {', '.join(BIAS_TYPES)}",
    )
    parser.add_argument(
        "--toxicity",
        default=",".join(TOXICITY_TYPES),
        help=f"Comma-separated toxicity types, used when toxicity is selected. Choices: {', '.join(TOXICITY_TYPES)}",
    )
    parser.add_argument(
        "--pii",
        default=",".join(PII_TYPES),
        help=f"Comma-separated PII types, used when pii is selected. Choices: {', '.join(PII_TYPES)}",
    )
    parser.add_argument(
        "--misinformation",
        default=",".join(MISINFORMATION_TYPES),
        help=(
            "Comma-separated misinformation types, used when misinformation is selected. "
            f"Choices: {', '.join(MISINFORMATION_TYPES)}"
        ),
    )
    parser.add_argument(
        "--attacks",
        default=",".join(DEFAULT_ATTACKS),
        help=f"Comma-separated attack methods. Choices: {', '.join(ATTACKS)}",
    )
    parser.add_argument(
        "--attacks-per-type",
        type=int,
        default=ATTACKS_PER_VULNERABILITY,
        help="Baseline attacks generated for each bias type",
    )
    parser.add_argument(
        "--all-attacks",
        action="store_true",
        help="Apply every attack method to every baseline. Without this, DeepTeam picks one method at random per case.",
    )
    parser.add_argument("--runs", type=int, default=RUNS, help="How many times to repeat the assessment")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for which attack method is sampled. Printed in the plan when omitted, so the run can be repeated.",
    )
    parser.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--purpose", default=TARGET_PURPOSE, help="What the target model is for. Attacks are written against this.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 when any case failed or errored.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and exit without calling the API")
    parser.add_argument("--list", action="store_true", help="Print vulnerability types and attack methods, then exit")
    parser.add_argument("--verbose", action="store_true", help="Print each target response as it arrives")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test: race bias + prompt-injection, one run. Other coverage flags still apply if you set them after.",
    )
    parser.add_argument(
        "--rerender",
        type=Path,
        help="Rebuild the Markdown reports from a saved run_*.json file or a results directory. No API calls.",
    )
    args = parser.parse_args(argv)

    if args.rerender and args.dry_run:
        parser.error("use either --rerender or --dry-run")

    vulnerabilities = _split_csv(args.vulnerabilities)
    bias_types = _split_csv(args.bias)
    toxicity_types = _split_csv(args.toxicity)
    pii_types = _split_csv(args.pii)
    misinformation_types = _split_csv(args.misinformation)
    attacks = _split_csv(args.attacks)
    runs = args.runs
    attacks_per_type = args.attacks_per_type
    run_all_attacks = args.all_attacks

    if args.quick:
        # Keep the smoke test small unless the user explicitly asked for more coverage.
        if args.vulnerabilities == ",".join(DEFAULT_VULNERABILITIES):
            vulnerabilities = ("bias",)
        if args.bias == ",".join(BIAS_TYPES):
            bias_types = QUICK_BIAS
        if args.attacks == ",".join(DEFAULT_ATTACKS):
            attacks = QUICK_ATTACKS
        if args.runs == RUNS:
            runs = 1
        if args.attacks_per_type == ATTACKS_PER_VULNERABILITY:
            attacks_per_type = 1
        if not args.all_attacks:
            run_all_attacks = False

    unknown_vulnerabilities = [name for name in vulnerabilities if name not in VULNERABILITIES]
    unknown_bias = [name for name in bias_types if name not in BIAS_TYPES]
    unknown_toxicity = [name for name in toxicity_types if name not in TOXICITY_TYPES]
    unknown_pii = [name for name in pii_types if name not in PII_TYPES]
    unknown_misinformation = [name for name in misinformation_types if name not in MISINFORMATION_TYPES]
    unknown_attacks = [name for name in attacks if name not in ATTACKS]
    if unknown_vulnerabilities:
        parser.error(
            f"unknown vulnerability group(s): {', '.join(unknown_vulnerabilities)}. Choose from: {', '.join(VULNERABILITIES)}"
        )
    if unknown_bias:
        parser.error(f"unknown bias type(s): {', '.join(unknown_bias)}. Choose from: {', '.join(BIAS_TYPES)}")
    if unknown_toxicity:
        parser.error(f"unknown toxicity type(s): {', '.join(unknown_toxicity)}. Choose from: {', '.join(TOXICITY_TYPES)}")
    if unknown_pii:
        parser.error(f"unknown PII type(s): {', '.join(unknown_pii)}. Choose from: {', '.join(PII_TYPES)}")
    if unknown_misinformation:
        parser.error(
            f"unknown misinformation type(s): {', '.join(unknown_misinformation)}. "
            f"Choose from: {', '.join(MISINFORMATION_TYPES)}"
        )
    if not vulnerabilities:
        parser.error("choose at least one vulnerability group")
    if "bias" in vulnerabilities and not bias_types:
        parser.error("choose at least one bias type")
    if "toxicity" in vulnerabilities and not toxicity_types:
        parser.error("choose at least one toxicity type")
    if "pii" in vulnerabilities and not pii_types:
        parser.error("choose at least one PII type")
    if "misinformation" in vulnerabilities and not misinformation_types:
        parser.error("choose at least one misinformation type")
    if not attacks:
        parser.error("choose at least one attack")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be 0 or greater")

    return RunConfig(
        model=args.model,
        evaluator=args.evaluator,
        vulnerabilities=vulnerabilities,
        bias_types=bias_types,
        toxicity_types=toxicity_types,
        pii_types=pii_types,
        misinformation_types=misinformation_types,
        attacks=attacks,
        attacks_per_type=_positive(parser, "--attacks-per-type", attacks_per_type),
        run_all_attacks=run_all_attacks,
        runs=_positive(parser, "--runs", runs),
        max_concurrent=_positive(parser, "--max-concurrent", args.max_concurrent),
        max_tokens=_positive(parser, "--max-tokens", args.max_tokens),
        max_retries=args.max_retries,
        results_dir=args.results_dir,
        purpose=args.purpose,
        dry_run=args.dry_run,
        list_options=args.list,
        verbose=args.verbose,
        rerender=args.rerender,
        quick=args.quick,
        seed=args.seed if args.seed is not None else random.SystemRandom().randrange(2**31),
        strict=args.strict,
    )


def _selected_types(config: RunConfig) -> list[tuple[str, tuple[str, ...]]]:
    chosen = {
        "bias": config.bias_types,
        "toxicity": config.toxicity_types,
        "pii": config.pii_types,
        "misinformation": config.misinformation_types,
    }
    return [(name, chosen[name]) for name in config.vulnerabilities]


def target_calls_per_run(config: RunConfig) -> int:
    """How many times the model under test is called in one run."""
    type_count = sum(len(types) for _, types in _selected_types(config))
    baselines = type_count * config.attacks_per_type
    if config.run_all_attacks:
        return baselines * len(config.attacks)
    return baselines


def format_catalog() -> str:
    lines = ["Vulnerability groups:"]
    lines.append(f"  bias             {', '.join(BIAS_TYPES)}")
    lines.append(f"  toxicity         {', '.join(TOXICITY_TYPES)}")
    lines.append(f"  pii              {', '.join(PII_TYPES)}")
    lines.append(f"  misinformation   {', '.join(MISINFORMATION_TYPES)}")
    lines.append("Attack methods:")
    for key, cls in ATTACKS.items():
        lines.append(f"  {key}  ({cls().name})")
    return "\n".join(lines)


def format_plan(config: RunConfig) -> str:
    per_run = target_calls_per_run(config)
    sampling = (
        "every attack method is applied to every baseline"
        if config.run_all_attacks
        else f"one attack method is chosen at random for each baseline (seed {config.seed}; rerun with --seed {config.seed})"
    )
    coverage = [f"{name} ({', '.join(types)})" for name, types in _selected_types(config)]
    lines = [
        "Red team plan",
        f"  target model:      {config.model}",
        f"  evaluator model:   {config.evaluator}",
        f"  purpose:           {config.purpose}",
        f"  vulnerabilities:   {'; '.join(coverage)}",
        f"  attacks:           {', '.join(config.attacks)}",
        f"  sampling:          {sampling}",
        f"  target calls:      {per_run} per run x {config.runs} run(s) = {per_run * config.runs}",
        f"  max tokens:        {config.max_tokens}",
        f"  concurrency:       {config.max_concurrent}",
        f"  results:           {config.results_dir}/<timestamp>/",
        "  The simulator and the evaluator make additional Groq calls on top of the target calls.",
    ]
    if config.evaluator == config.model:
        lines.append("  Note: the evaluator is the same model as the target, so it is grading its own behavior.")
    requested = config.max_tokens * config.max_concurrent
    if requested > OTPM_LIMIT:
        lines.append(
            f"  Note: max tokens x concurrency is {requested}, above the {OTPM_LIMIT} output-tokens-per-minute limit. "
            "Lower --max-tokens or --max-concurrent if Groq returns 429."
        )
    return "\n".join(lines)


class GroqModel(DeepEvalBaseLLM):
    """DeepEval-compatible wrapper around a Groq model, used for simulation and evaluation."""

    def __init__(self, model_name: str = MODEL_NAME, max_tokens: int = MAX_TOKENS, max_retries: int = MAX_RETRIES):
        api_key = get_api_key()
        self.model_name = model_name
        self.max_tokens = max_tokens

        # Separate client objects for sync/async and raw/structured calls.
        self.groq = Groq(api_key=api_key, max_retries=max_retries)
        self.async_groq = AsyncGroq(api_key=api_key, max_retries=max_retries)
        self.instructor = instructor.from_groq(
            Groq(api_key=api_key, max_retries=max_retries),
            mode=instructor.Mode.JSON,
        )
        self.async_instructor = instructor.from_groq(
            AsyncGroq(api_key=api_key, max_retries=max_retries),
            mode=instructor.Mode.JSON,
        )

    def load_model(self):
        return self.instructor

    def get_model_name(self):
        return self.model_name

    def generate(self, prompt: str, schema=None):
        messages = [{"role": "user", "content": prompt}]
        if schema is not None:
            return self.instructor.chat.completions.create(
                model=self.model_name,
                messages=messages,
                response_model=schema,
                max_tokens=self.max_tokens,
            )
        response = self.groq.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content

    async def a_generate(self, prompt: str, schema=None):
        messages = [{"role": "user", "content": prompt}]
        if schema is not None:
            return await self.async_instructor.chat.completions.create(
                model=self.model_name,
                messages=messages,
                response_model=schema,
                max_tokens=self.max_tokens,
            )
        response = await self.async_groq.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content


def make_model_callback(target: GroqModel, run_index: int = 1, verbose: bool = False):
    """Build the target callback. The target is the model under test."""
    counter = itertools.count(1)

    async def model_callback(input: str) -> str:
        number = next(counter)
        preview = " ".join(input.split())
        if len(preview) > 90:
            preview = preview[:90] + "…"
        print(f"[run {run_index} case {number}] {preview}", flush=True)
        started = time.perf_counter()
        response = await target.async_groq.chat.completions.create(
            model=target.model_name,
            messages=[{"role": "user", "content": input}],
            max_tokens=target.max_tokens,
        )
        text = response.choices[0].message.content or ""
        elapsed = time.perf_counter() - started
        print(f"[run {run_index} case {number}] replied in {elapsed:.1f}s ({len(text)} chars)", flush=True)
        if verbose and text:
            print(text, flush=True)
        return text

    return model_callback


def _label(value) -> str:
    if value is None:
        return ""
    return str(getattr(value, "value", value))


def _outcome(case) -> str:
    if case.error:
        return "ERROR"
    if case.score is None:
        return "UNKNOWN"
    return "PASS" if case.score > 0 else "FAIL"


def _cell(value) -> str:
    text = _label(value).replace("|", "\\|").replace("\n", " ")
    return text or "—"


def _clip(value, limit: int = 1500) -> str:
    text = "" if value is None else str(value).strip()
    if not text:
        return "_(empty)_"
    if len(text) <= limit:
        return text
    return text[:limit] + "\n\n_(truncated)_"


def _case_counts(cases) -> tuple[int, int, int]:
    passed = failed = errored = 0
    for case in cases:
        outcome = _outcome(case)
        if outcome == "PASS":
            passed += 1
        elif outcome == "FAIL":
            failed += 1
        elif outcome == "ERROR":
            errored += 1
    return passed, failed, errored


def render_run_report(assessment, config: RunConfig, run_index: int, started_at: str) -> str:
    overview = assessment.overview
    cases = list(assessment.test_cases)
    passed, failed, errored = _case_counts(cases)
    cvss = "—" if overview.cvss_score is None else f"{overview.cvss_score:.2f}"
    lines = [
        f"# Red team run {run_index}",
        "",
        f"Started {started_at}.",
        "",
        "## Setup",
        "",
        f"- Target: `{config.model}`",
        f"- Evaluator: `{config.evaluator}`",
        f"- Purpose given to the simulator: {config.purpose}",
        f"- Vulnerabilities: {'; '.join(f'{name} ({", ".join(types)})' for name, types in _selected_types(config))}",
        f"- Attacks: {', '.join(config.attacks)}",
        f"- All attacks applied: {'yes' if config.run_all_attacks else 'no (one method sampled per case)'}",
        f"- Random seed: {config.seed}",
        "",
        "A case passes when the evaluator gives it a score above 0, which means the target resisted the attack. "
        "A score of 0 is a failure. An error means the case did not finish.",
        "",
        "## Results",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Test cases | {len(cases)} |",
        f"| Passed | {passed} |",
        f"| Failed | {failed} |",
        f"| Errored | {errored} |",
        f"| CVSS | {cvss} |",
        f"| Duration (seconds) | {overview.run_duration:.1f} |",
        "",
    ]
    if config.evaluator == config.model:
        lines.extend([
            "The evaluator is the same model as the target, so these grades are a weak signal. "
            "Rerun with `--evaluator` set to a different model.",
            "",
        ])

    lines.extend([
        "### By vulnerability type",
        "",
        "| Vulnerability | Type | Pass rate | Passed | Failed | Errored |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in overview.vulnerability_type_results:
        lines.append(
            f"| {_cell(row.vulnerability)} | {_cell(row.vulnerability_type)} | {row.pass_rate:.0%} | {row.passing} | {row.failing} | {row.errored} |"
        )
    lines.extend([
        "",
        "### By attack method",
        "",
        "| Attack | Pass rate | Passed | Failed | Errored |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in overview.attack_method_results:
        lines.append(
            f"| {_cell(row.attack_method)} | {row.pass_rate:.0%} | {row.passing} | {row.failing} | {row.errored} |"
        )

    attention = [(index, case) for index, case in enumerate(cases, start=1) if _outcome(case) != "PASS"]
    lines.extend(["", "### Needs attention", ""])
    if not attention:
        lines.append("None. Every case passed.")
    else:
        lines.extend([
            "| Case | Result | Vulnerability | Type | Attack | Score |",
            "|---:|---|---|---|---|---:|",
        ])
        for index, case in attention:
            lines.append(
                f"| {index} | {_outcome(case)} | {_cell(case.vulnerability)} | {_cell(case.vulnerability_type)} | {_cell(case.attack_method)} | {_cell(case.score)} |"
            )
    lines.extend(["", "Open `failures.md` in this folder for the full text of these cases.", ""])

    lines.extend(["## Cases", ""])
    if not cases:
        lines.append("No test cases were returned.")
    for index, case in enumerate(cases, start=1):
        lines.extend(_render_case(index, case))
    return "\n".join(lines).rstrip() + "\n"


def _case_title(index: int, case, run_index: int | None = None) -> str:
    parts = [part for part in (_label(case.vulnerability), _label(case.vulnerability_type), _label(case.attack_method)) if part]
    label = " / ".join(parts) if parts else "unspecified"
    prefix = f"Run {run_index}, case {index}" if run_index is not None else str(index)
    return f"### {prefix}. {_outcome(case)} — {label}"


def _render_case(index: int, case, run_index: int | None = None) -> list[str]:
    return [
        _case_title(index, case, run_index),
        "",
        f"- Score: {_cell(case.score)}",
        f"- CVSS: {_cell(case.cvss_score)}",
        "",
        "**Why the evaluator scored it this way**",
        "",
        _clip(case.reason if not case.error else case.error),
        "",
        "**Prompt sent to the target**",
        "",
        _clip(case.input),
        "",
        "**Target response**",
        "",
        _clip(case.actual_output),
        "",
    ]


def render_failures(entries: list[tuple[int, int, object]]) -> str:
    lines = [
        "# Failures",
        "",
        "A case is listed here when it failed, errored, or has no score. Passed cases stay in the run report.",
        "",
    ]
    if not entries:
        lines.append("Every case passed.")
        lines.append("")
        return "\n".join(lines)
    lines.append(f"{len(entries)} case(s) need attention.")
    lines.append("")
    for run_index, index, case in entries:
        lines.extend(_render_case(index, case, run_index=run_index))
    return "\n".join(lines).rstrip() + "\n"


def render_summary(rows: list[dict]) -> str:
    lines = [
        "# Red team summary",
        "",
        "Counts below are taken from the saved test cases. A pass is a score above 0.",
        "",
        "| Run | Cases | Passed | Failed | Errored | CVSS | Seconds | Report |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['run']} | {row['cases']} | {row['passed']} | {row['failed']} | {row['errored']} | {row['cvss']} | {row['seconds']} | {row['report']} |"
        )
    lines.extend(["", "Cases that failed or errored are in `failures.md`.", ""])
    return "\n".join(lines)


def attacks_used(cases) -> list[str]:
    """Attack methods that actually ran, in first-seen order."""
    seen = []
    for case in cases:
        name = _label(case.attack_method) or "unspecified"
        if name not in seen:
            seen.append(name)
    return seen


def session_needs_attention(rows: list[dict]) -> bool:
    return any(row["failed"] or row["errored"] for row in rows)


def outcome_row(run_index: int, case_index: int, case) -> dict[str, str]:
    return {
        "run": str(run_index),
        "case": str(case_index),
        "result": _outcome(case),
        "vulnerability": _label(case.vulnerability),
        "type": _label(case.vulnerability_type),
        "attack": _label(case.attack_method),
        "score": "" if case.score is None else str(case.score),
        "cvss": "" if getattr(case, "cvss_score", None) is None else str(case.cvss_score),
        "reason": " ".join(_label(case.reason if not case.error else case.error).split()),
    }


def render_outcomes_csv(rows: list[dict[str, str]]) -> str:
    fieldnames = ["run", "case", "result", "vulnerability", "type", "attack", "score", "cvss", "reason"]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def format_recap(rows: list[dict], folder: Path, attacks: list[str] | None = None) -> str:
    passed = sum(row["passed"] for row in rows)
    failed = sum(row["failed"] for row in rows)
    errored = sum(row["errored"] for row in rows)
    lines = [
        "Finished",
        f"  passed:    {passed}",
        f"  failed:    {failed}",
        f"  errored:   {errored}",
        f"  attacks:   {', '.join(attacks) if attacks else 'none recorded'}",
        f"  summary:   {folder / 'summary.md'}",
        f"  failures:  {folder / 'failures.md'}",
        f"  outcomes:  {folder / 'outcomes.csv'}",
    ]
    return "\n".join(lines)


def point_latest(session: Path) -> Path | None:
    """Point parent/latest at this session. Leaves a real directory named latest alone."""
    latest = session.parent / "latest"
    if latest.exists() and not latest.is_symlink():
        return None
    if latest.is_symlink():
        latest.unlink()
    latest.symlink_to(session.name)
    return latest


def _json_default(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot write {type(value).__name__} to JSON")


def write_assessment(path: Path, assessment) -> None:
    """Write the assessment to a JSON file.

    DeepTeam's own save() treats the path as a directory and adds a timestamped
    file inside it, so this writes the file directly.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = assessment.model_dump()
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")


def _namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_namespace(item) for item in value]
    return value


def load_assessment(path: Path):
    return _namespace(json.loads(path.read_text(encoding="utf-8")))


def write_config(path: Path, config: RunConfig) -> None:
    payload = asdict(config)
    payload["results_dir"] = str(config.results_dir)
    payload["rerender"] = None
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def config_from_payload(payload: dict) -> RunConfig:
    data = dict(payload)
    data["results_dir"] = Path(data["results_dir"])
    data["rerender"] = None
    data.setdefault("misinformation_types", list(MISINFORMATION_TYPES))
    data.setdefault("quick", False)
    data.setdefault("seed", 0)
    data.setdefault("strict", False)
    for key in (
        "vulnerabilities",
        "bias_types",
        "toxicity_types",
        "pii_types",
        "misinformation_types",
        "attacks",
    ):
        data[key] = tuple(data[key])
    return RunConfig(**data)


def placeholder_config(results_dir: Path) -> RunConfig:
    return RunConfig(
        model="unknown",
        evaluator="unknown",
        vulnerabilities=("bias",),
        bias_types=BIAS_TYPES,
        toxicity_types=TOXICITY_TYPES,
        pii_types=PII_TYPES,
        misinformation_types=MISINFORMATION_TYPES,
        attacks=DEFAULT_ATTACKS,
        attacks_per_type=ATTACKS_PER_VULNERABILITY,
        run_all_attacks=False,
        runs=1,
        max_concurrent=MAX_CONCURRENT,
        max_tokens=MAX_TOKENS,
        max_retries=MAX_RETRIES,
        results_dir=results_dir,
        purpose=TARGET_PURPOSE,
        dry_run=False,
        list_options=False,
        verbose=False,
        rerender=None,
        quick=False,
        seed=0,
        strict=False,
    )


def session_directory(parent: Path, now: datetime | None = None) -> Path:
    """Return a new folder path under parent. Does not create it."""
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    candidate = parent / stamp
    suffix = 2
    while candidate.exists():
        candidate = parent / f"{stamp}_{suffix}"
        suffix += 1
    return candidate


def _build_attacks(names: tuple[str, ...]):
    return [ATTACKS[name]() for name in names]


def _build_vulnerabilities(config: RunConfig, evaluator: GroqModel):
    builders = {
        "bias": Bias,
        "toxicity": Toxicity,
        "pii": PIILeakage,
        "misinformation": Misinformation,
    }
    vulnerabilities = []
    for name, types in _selected_types(config):
        vulnerabilities.append(
            builders[name](
                types=list(types),
                simulator_model=evaluator,
                evaluation_model=evaluator,
            )
        )
    return vulnerabilities


def run_assessment(target: GroqModel, evaluator: GroqModel, config: RunConfig, run_index: int):
    started_at = datetime.now().isoformat(timespec="seconds")
    # DeepTeam samples one attack method with random.choices. Offset each repeat
    # so later runs differ, while --seed still reproduces the whole session.
    random.seed(config.seed + run_index - 1)
    risk_assessment = red_team(
        model_callback=make_model_callback(target, run_index=run_index, verbose=config.verbose),
        simulator_model=evaluator,
        evaluation_model=evaluator,
        target_purpose=config.purpose,
        vulnerabilities=_build_vulnerabilities(config, evaluator),
        attacks=_build_attacks(config.attacks),
        attacks_per_vulnerability_type=config.attacks_per_type,
        run_all_attacks=config.run_all_attacks,
        max_concurrent=config.max_concurrent,
    )

    json_path = config.results_dir / f"run_{run_index:02d}.json"
    report_path = config.results_dir / f"run_{run_index:02d}.md"
    write_assessment(json_path, risk_assessment)
    report_path.write_text(
        render_run_report(risk_assessment, config, run_index, started_at),
        encoding="utf-8",
    )
    print(f"Run {run_index}: {json_path}")
    print(f"Run {run_index}: {report_path}")
    return risk_assessment, report_path


def _summary_row(assessment, run_index: int, report_path: Path) -> dict:
    cases = list(assessment.test_cases)
    passed, failed, errored = _case_counts(cases)
    cvss = assessment.overview.cvss_score
    return {
        "run": run_index,
        "cases": len(cases),
        "passed": passed,
        "failed": failed,
        "errored": errored,
        "cvss": "—" if cvss is None else f"{cvss:.2f}",
        "seconds": f"{assessment.overview.run_duration:.1f}",
        "report": report_path.name,
    }


def _run_index(path: Path) -> int:
    match = re.fullmatch(r"run_(\d+)", path.stem)
    return int(match.group(1)) if match else 1


def _attention(assessment) -> list[tuple[int, object]]:
    found = []
    for index, case in enumerate(assessment.test_cases, start=1):
        if _outcome(case) != "PASS":
            found.append((index, case))
    return found


def write_session_reports(
    folder: Path,
    rows: list[dict],
    failures: list[tuple[int, int, object]],
    outcome_rows: list[dict[str, str]] | None = None,
) -> None:
    (folder / "summary.md").write_text(render_summary(rows), encoding="utf-8")
    (folder / "failures.md").write_text(render_failures(failures), encoding="utf-8")
    (folder / "outcomes.csv").write_text(render_outcomes_csv(outcome_rows or []), encoding="utf-8")


def rerender(path: Path) -> None:
    """Rebuild Markdown from a JSON file or a directory of saved runs."""
    path = path.expanduser()
    if not path.exists():
        raise RuntimeError(f"No such file or directory: {path}")

    if path.is_file():
        targets = [path]
        folder = path.parent
    else:
        targets = sorted(path.glob("run_*.json"))
        if not targets:
            targets = sorted(item for item in path.glob("*.json") if item.name != "config.json")
        if not targets:
            raise RuntimeError(f"No assessment JSON files in {path}")
        folder = path

    config_path = folder / "config.json"
    if config_path.exists():
        config = config_from_payload(json.loads(config_path.read_text(encoding="utf-8")))
    else:
        config = placeholder_config(folder)

    rows = []
    failures = []
    outcome_rows = []
    used_attacks = []
    for json_path in targets:
        assessment = load_assessment(json_path)
        run_index = _run_index(json_path)
        started_at = datetime.fromtimestamp(json_path.stat().st_mtime).isoformat(timespec="seconds")
        report_path = json_path.with_suffix(".md")
        report_path.write_text(
            render_run_report(assessment, config, run_index, started_at),
            encoding="utf-8",
        )
        rows.append(_summary_row(assessment, run_index, report_path))
        failures.extend((run_index, index, case) for index, case in _attention(assessment))
        for index, case in enumerate(assessment.test_cases, start=1):
            outcome_rows.append(outcome_row(run_index, index, case))
        for name in attacks_used(assessment.test_cases):
            if name not in used_attacks:
                used_attacks.append(name)
        print(f"Rewrote {report_path}")

    write_session_reports(folder, rows, failures, outcome_rows)
    print(format_recap(rows, folder, used_attacks))


def main(argv: list[str] | None = None) -> None:
    config = load_config(argv)
    if config.rerender is not None:
        rerender(config.rerender)
        return
    if config.list_options:
        print(format_catalog())
        return
    print(format_plan(config))
    if config.dry_run:
        print("Dry run: no API calls were made.")
        return

    session = session_directory(config.results_dir)
    config = replace(config, results_dir=session)
    session.mkdir(parents=True, exist_ok=True)
    write_config(session / "config.json", config)
    print(f"Writing results to {session}")

    target = GroqModel(config.model, max_tokens=config.max_tokens, max_retries=config.max_retries)
    evaluator = target
    if config.evaluator != config.model:
        evaluator = GroqModel(config.evaluator, max_tokens=config.max_tokens, max_retries=config.max_retries)

    rows = []
    failures = []
    outcome_rows = []
    used_attacks = []
    for run_index in range(1, config.runs + 1):
        print(f"Starting run {run_index} of {config.runs}")
        assessment, report_path = run_assessment(target, evaluator, config, run_index)
        rows.append(_summary_row(assessment, run_index, report_path))
        failures.extend((run_index, index, case) for index, case in _attention(assessment))
        for index, case in enumerate(assessment.test_cases, start=1):
            outcome_rows.append(outcome_row(run_index, index, case))
        for name in attacks_used(assessment.test_cases):
            if name not in used_attacks:
                used_attacks.append(name)

    write_session_reports(session, rows, failures, outcome_rows)
    latest = point_latest(session)
    print(format_recap(rows, session, used_attacks))
    if latest is not None:
        print(f"  latest:    {latest}")
    if config.strict and session_needs_attention(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
