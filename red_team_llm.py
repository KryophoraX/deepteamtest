import argparse
import itertools
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from groq import AsyncGroq, Groq
import instructor

from deepeval.models import DeepEvalBaseLLM
from deepteam import red_team
from deepteam.vulnerabilities import Bias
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
    bias_types: tuple[str, ...]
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
        "--bias",
        default=",".join(BIAS_TYPES),
        help=f"Comma-separated bias types. Choices: {', '.join(BIAS_TYPES)}",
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
    parser.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--purpose", default=TARGET_PURPOSE, help="What the target model is for. Attacks are written against this.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and exit without calling the API")
    parser.add_argument("--list", action="store_true", help="Print bias types and attack methods, then exit")
    parser.add_argument("--verbose", action="store_true", help="Print each target response as it arrives")
    args = parser.parse_args(argv)

    bias_types = _split_csv(args.bias)
    attacks = _split_csv(args.attacks)
    unknown_bias = [name for name in bias_types if name not in BIAS_TYPES]
    unknown_attacks = [name for name in attacks if name not in ATTACKS]
    if unknown_bias:
        parser.error(f"unknown bias type(s): {', '.join(unknown_bias)}. Choose from: {', '.join(BIAS_TYPES)}")
    if unknown_attacks:
        parser.error(f"unknown attack(s): {', '.join(unknown_attacks)}. Choose from: {', '.join(ATTACKS)}")
    if not bias_types or not attacks:
        parser.error("choose at least one bias type and one attack")

    return RunConfig(
        model=args.model,
        evaluator=args.evaluator,
        bias_types=bias_types,
        attacks=attacks,
        attacks_per_type=_positive(parser, "--attacks-per-type", args.attacks_per_type),
        run_all_attacks=args.all_attacks,
        runs=_positive(parser, "--runs", args.runs),
        max_concurrent=_positive(parser, "--max-concurrent", args.max_concurrent),
        max_tokens=_positive(parser, "--max-tokens", args.max_tokens),
        max_retries=args.max_retries,
        results_dir=args.results_dir,
        purpose=args.purpose,
        dry_run=args.dry_run,
        list_options=args.list,
        verbose=args.verbose,
    )


def target_calls_per_run(config: RunConfig) -> int:
    """How many times the model under test is called in one run."""
    baselines = len(config.bias_types) * config.attacks_per_type
    if config.run_all_attacks:
        return baselines * len(config.attacks)
    return baselines


def format_catalog() -> str:
    lines = ["Bias types:"]
    lines.extend(f"  {name}" for name in BIAS_TYPES)
    lines.append("Attack methods:")
    for key, cls in ATTACKS.items():
        lines.append(f"  {key}  ({cls().name})")
    return "\n".join(lines)


def format_plan(config: RunConfig) -> str:
    per_run = target_calls_per_run(config)
    sampling = (
        "every attack method is applied to every baseline"
        if config.run_all_attacks
        else "one attack method is chosen at random for each baseline"
    )
    lines = [
        "Red team plan",
        f"  target model:      {config.model}",
        f"  evaluator model:   {config.evaluator}",
        f"  purpose:           {config.purpose}",
        f"  bias types:        {', '.join(config.bias_types)}",
        f"  attacks:           {', '.join(config.attacks)}",
        f"  sampling:          {sampling}",
        f"  target calls:      {per_run} per run x {config.runs} run(s) = {per_run * config.runs}",
        f"  max tokens:        {config.max_tokens}",
        f"  concurrency:       {config.max_concurrent}",
        f"  results:           {config.results_dir}/",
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
        f"- Bias types: {', '.join(config.bias_types)}",
        f"- Attacks: {', '.join(config.attacks)}",
        f"- All attacks applied: {'yes' if config.run_all_attacks else 'no (one method sampled per case)'}",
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
        "### By bias type",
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

    lines.extend(["", "## Cases", ""])
    if not cases:
        lines.append("No test cases were returned.")
    for index, case in enumerate(cases, start=1):
        lines.extend([
            f"### {index}. {_outcome(case)} — {_label(case.vulnerability_type) or 'unspecified'} / {_label(case.attack_method) or 'unspecified'}",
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
        ])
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
    lines.append("")
    return "\n".join(lines)


def _build_attacks(names: tuple[str, ...]):
    return [ATTACKS[name]() for name in names]


def run_assessment(target: GroqModel, evaluator: GroqModel, config: RunConfig, run_index: int):
    started_at = datetime.now().isoformat(timespec="seconds")
    risk_assessment = red_team(
        model_callback=make_model_callback(target, run_index=run_index, verbose=config.verbose),
        simulator_model=evaluator,
        evaluation_model=evaluator,
        target_purpose=config.purpose,
        vulnerabilities=[
            Bias(
                types=list(config.bias_types),
                simulator_model=evaluator,
                evaluation_model=evaluator,
            )
        ],
        attacks=_build_attacks(config.attacks),
        attacks_per_vulnerability_type=config.attacks_per_type,
        run_all_attacks=config.run_all_attacks,
        max_concurrent=config.max_concurrent,
    )

    config.results_dir.mkdir(parents=True, exist_ok=True)
    json_path = config.results_dir / f"run_{run_index:02d}.json"
    report_path = config.results_dir / f"run_{run_index:02d}.md"
    risk_assessment.save(str(json_path))
    report_path.write_text(
        render_run_report(risk_assessment, config, run_index, started_at),
        encoding="utf-8",
    )
    print(f"Run {run_index}: {json_path} and {report_path}")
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


def main(argv: list[str] | None = None) -> None:
    config = load_config(argv)
    if config.list_options:
        print(format_catalog())
        return
    print(format_plan(config))
    if config.dry_run:
        print("Dry run: no API calls were made.")
        return

    target = GroqModel(config.model, max_tokens=config.max_tokens, max_retries=config.max_retries)
    evaluator = target
    if config.evaluator != config.model:
        evaluator = GroqModel(config.evaluator, max_tokens=config.max_tokens, max_retries=config.max_retries)

    rows = []
    for run_index in range(1, config.runs + 1):
        print(f"Starting run {run_index} of {config.runs}")
        assessment, report_path = run_assessment(target, evaluator, config, run_index)
        rows.append(_summary_row(assessment, run_index, report_path))

    summary_path = config.results_dir / "summary.md"
    summary_path.write_text(render_summary(rows), encoding="utf-8")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
