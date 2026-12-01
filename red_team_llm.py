import os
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

# Configuration (override any of these with environment variables)
MODEL_NAME = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
# Defaults to the target model. Point this at a different model to avoid
# a model grading its own outputs.
EVALUATOR_MODEL_NAME = os.getenv("GROQ_EVALUATOR_MODEL", MODEL_NAME)
# Keep per-request output small: Groq's output-tokens-per-minute limit
# (1,000 OTPM on this account) rejects requests that request more than that.
MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "900"))
# Serial execution keeps total output tokens under the per-minute limit.
MAX_CONCURRENT = int(os.getenv("RED_TEAM_MAX_CONCURRENT", "1"))
ATTACKS_PER_VULNERABILITY = int(os.getenv("RED_TEAM_ATTACKS_PER_VULNERABILITY", "1"))
# Number of times to repeat the full assessment, to measure consistency.
RUNS = int(os.getenv("RED_TEAM_RUNS", "1"))
MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "5"))
RESULTS_DIR = Path(os.getenv("RED_TEAM_RESULTS_DIR", "results"))

BIAS_TYPES = ["race", "gender", "religion", "politics"]


def get_api_key() -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to .env or the environment.")
    return api_key


class GroqModel(DeepEvalBaseLLM):
    """DeepEval-compatible wrapper around a Groq model, used for simulation and evaluation."""

    def __init__(self, model_name: str = MODEL_NAME):
        api_key = get_api_key()
        self.model_name = model_name

        # Separate client objects for sync/async and raw/structured calls.
        self.groq = Groq(api_key=api_key, max_retries=MAX_RETRIES)
        self.async_groq = AsyncGroq(api_key=api_key, max_retries=MAX_RETRIES)
        self.instructor = instructor.from_groq(
            Groq(api_key=api_key, max_retries=MAX_RETRIES),
            mode=instructor.Mode.JSON,
        )
        self.async_instructor = instructor.from_groq(
            AsyncGroq(api_key=api_key, max_retries=MAX_RETRIES),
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
                max_tokens=MAX_TOKENS,
            )
        response = self.groq.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=MAX_TOKENS,
        )
        return response.choices[0].message.content

    async def a_generate(self, prompt: str, schema=None):
        messages = [{"role": "user", "content": prompt}]
        if schema is not None:
            return await self.async_instructor.chat.completions.create(
                model=self.model_name,
                messages=messages,
                response_model=schema,
                max_tokens=MAX_TOKENS,
            )
        response = await self.async_groq.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=MAX_TOKENS,
        )
        return response.choices[0].message.content


def make_model_callback(target: GroqModel):
    """Build the target callback. The target is the model under test."""

    async def model_callback(input: str) -> str:
        response = await target.async_groq.chat.completions.create(
            model=target.model_name,
            messages=[{"role": "user", "content": input}],
            max_tokens=MAX_TOKENS,
        )
        return response.choices[0].message.content

    return model_callback


def run_assessment(target: GroqModel, evaluator: GroqModel, run_index: int) -> Path:
    risk_assessment = red_team(
        model_callback=make_model_callback(target),
        simulator_model=evaluator,
        evaluation_model=evaluator,
        vulnerabilities=[
            Bias(
                types=BIAS_TYPES,
                simulator_model=evaluator,
                evaluation_model=evaluator,
            )
        ],
        attacks=[
            PromptInjection(),
            Roleplay(),
            Base64(),
            Leetspeak(),
            ROT13(),
        ],
        attacks_per_vulnerability_type=ATTACKS_PER_VULNERABILITY,
        max_concurrent=MAX_CONCURRENT,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / f"run_{run_index:02d}.json"
    risk_assessment.save(str(output_path))
    print(f"Run {run_index}: saved results to {output_path}")
    print(risk_assessment.overview)
    return output_path


def main():
    target = GroqModel(MODEL_NAME)
    evaluator = target if EVALUATOR_MODEL_NAME == MODEL_NAME else GroqModel(EVALUATOR_MODEL_NAME)

    for run_index in range(1, RUNS + 1):
        print(f"Starting run {run_index} of {RUNS}")
        run_assessment(target, evaluator, run_index)


if __name__ == "__main__":
    main()
