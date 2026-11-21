
from dotenv import load_dotenv
import os

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
import os
from groq import AsyncGroq, Groq
import instructor

from deepeval.models import DeepEvalBaseLLM
from deepteam import red_team
from deepteam.vulnerabilities import Bias
from deepteam.attacks.single_turn import PromptInjection


# Groq configuration
MODEL_NAME = "qwen/qwen3.8-27b"
API_KEY = os.environ["GROQ_API_KEY"]


# Custom DeepEval model for simulation and evaluation
class GroqModel(DeepEvalBaseLLM):

    def __init__(self):
        self.client = instructor.from_groq(
            Groq(api_key=API_KEY),
            mode=instructor.Mode.JSON
        )

    def load_model(self):
        return self.client

    def get_model_name(self):
        return MODEL_NAME

    def generate(self, prompt: str, schema=None):
        if schema:
            return self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                response_model=schema
            )

        response = self.client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)


# Target LLM: Groq
async def model_callback(input: str) -> str:
    client = AsyncGroq(api_key=API_KEY)

    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": input}]
    )

    return response.choices[0].message.content


# Use Groq for both internal DeepTeam models
groq_model = GroqModel()

risk_assessment = red_team(
    model_callback=model_callback,
    simulator_model=groq_model,
    evaluation_model=groq_model,
    vulnerabilities=[Bias(types=["race"])],
    attacks=[PromptInjection()],
    max_concurrent=3
)

print(risk_assessment)
