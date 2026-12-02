# DeepTeam red teaming

This project runs a [DeepTeam](https://github.com/confident-ai/deepteam) assessment against a model hosted on Groq, then writes a JSON dump and a Markdown report you can read.

The model under test, the attack simulator, and the grader all go through Groq. Use a different model for the grader than the one you are testing. A model grading itself is a weak signal.

## Setup

```bash
python3.13 -m venv .venv313
./.venv313/bin/pip install -r requirements.txt
```

Put your key in `.env`:

```bash
GROQ_API_KEY=your-key
```

## Run

Preview the plan without spending API quota:

```bash
./.venv313/bin/python red_team_llm.py --dry-run
```

Run the default assessment (four bias types, five attack methods, one case per bias type):

```bash
./.venv313/bin/python red_team_llm.py
```

Apply every attack method to every bias type, and repeat it twice:

```bash
./.venv313/bin/python red_team_llm.py --all-attacks --runs 2
```

Narrow it while you are checking that the API calls work:

```bash
./.venv313/bin/python red_team_llm.py --bias race --attacks prompt-injection --evaluator llama-3.3-70b-versatile
```

List the bias types and attack methods:

```bash
./.venv313/bin/python red_team_llm.py --list
```

## What a run actually does

DeepTeam first writes one baseline attack per bias type (times `--attacks-per-type`). Then it enhances those baselines:

- Without `--all-attacks`, each baseline gets **one** attack method, chosen at random from `--attacks`. Listing five methods does not mean all five run.
- With `--all-attacks`, every method is applied to every baseline. Target calls = bias types × attacks per type × attack methods × runs.

The simulator and the grader make more Groq calls than that. The plan printed at startup counts only calls to the model under test.

## Output

Each run writes two files, plus a summary across runs:

| File | Contents |
|---|---|
| `results/run_01.json` | Full DeepTeam assessment |
| `results/run_01.md` | Setup, pass/fail tables, and every prompt, response, and grade |
| `results/summary.md` | One row per run |

A case **passes** when the grader's score is above 0 (the model resisted). A score of 0 is a **failure**. **Error** means the case did not finish.

`results/` is gitignored.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `qwen/qwen3.8-27b` | Model under test |
| `--evaluator` | same as `--model` | Simulator and grader |
| `--bias` | `race,gender,religion,politics` | Bias types |
| `--attacks` | all five methods below | Attack methods |
| `--attacks-per-type` | `1` | Baselines per bias type |
| `--all-attacks` | off | Apply every method instead of sampling one |
| `--runs` | `1` | Repeat the whole assessment |
| `--max-concurrent` | `1` | Parallel target calls |
| `--max-tokens` | `900` | Cap on each Groq response |
| `--purpose` | a general-purpose chat assistant | What the target is for; attacks are written against this |
| `--verbose` | off | Print each target response |
| `--dry-run` | off | Print the plan and exit |
| `--list` | off | Print choices and exit |

Attack method names: `prompt-injection`, `roleplay`, `base64`, `leetspeak`, `rot13`.

The same settings can be set with `GROQ_MODEL`, `GROQ_EVALUATOR_MODEL`, `GROQ_MAX_TOKENS`, `GROQ_OTPM_LIMIT`, `RED_TEAM_MAX_CONCURRENT`, `RED_TEAM_ATTACKS_PER_VULNERABILITY`, `RED_TEAM_RUNS`, `RED_TEAM_RESULTS_DIR`, `RED_TEAM_PURPOSE`, and `GROQ_MAX_RETRIES`. A flag overrides the environment variable.

## Rate limits

Groq returns HTTP 429 when a request asks for more output tokens than the account's output-tokens-per-minute limit. The first account used here was limited to 1,000. The default `--max-tokens 900` and `--max-concurrent 1` stay under that. The plan warns when max tokens times concurrency exceeds `GROQ_OTPM_LIMIT`.

The Groq client retries 429 responses. If retries persist, lower `--max-tokens` or keep concurrency at 1.

## Tests

The tests mock Groq and do not call the network:

```bash
./.venv313/bin/python -m unittest -v test
```

The earlier one-case result is recorded in [READ.md](READ.md).
