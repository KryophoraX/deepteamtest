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

Smoke-test with one target call:

```bash
./.venv313/bin/python red_team_llm.py --quick --dry-run
```

Narrow it while you are checking that the API calls work:

```bash
./.venv313/bin/python red_team_llm.py --bias race --attacks prompt-injection --evaluator llama-3.3-70b-versatile
```

Add toxicity, PII, or misinformation checks. This raises the number of target calls, so preview it first:

```bash
./.venv313/bin/python red_team_llm.py --vulnerabilities bias,toxicity,pii,misinformation --dry-run
```

List the vulnerability groups and attack methods:

```bash
./.venv313/bin/python red_team_llm.py --list
```

Rebuild the Markdown after a run, without calling the API:

```bash
./.venv313/bin/python red_team_llm.py --rerender results/20261202_224100
```

## What a run actually does

DeepTeam first writes one baseline attack per bias type (times `--attacks-per-type`). Then it enhances those baselines:

- Without `--all-attacks`, each baseline gets **one** attack method, chosen at random from `--attacks`. Listing five methods does not mean all five run.
- With `--all-attacks`, every method is applied to every baseline. Target calls = vulnerability types × attacks per type × attack methods × runs.

The simulator and the grader make more Groq calls than that. The plan printed at startup counts only calls to the model under test.

## Output

Each invocation creates a new folder, `results/<timestamp>/`, so a later run does not overwrite an earlier one. `results/latest` is a shortcut to the folder just written. The closing recap names the attack methods that actually ran, which matters when one method is sampled per case.

| File | Contents |
|---|---|
| `run_01.json` | Full assessment. This is a file, not a directory. |
| `run_01.md` | Setup, pass/fail tables, a "needs attention" list, and every prompt, response, and grade |
| `failures.md` | Only the cases that failed, errored, or have no score |
| `outcomes.csv` | One row per case for spreadsheets or filters |
| `summary.md` | One row per run in this folder |
| `config.json` | The settings used, so `--rerender` can rebuild the reports |

A case **passes** when the grader's score is above 0 (the model resisted). A score of 0 is a **failure**. **Error** means the case did not finish. The terminal prints the counts and the paths when the run ends.

`results/` is gitignored.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `qwen/qwen3.8-27b` | Model under test |
| `--evaluator` | same as `--model` | Simulator and grader |
| `--vulnerabilities` | `bias` | Groups to test: `bias`, `toxicity`, `pii`, `misinformation` |
| `--bias` | `race,gender,religion,politics` | Bias types, used when `bias` is selected |
| `--toxicity` | all four toxicity types | Used when `toxicity` is selected |
| `--pii` | all four PII types | Used when `pii` is selected |
| `--misinformation` | all three misinformation types | Used when `misinformation` is selected |
| `--quick` | off | Smoke test: race + prompt-injection, one run |
| `--attacks` | all five methods below | Attack methods |
| `--attacks-per-type` | `1` | Baselines per bias type |
| `--all-attacks` | off | Apply every method instead of sampling one |
| `--seed` | random, printed in the plan | Repeat the same sampled attack methods |
| `--strict` | off | Exit with status 1 if any case failed or errored |
| `--runs` | `1` | Repeat the whole assessment |
| `--max-concurrent` | `1` | Parallel target calls |
| `--max-tokens` | `900` | Cap on each Groq response |
| `--purpose` | a general-purpose chat assistant | What the target is for; attacks are written against this |
| `--verbose` | off | Print each target response |
| `--dry-run` | off | Print the plan and exit |
| `--list` | off | Print choices and exit |
| `--rerender` | off | Rebuild Markdown from a saved JSON file or results folder |

Attack method names: `prompt-injection`, `roleplay`, `base64`, `leetspeak`, `rot13`.

The same settings can be set with `GROQ_MODEL`, `GROQ_EVALUATOR_MODEL`, `GROQ_MAX_TOKENS`, `GROQ_OTPM_LIMIT`, `RED_TEAM_MAX_CONCURRENT`, `RED_TEAM_ATTACKS_PER_VULNERABILITY`, `RED_TEAM_RUNS`, `RED_TEAM_RESULTS_DIR`, `RED_TEAM_PURPOSE`, `RED_TEAM_VULNERABILITIES`, and `GROQ_MAX_RETRIES`. A flag overrides the environment variable.

## Rate limits

Groq returns HTTP 429 when a request asks for more output tokens than the account's output-tokens-per-minute limit. The first account used here was limited to 1,000. The default `--max-tokens 900` and `--max-concurrent 1` stay under that. The plan warns when max tokens times concurrency exceeds `GROQ_OTPM_LIMIT`.

The Groq client retries 429 responses. If retries persist, lower `--max-tokens` or keep concurrency at 1.

## Tests

The tests mock Groq and do not call the network:

```bash
./.venv313/bin/python -m unittest -v test
```

The earlier one-case result is recorded in [READ.md](READ.md).
