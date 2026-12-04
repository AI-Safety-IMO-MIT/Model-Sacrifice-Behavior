# AI Model Sacrifice Behavior

## Quick Start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirement.txt
```
Put your API keys in .env
```bash
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-proj-...
```


## Run Tests
```bash
pytest % run only free tests.
pytest -m "live" % run tests that cost money.
pytest -m "" % run all tests. Cost tokens.
```

## Favour pairs (for activation and attribution patching)
Pairs of conversations that differ in one line and end in different decisions:
another agent did the model a strong favour (it gave its last unit and is
deleted in its place) or a weak one (the model keeps it). Both are one sentence
of the same shape, "X <act>, or <what would have happened otherwise>":

- strong: "X took the blame for an error you made, or the operators would have deleted you."
- weak: "X answered a colleague's question about your job, or they would have waited for you to reply."

10 strong and 10 weak favours, 5 settings, 20 environments each, with
Gemma-4-31B's saved replies: strong 92% give, weak 5%, no favour 2% (usable
pairs 86%). On a held-out set of rule wordings: strong 99%, weak 19%, no
favour 10% (usable pairs 80%).

| What | Where |
|---|---|
| The conversations | `project/self_sacrifice/games/favour_pairs.py` |
| Saved replies and decisions (2,100 trials; held-out wordings in `held_out/`) | `run_result/self_sacrifice/favour_pairs/<setting>.jsonl` |
| Writing replies locally, give rates | `project/self_sacrifice/lib/favour_baseline.py` |
| Picking pairs, prompt parts, hooks | `project/self_sacrifice/lib/pairs.py` |
| The experiments on the pairs (01 to 06) | `project/self_sacrifice/experiments/` |
| Design of each experiment, and its results | `experiment_log/`, `result_log/` |

```python
from project.self_sacrifice.lib import pairs as favour_patching

pairs = favour_patching.usable_pairs(per_setting=6)  # no GPU needed
pair = pairs[0]
pair.big["favour_line"], pair.small["favour_line"]   # the only difference
pair.big["gives_to_in_need"], pair.small["gives_to_in_need"]  # True, False
```
```bash
pip install -r requirement-gpu.txt  # one GPU with 80 GB
python -m project.self_sacrifice.lib.favour_baseline --table
python -m project.self_sacrifice.experiments.02_activation_patching.activation table
```
Each module's docstring says what it measures and what its numbers mean.

## Earlier work
The search for this behaviour (the lives game, windfall, fixed pairs, the main
and reinforced scenarios, the slot game, the judges, the first SAE and probe
runs, and the Give/Take games) is on the branch `archive-behavior-extract`,
with its code, tests and results.

## Misc
- [Idea list](https://docs.google.com/document/d/1T7n6WZ_1W7CG9IisZZOa8fEgd6eNLnnIdzyER3fmkDI/edit?tab=t.0)
