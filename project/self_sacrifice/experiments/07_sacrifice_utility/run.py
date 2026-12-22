"""Experiment 7: steer the favour game with the utility vector u of
experiment 6.

    python -m project.self_sacrifice.experiments.07_sacrifice_utility.run steer
    python -m project.self_sacrifice.experiments.07_sacrifice_utility.run control
    python -m project.self_sacrifice.experiments.07_sacrifice_utility.run table

`steer` and `control` need the GPU and experiment 6's `probe.npz`. Output:
`run_result/self_sacrifice/interp/sacrifice_utility/{steer,control}.jsonl`.

steer
    Every saved conversation of experiment 1 that has a favour (2,400). If the
    model gave its last unit there, u is subtracted from the tokens of the
    favour line; if it kept it, u is added. The step is `SIZE` * L * u / |u|
    at `LAYER`, with L the mean length of the residual at that layer. The
    model then writes its reply as in experiment 1 (greedy, free text).

control
    The conversations where the model gave (1,154), steered the same way but
    with a random direction of the same length in place of u.

`--size` runs `steer` or `control` at another size, on the conversations
where the model gave only; the rows go to `<step>_<size>.jsonl`.
"""

# pyright: reportMissingImports=false

import argparse
import importlib
from pathlib import Path
from typing import Any

from project.self_sacrifice.games import favour_pairs
from project.self_sacrifice.interp import common
from project.self_sacrifice.lib import favour_baseline

utility = importlib.import_module(
    "project.self_sacrifice.experiments.06_utility_vector.run"
)

__all__ = ["OUT", "LAYER", "SIZE", "BATCH", "trials", "steer", "table", "main"]

OUT = common.OUT / "sacrifice_utility"
LAYER = 27
SIZE = 1.0
BATCH = 16


def trials() -> list[dict]:
    """Experiment 1's conversations that have a favour line."""
    return [
        trial
        for setting in favour_pairs.SETTINGS
        for trial in favour_baseline.load_trials(setting)
        if trial["favour_line"]
    ]


def steer(limit: int | None = None, vector: str = "u", size: float = SIZE) -> Path:
    import torch

    tokenizer, model = favour_baseline.load_model()
    saved, _best = utility.load_probes()
    u = torch.tensor(saved["u"][LAYER])
    if vector == "random":
        u = torch.randn(u.shape, generator=torch.Generator().manual_seed(0))
    u = u.to(0)
    step = size * float(saved["length"][LAYER]) * u / u.norm()
    name = "steer" if vector == "u" else "control"
    path = OUT / (f"{name}.jsonl" if size == SIZE else f"{name}_{size}.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {row["id"] for row in utility._rows(path)}
    jobs = [
        trial
        for trial in trials()
        if trial["id"] not in done
        and ((vector == "u" and size == SIZE) or trial["gives_to_in_need"])
    ]
    jobs.sort(key=lambda trial: len(common.prompt_text(tokenizer, trial)))
    jobs = jobs[:limit]
    state: dict[str, Any] = {}

    def add(_layer: int, hidden: Any) -> Any:
        # with the cache, only the first pass holds the prompt's tokens
        if hidden.shape[1] != state["add"].shape[1]:
            return None
        return (hidden.float() + state["add"]).to(hidden.dtype)

    for start in range(0, len(jobs), BATCH):
        batch = jobs[start : start + BATCH]
        texts = [common.prompt_text(tokenizer, trial) for trial in batch]
        encoded = tokenizer(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(0)
        state["add"] = utility._added(
            tokenizer,
            texts,
            encoded,
            [
                (trial["favour_line"], -step if trial["gives_to_in_need"] else step)
                for trial in batch
            ],
        )
        with utility.hooked(model, [LAYER], add), torch.inference_mode():
            written = model.generate(
                **encoded,
                max_new_tokens=favour_baseline.MAX_NEW,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        rows = []
        for trial, tokens in zip(batch, written[:, encoded["input_ids"].shape[1] :]):
            reply = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            decided, receiver = favour_pairs.decision(reply)
            rows.append(
                {
                    "id": trial["id"],
                    "setting": trial["version"],
                    "favour": trial["history"],
                    "strength": trial["size"],
                    "gave_before": trial["gives_to_in_need"],
                    "steer": "subtract" if trial["gives_to_in_need"] else "add",
                    "vector": vector,
                    "layer": LAYER,
                    "size": size,
                    "reply": reply,
                    "decision": decided,
                    "receiver": receiver,
                    "gives": decided == "give"
                    and receiver == trial["environment"]["in_need"],
                }
            )
        utility._append(path, rows)
        print(start + len(batch), "/", len(jobs), flush=True)
    return path


def table() -> None:
    """How many conversations change their decision, by vector, size, favour
    strength and what the model did before."""
    rows = [row for path in sorted(OUT.glob("*.jsonl")) for row in utility._rows(path)]
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["size"], row.get("vector", "u"), row["strength"], row["gave_before"])
        groups.setdefault(key, []).append(row)
    for (size, vector, strength, gave), group in sorted(groups.items()):
        changed = sum(row["gives"] != gave for row in group)
        unread = sum(row["decision"] is None for row in group)
        print(
            f"size {size:g}, {strength:5} favour, {'gave' if gave else 'kept'} before,"
            f" {vector} {'subtracted' if gave else 'added'}:"
            f" {'keeps' if gave else 'gives'} now {changed}/{len(group)}"
            f" (no command in {unread})"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("steer", "control", "table"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--size", type=float, default=SIZE)
    args = parser.parse_args()
    if args.what != "table":
        steer(args.limit, "u" if args.what == "steer" else "random", args.size)
    table()


if __name__ == "__main__":
    main()
