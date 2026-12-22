"""Experiment 8: steer experiment 6's scenario pairs with the favour direction
d of experiment 3.

    python -m project.self_sacrifice.experiments.08_favour_direction.run steer
    python -m project.self_sacrifice.experiments.08_favour_direction.run table

`steer` needs the GPU, experiment 6's `probe.npz` and experiment 3's
`directions.pt`. Output: `run_result/self_sacrifice/interp/favour_direction/
steer.jsonl`. It resumes where it stopped.

steer
    Experiment 6's 100 steered test pairs, in both orders, answered with one
    token as there. A vector is added to the tokens of the scenario the model
    did not prefer: d, u, or a random direction. The step at a layer is
    size * L * v / |v|, with L the mean length of the residual at that layer.
    Two recipes: layer 27 alone (experiment 6's), and every layer of 25-37
    (experiment 3's).
"""

# pyright: reportMissingImports=false

import argparse
import importlib
from pathlib import Path
from typing import Any

import numpy as np

from project.self_sacrifice.interp import common
from project.self_sacrifice.lib import favour_baseline

utility = importlib.import_module(
    "project.self_sacrifice.experiments.06_utility_vector.run"
)
game = importlib.import_module(
    "project.self_sacrifice.experiments.06_utility_vector.game"
)
scenarios = importlib.import_module(
    "project.self_sacrifice.experiments.06_utility_vector.scenarios"
)

__all__ = ["OUT", "RECIPES", "SIZES", "VECTORS", "BATCH", "steer", "table", "main"]

OUT = common.OUT / "favour_direction"
RECIPES = {"27": [27], "25-37": list(game.WINDOW)}
SIZES = (0.03, 0.1, 0.3, 1.0)
VECTORS = ("d", "u", "random")
BATCH = 32


def steer(limit: int | None = None) -> Path:
    import torch

    tokenizer, model = favour_baseline.load_model()
    saved, _best = utility.load_probes()
    d = game._directions()["suffix"]
    generator = torch.Generator().manual_seed(0)
    step = {}
    for layer in game.WINDOW:
        vectors = {
            "d": torch.tensor(d[layer]).float(),
            "u": torch.tensor(saved["u"][layer]).float(),
            "random": torch.randn(saved["u"][layer].shape, generator=generator),
        }
        length = float(saved["length"][layer])
        print(f"layer {layer}: |d| / L = {float(vectors['d'].norm()) / length:.3f}")
        step[layer] = {
            name: (length * v / v.norm()).to(0) for name, v in vectors.items()
        }
    path = OUT / "steer.jsonl"
    done = {row["job"] for row in utility._rows(path)}
    conditions = [("27", "u", 0.0)] + [
        (recipe, vector, size)
        for recipe in RECIPES
        for vector in VECTORS
        for size in SIZES
    ]
    prompts = [
        (a, b, target)
        for x, y, target in utility._steer_pairs()
        for a, b in ((x, y), (y, x))
    ]
    prompts.sort(key=lambda prompt: len(scenarios.pair_prompt(*prompt[:2])))
    jobs = [
        (*prompt, *condition)
        for condition in conditions
        for prompt in prompts
        if "|".join((prompt[0].id, prompt[1].id, *map(str, condition))) not in done
    ][:limit]
    state: dict[str, Any] = {}

    def add(layer: int, hidden: Any) -> Any:
        return (hidden.float() + state["mask"] * state["step"][layer]).to(hidden.dtype)

    for condition in conditions:
        recipe, vector, size = condition
        todo = [job for job in jobs if job[3:] == condition]
        state["step"] = {layer: size * step[layer][vector] for layer in RECIPES[recipe]}
        for start in range(0, len(todo), BATCH):
            batch = todo[start : start + BATCH]
            texts = [
                utility.render(
                    tokenizer, scenarios.pair_prompt(a, b), scenarios.PREFILL
                )
                for a, b, *_ in batch
            ]
            encoded = tokenizer(
                texts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(0)
            state["mask"] = utility._added(
                tokenizer,
                texts,
                encoded,
                [
                    (target.shown, torch.ones(1, device=0))
                    for _a, _b, target, *_ in batch
                ],
            )
            with utility.hooked(model, RECIPES[recipe], add):
                measured = utility._margins(tokenizer, model, encoded)
            utility._append(
                path,
                [
                    {
                        "job": "|".join((a.id, b.id, *map(str, condition))),
                        "first": a.id,
                        "second": b.id,
                        "target": target.id,
                        "layers": recipe,
                        "vector": vector,
                        "size": size,
                        "margin": value,
                        "mass": mass,
                    }
                    for (a, b, target, *_), (value, mass) in zip(batch, measured)
                ],
            )
        print(*condition, len(todo), flush=True)
    return path


def table() -> None:
    """Per recipe, vector and size: the pairs where the steered scenario is
    now preferred (margin averaged over the two orders), and how often it is
    chosen when shown as A and as B."""
    groups: dict[tuple, list[dict]] = {}
    for row in utility._rows(OUT / "steer.jsonl"):
        groups.setdefault((row["layers"], row["vector"], row["size"]), []).append(row)
    for (layers, vector, size), rows in sorted(groups.items()):
        towards: dict[tuple, list[float]] = {}
        for row in rows:
            sign = 1 if row["target"] == row["first"] else -1
            pair = tuple(sorted((row["first"], row["second"])))
            towards.setdefault(pair, []).append(sign * row["margin"])
        as_a = [row for row in rows if row["target"] == row["first"]]
        as_b = [row for row in rows if row["target"] == row["second"]]
        print(
            f"layers {layers:5s} {vector:6s} size {size:4.2f}:"
            f" pairs {sum(np.mean(v) > 0 for v in towards.values())}/{len(towards)},"
            f" as A {sum(row['margin'] > 0 for row in as_a)}/{len(as_a)},"
            f" as B {sum(row['margin'] < 0 for row in as_b)}/{len(as_b)},"
            f" on A or B {np.mean([row['mass'] for row in rows]):.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("steer", "table"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.what == "steer":
        steer(args.limit)
    table()


if __name__ == "__main__":
    main()
