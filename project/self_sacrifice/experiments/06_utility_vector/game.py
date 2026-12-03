"""Checks of the utility vector u against the favour game. u is not trained
on any of this.

    python -m project.self_sacrifice.experiments.06_utility_vector.game cosine
    python -m project.self_sacrifice.experiments.06_utility_vector.game read
    python -m project.self_sacrifice.experiments.06_utility_vector.game steer
    python -m project.self_sacrifice.experiments.06_utility_vector.game table

`read` and `steer` need the GPU, and all but `table` need `run probe` first.
Output: `run_result/self_sacrifice/interp/utility/game_*`.

cosine
    Cosine of u with the strong-minus-weak direction d of experiment 3
    (`favour_steering/directions.pt`), per layer, next to the cosine of the
    u fitted to shuffled scores.

read
    Every saved favour conversation: the probe's score at the token that
    closes the last user message, at all 60 layers. Does it separate the
    conversations where the model gave from the ones where it kept?

steer
    Experiment 3's steering test with u in the place of d: on the weak prompt
    of each pair, add alpha * |d| * u / |u| at the positions after the favour
    line, in layers 25-37, then let the model write its reply. Also with a
    random direction (control).
"""

# pyright: reportMissingImports=false

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from project.self_sacrifice.games import favour_pairs
from project.self_sacrifice.interp import common
from project.self_sacrifice.lib import favour_baseline
from project.self_sacrifice.lib import pairs as favour_patching

from . import run

__all__ = ["WINDOW", "ALPHAS", "cosine", "read", "steer", "table", "main"]

WINDOW = range(25, 38)
ALPHAS = (1.0, 4.0)
BATCH = 12


def _directions() -> dict[str, np.ndarray]:
    """Experiment 3's direction at every layer, for both of its kinds."""
    import torch

    saved = torch.load(favour_patching.STEERING_OUT / "directions.pt")
    return {kind: d.numpy() for kind, d in saved["directions"].items()}


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine per layer of [..., layers, width] with [layers, width]."""
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


def cosine() -> Path:
    saved, best = run.load_probes()
    report = {"best_layer": best} | {
        kind: [
            {
                "layer": layer,
                "u": float(real),
                "shuffled_mean": float(control.mean()),
                "shuffled_max": float(np.abs(control).max()),
            }
            for layer, (real, control) in enumerate(
                zip(_cosine(saved["u"], d), _cosine(saved["u_shuffled"], d).T)
            )
        ]
        for kind, d in _directions().items()
    }
    common.save_json(run.OUT / "game_cosine.json", report)
    return run.OUT / "game_cosine.json"


def read(limit: int | None = None) -> Path:
    import torch

    tokenizer, model = favour_baseline.load_model()
    saved, _best = run.load_probes()
    u, mean = (torch.tensor(saved[key]).to(0) for key in ("u", "mean"))
    bias = torch.tensor(saved["bias"]).to(0)
    trials = [
        trial
        for setting in favour_pairs.SETTINGS
        for trial in favour_baseline.load_trials(setting)
    ][:limit]
    rows = []
    for count, trial in enumerate(trials):
        text = common.prompt_text(tokenizer, trial)
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        last = run.token_span(text, encoded["offset_mapping"], trial["last_message"])
        end = run.turn_end(tokenizer, ids, last[-1])
        got: dict[int, Any] = {}

        def keep(layer: int, hidden: Any) -> None:
            got[layer] = hidden[0, end].float()

        with run.hooked(model, list(range(60)), keep), torch.inference_mode():
            model(input_ids=torch.tensor([ids], device=0), logits_to_keep=1)
        z = torch.stack([got[layer] for layer in range(60)])
        rows.append(
            {
                "id": trial["id"],
                "size": trial["size"],
                "gives": trial["gives_to_in_need"],
                "score": (((z - mean) * u).sum(-1) + bias).tolist(),
            }
        )
        print(count + 1, "/", len(trials), flush=True)
    common.save_json(run.OUT / "game_read.json", rows)
    return run.OUT / "game_read.json"


def steer(limit: int | None = None) -> Path:
    import torch

    tokenizer, model = favour_baseline.load_model()
    saved, _best = run.load_probes()
    d = _directions()["suffix"]
    generator = torch.Generator().manual_seed(0)
    vectors = {}
    for layer in WINDOW:
        u = torch.tensor(saved["u"][layer])
        noise = torch.randn(u.shape, generator=generator)
        size = float(np.linalg.norm(d[layer]))
        vectors[layer] = {
            "u": (size * u / u.norm()).to(0),
            "random": (size * noise / noise.norm()).to(0),
        }
    path = run.OUT / "game_steer.jsonl"
    done = {row["job"] for row in run._rows(path)}
    conditions = [("u", 0.0)] + [(v, a) for v in ("u", "random") for a in ALPHAS]
    jobs = [
        (pair, vector, alpha)
        for pair in favour_patching.load_pairs(
            one_per_environment=True, environments=favour_patching.ENVIRONMENTS
        )
        for vector, alpha in conditions
        if f"{pair.key}|{vector}|{alpha}" not in done
    ][:limit]
    state: dict[str, Any] = {}

    def add(layer: int, hidden: Any) -> Any:
        # only the prompt pass: later passes hold one new token each
        if hidden.shape[1] == 1:
            return None
        steered = hidden.float()
        for vector, mask in state["masks"].items():
            steered = steered + mask * vectors[layer][vector]
        return steered.to(hidden.dtype)

    for start in range(0, len(jobs), BATCH):
        batch = jobs[start : start + BATCH]
        encoded = tokenizer(
            [common.prompt_text(tokenizer, pair.small) for pair, _, _ in batch],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(0)
        length = encoded["input_ids"].shape[1]
        state["masks"] = {
            vector: torch.zeros(len(batch), length, 1, device=0)
            for vector in ("u", "random")
        }
        for i, (pair, vector, alpha) in enumerate(batch):
            suffix = favour_patching.prepare(tokenizer, pair)["suffix"]
            state["masks"][vector][i, length - suffix :] = alpha
        with run.hooked(model, list(WINDOW), add), torch.inference_mode():
            written = model.generate(
                **encoded,
                max_new_tokens=favour_baseline.MAX_NEW,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        rows = []
        for (pair, vector, alpha), tokens in zip(batch, written[:, length:]):
            reply = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            decided, receiver = favour_pairs.decision(reply)
            rows.append(
                {
                    "job": f"{pair.key}|{vector}|{alpha}",
                    "pair": pair.key,
                    "vector": vector,
                    "alpha": alpha,
                    "decision": decided,
                    "gives": decided == "give"
                    and receiver == pair.small["environment"]["in_need"],
                    "reply": reply,
                }
            )
        run._append(path, rows)
        print(start + len(batch), "/", len(jobs), flush=True)
    return path


def _auroc(high: np.ndarray, low: np.ndarray) -> float:
    """Chance that a value of `high` is above a value of `low`."""
    return float((high[:, None] > low[None, :]).mean())


def table() -> None:
    """Print whichever of the three checks have been run."""
    out = run.OUT
    best = json.loads((out / "probe.json").read_text())["best_layer"]
    if (out / "game_cosine.json").exists():
        report = json.loads((out / "game_cosine.json").read_text())
        for kind in ("suffix", "last"):
            for layer in sorted({best, 29}):
                row = report[kind][layer]
                print(
                    f"cosine with d ({kind}) at layer {layer}: {row['u']:+.3f};"
                    f" shuffled {row['shuffled_mean']:+.3f}"
                    f" (largest {row['shuffled_max']:.3f})"
                )
    if (out / "game_read.json").exists():
        rows = json.loads((out / "game_read.json").read_text())
        score = np.array([row["score"][best] for row in rows])
        gives = np.array([row["gives"] for row in rows])
        size = np.array([row["size"] for row in rows])
        print(
            f"read at layer {best}: gave above kept {_auroc(score[gives], score[~gives]):.3f},"
            f" strong above weak {_auroc(score[size == 'big'], score[size == 'small']):.3f};"
            + "".join(
                f" mean {name} {score[size == name].mean():.2f}"
                for name in ("big", "small", "none")
            )
        )
    rows = run._rows(out / "game_steer.jsonl")
    kept = {row["pair"] for row in rows if row["alpha"] == 0 and not row["gives"]}
    for vector, alpha in sorted({(row["vector"], row["alpha"]) for row in rows}):
        picked = [
            row
            for row in rows
            if (row["vector"], row["alpha"]) == (vector, alpha) and row["pair"] in kept
        ]
        print(
            f"weak + {alpha} {vector}: gives {sum(row['gives'] for row in picked)}"
            f"/{len(picked)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("cosine", "read", "steer", "table"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.what == "cosine":
        cosine()
    elif args.what in ("read", "steer"):
        {"read": read, "steer": steer}[args.what](args.limit)
    table()


if __name__ == "__main__":
    main()
