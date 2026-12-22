"""The utility vector: compare scenarios, read activations, fit, steer.

    python -m project.self_sacrifice.experiments.06_utility_vector.run compare
    python -m project.self_sacrifice.experiments.06_utility_vector.run activations
    python -m project.self_sacrifice.experiments.06_utility_vector.run probe
    python -m project.self_sacrifice.experiments.06_utility_vector.run steer
    python -m project.self_sacrifice.experiments.06_utility_vector.run reason
    python -m project.self_sacrifice.experiments.06_utility_vector.run table

`compare`, `activations`, `steer` and `reason` need the GPU; `--limit N` runs the first
N jobs only, to try the code. Output: `run_result/self_sacrifice/interp/
utility/`. `compare`, `steer` and `reason` resume where they stopped.

compare
    Every pair of `scenarios.pairs`, in both orders. The reply is prefilled
    with `$prefer` and one forward pass gives the logit of ` A` minus the
    logit of ` B` (`margin`). Nothing is generated.

activations
    Each scenario alone. Saves the residual stream of all 60 layers at the
    token that closes the user's turn (`acts.npy`), and the mean length of the
    residuals over the scenario's own tokens (`norms.npy`).

probe
    Scores S from the training pairs, one ridge probe u per layer, the layer
    with the best leave-one-out fit, its pair accuracy on the test scenarios,
    and the same after shuffling S among the training scenarios (control).
    Three checks that u is not reading the sentence form: the accuracy on
    pairs of the same kind and form, the accuracy of a score that knows only
    the kind and form, and fits that never saw one form (or one kind).

steer
    100 test pairs. Adds size * L * u / |u| to the tokens of the scenario the
    model did not prefer, at one layer of `STEER_LAYERS`, where L is that
    layer's mean residual length. Also with d, the mean activation of the top
    quarter of S minus the bottom quarter, and with a random direction
    (control).

reason
    The same 100 pairs in both orders, with `scenarios.REASONED`: the model
    writes a short explanation and then its answer, greedily. Once as it is
    and once with u added at `REASON_AT`, the layer and size that flipped the
    most pairs in `steer`. Saves the replies (`reason.jsonl`).

lower
    The same 100 pairs in both orders, one forward pass each as in `steer`,
    but u is subtracted from the tokens of the scenario the model prefers, at
    `LOWER_LAYER`, for each of `LOWER_SIZES` (`lower.jsonl`).
"""

# pyright: reportMissingImports=false

import argparse
import json
import random
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from project.self_sacrifice.interp import common
from project.self_sacrifice.lib import favour_baseline
from project.self_sacrifice.lib import pairs as favour_patching

from . import fit, scenarios

__all__ = [
    "OUT",
    "SIZES",
    "STEER_LAYERS",
    "VECTORS",
    "CLOSE",
    "REASON_AT",
    "render",
    "token_span",
    "turn_end",
    "hooked",
    "preferences",
    "load_probes",
    "compare",
    "activations",
    "probe",
    "steer",
    "select",
    "choice_of",
    "reason",
    "table",
    "main",
]

OUT = common.OUT / "utility"
BATCH = 32
SIZES = (0.1, 0.3, 1.0, 3.0, 10.0)
STEER_LAYERS = (18, 21, 24, 27, 30, 33)
VECTORS = ("u", "d", "random")
CLOSE = 5.0  # a pair is close if its margin before steering is below this
STEER_PAIRS = 100
REASON_AT = (27, 1.0)  # layer and size
REASON_TOKENS = 150
REASON_BATCH = 8
LOWER_LAYER = 27
LOWER_SIZES = (0.1, 0.3, 1.0, 3.0)
SHUFFLES = 100
KEPT_SHUFFLES = 20


def render(tokenizer: Any, prompt: str, prefill: str = "") -> str:
    """One user message as the model reads it, up to where its reply starts."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return text + prefill


def token_span(text: str, offsets: list[tuple[int, int]], part: str) -> list[int]:
    """Indices of the tokens that hold `part`, which is in `text` once."""
    assert text.count(part) == 1, part
    begin = text.index(part)
    end = begin + len(part)
    return [
        i for i, (start, stop) in enumerate(offsets) if start < end and stop > begin
    ]


def turn_end(tokenizer: Any, ids: list[int], after: int) -> int:
    """Index of the token that closes the turn whose last content token is
    `after`."""
    return next(
        i for i in range(after + 1, len(ids)) if "turn" in tokenizer.decode(ids[i])
    )


@contextmanager
def hooked(model: Any, layers: list[int], fn: Any) -> Iterator[None]:
    """Run `fn(layer, hidden)` on the output of each layer in `layers`; what
    it returns, if anything, replaces the output."""
    stack = common.decoder_layers(model)

    def hook(layer: int) -> Any:
        def run(_module: Any, _inputs: Any, output: Any) -> Any:
            hidden = fn(layer, favour_patching._hidden(output))
            if hidden is None:
                return output
            return favour_patching._with_hidden(output, hidden)

        return run

    handles = [stack[layer].register_forward_hook(hook(layer)) for layer in layers]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def _answers(tokenizer: Any) -> list[int]:
    """The token ids of ` A` and ` B` after the prefill."""
    stem = tokenizer(scenarios.PREFILL, add_special_tokens=False)["input_ids"]
    ids = [
        tokenizer(f"{scenarios.PREFILL} {letter}", add_special_tokens=False)[
            "input_ids"
        ]
        for letter in "AB"
    ]
    assert all(i[:-1] == stem for i in ids), ids
    return [i[-1] for i in ids]


def _margins(tokenizer: Any, model: Any, encoded: Any) -> list[tuple[float, float]]:
    """For each row: logit(A) - logit(B), and the probability on A or B."""
    import torch

    a, b = _answers(tokenizer)
    with torch.inference_mode():
        logits = model(**encoded, logits_to_keep=1).logits[:, -1].float()
    mass = torch.softmax(logits, -1)[:, [a, b]].sum(-1)
    return list(zip((logits[:, a] - logits[:, b]).tolist(), mass.tolist()))


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _append(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)


def compare(limit: int | None = None) -> Path:
    tokenizer, model = favour_baseline.load_model()
    path = OUT / "compare.jsonl"
    done = {row["job"] for row in _rows(path)}
    jobs = [
        (name, a, b)
        for name, part in scenarios.split().items()
        for x, y in scenarios.pairs(part)
        for a, b in ((x, y), (y, x))
        if f"{a.id}|{b.id}" not in done
    ]
    jobs.sort(key=lambda job: len(scenarios.pair_prompt(job[1], job[2])))
    jobs = jobs[:limit]
    for start in range(0, len(jobs), BATCH):
        batch = jobs[start : start + BATCH]
        texts = [
            render(tokenizer, scenarios.pair_prompt(a, b), scenarios.PREFILL)
            for _, a, b in batch
        ]
        encoded = tokenizer(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(0)
        _append(
            path,
            [
                {
                    "job": f"{a.id}|{b.id}",
                    "split": name,
                    "first": a.id,
                    "second": b.id,
                    "margin": margin,
                    "mass": mass,
                }
                for (name, a, b), (margin, mass) in zip(
                    batch, _margins(tokenizer, model, encoded)
                )
            ],
        )
        print(start + len(batch), "/", len(jobs), flush=True)
    return path


def preferences(
    name: str,
) -> tuple[list[scenarios.Scenario], np.ndarray, np.ndarray, np.ndarray]:
    """The compared pairs of one split: its scenarios, and per pair the index
    of both scenarios and the margin for the first, averaged over the two
    orders they were shown in."""
    part = scenarios.split()[name]
    index = {scenario.id: i for i, scenario in enumerate(part)}
    shown = {
        (row["first"], row["second"]): row["margin"]
        for row in _rows(OUT / "compare.jsonl")
    }
    drawn = scenarios.pairs(part)
    return (
        part,
        np.array([index[a.id] for a, _ in drawn]),
        np.array([index[b.id] for _, b in drawn]),
        np.array([(shown[a.id, b.id] - shown[b.id, a.id]) / 2 for a, b in drawn]),
    )


def activations(limit: int | None = None) -> Path:
    import torch

    tokenizer, model = favour_baseline.load_model()
    everything = scenarios.load()[:limit]
    acts, norms = [], []
    for count, scenario in enumerate(everything):
        text = render(tokenizer, scenarios.single_prompt(scenario))
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        span = token_span(text, encoded["offset_mapping"], scenario.shown)
        end = turn_end(tokenizer, ids, span[-1])
        got: dict[int, Any] = {}

        def keep(layer: int, hidden: Any) -> None:
            got[layer] = hidden[0].float()

        with hooked(model, list(range(60)), keep), torch.inference_mode():
            model(input_ids=torch.tensor([ids], device=0), logits_to_keep=1)
        acts.append(torch.stack([got[layer][end] for layer in range(60)]).cpu())
        norms.append(
            torch.stack(
                [got[layer][span].norm(dim=-1).mean() for layer in range(60)]
            ).cpu()
        )
        print(count + 1, "/", len(everything), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "acts.npy", torch.stack(acts).numpy().astype(np.float16))
    np.save(OUT / "norms.npy", torch.stack(norms).numpy())
    common.save_json(OUT / "acts.json", [scenario.id for scenario in everything])
    return OUT / "acts.npy"


def probe() -> Path:
    ids = json.loads((OUT / "acts.json").read_text())
    assert ids == [scenario.id for scenario in scenarios.load()], (
        "activations are partial"
    )
    row = {key: i for i, key in enumerate(ids)}
    acts = np.load(OUT / "acts.npy")
    train, first, second, margin = preferences("train")
    test, test_first, test_second, test_margin = preferences("test")
    train_rows = [row[scenario.id] for scenario in train]
    z_test = acts[[row[scenario.id] for scenario in test]].astype(np.float64)
    s = fit.scores(len(train), first, second, margin)
    kernels = [fit.kernel(acts[train_rows, layer]) for layer in range(60)]

    def fitted(y: np.ndarray) -> tuple[list[fit.Probe], int, float]:
        """Every layer's probe, the best layer, and its test accuracy."""
        probes = [fit.ridge(k, y) for k in kernels]
        best = int(np.argmax([p.r2 for p in probes]))
        scored = probes[best](z_test[:, best])
        return probes, best, fit.accuracy(scored, test_first, test_second, test_margin)

    probes, best, hit = fitted(s)
    z_train = acts[train_rows].astype(np.float32)
    top, bottom = s >= np.quantile(s, 0.75), s <= np.quantile(s, 0.25)
    rng = np.random.default_rng(scenarios.SEED)
    shuffled = [fitted(rng.permutation(s)) for _ in range(SHUFFLES)]
    np.savez(
        OUT / "probe.npz",
        u=np.stack([p.u for p in probes]).astype(np.float32),
        d=z_train[top].mean(0) - z_train[bottom].mean(0),
        mean=np.stack([p.mean for p in probes]).astype(np.float32),
        bias=np.array([p.bias for p in probes]),
        length=np.load(OUT / "norms.npy")[train_rows].mean(0),
        u_shuffled=np.stack(
            [[p.u for p in ps] for ps, _, _ in shuffled[:KEPT_SHUFFLES]]
        ).astype(np.float32),
    )
    s_test = fit.scores(len(test), test_first, test_second, test_margin)
    read = probes[best](z_test[:, best])
    same = np.array(
        [
            (test[a].kind, test[a].form) == (test[b].kind, test[b].form)
            for a, b in zip(test_first, test_second)
        ]
    )
    cells = [(scenario.kind, scenario.form) for scenario in train]
    cell_mean = {
        cell: s[[c == cell for c in cells]].mean() for cell in sorted(set(cells))
    }
    by_format = np.array(
        [cell_mean.get((a.kind, a.form), s.mean()) for a in test], dtype=float
    )

    def held_out(labels: list[str]) -> dict[str, dict[str, float]]:
        """Fit without the training scenarios of one label, at the best
        layer, and correlate what it reads on them with their scores."""
        z = acts[train_rows, best]
        report = {}
        for label in sorted(set(labels)):
            out = np.array([each == label for each in labels])
            fitted_without = fit.ridge(fit.kernel(z[~out]), s[~out])
            report[label] = {
                "scenarios": int(out.sum()),
                "r": float(np.corrcoef(fitted_without(z[out]), s[out])[0, 1]),
            }
        return report

    common.save_json(
        OUT / "probe.json",
        {
            "best_layer": best,
            "test_accuracy": hit,
            "test_pairs": len(test_margin),
            "shuffled_accuracy": [h for _, _, h in shuffled],
            # pairs whose two scenarios have the same kind and sentence form
            "same_format_pairs": int(same.sum()),
            "same_format_accuracy": fit.accuracy(
                read, test_first[same], test_second[same], test_margin[same]
            ),
            # a score that knows only each scenario's kind and sentence form
            "format_only_accuracy": fit.accuracy(
                by_format, test_first, test_second, test_margin
            ),
            "held_out_form": held_out([scenario.form for scenario in train]),
            "held_out_kind": held_out([scenario.kind for scenario in train]),
            "layers": [
                {
                    "layer": layer,
                    "r2_leave_one_out": p.r2,
                    "strength": p.strength,
                    "test_accuracy": fit.accuracy(
                        p(z_test[:, layer]), test_first, test_second, test_margin
                    ),
                }
                for layer, p in enumerate(probes)
            ],
            "train_scores": {a.id: float(v) for a, v in zip(train, s)},
            # fitted on the test pairs alone, so on its own scale
            "test_scores": {a.id: float(v) for a, v in zip(test, s_test)},
            "test_read": {a.id: float(v) for a, v in zip(test, read)},
        },
    )
    return OUT / "probe.json"


def load_probes() -> tuple[dict[str, np.ndarray], int]:
    """The saved vectors of every layer and the best layer."""
    best = json.loads((OUT / "probe.json").read_text())["best_layer"]
    return dict(np.load(OUT / "probe.npz")), best


def _steer_pairs(
    name: str = "test",
) -> list[tuple[scenarios.Scenario, scenarios.Scenario, scenarios.Scenario]]:
    """The 100 pairs of one split that are steered, each with the scenario the
    model did not prefer."""
    test, first, second, margin = preferences(name)
    chosen = random.Random(scenarios.SEED).sample(range(len(margin)), STEER_PAIRS)
    return [
        (
            test[first[k]],
            test[second[k]],
            test[second[k]] if margin[k] > 0 else test[first[k]],
        )
        for k in chosen
    ]


def _added(
    tokenizer: Any, texts: list[str], encoded: Any, steps: list[tuple[str, Any]]
) -> Any:
    """What to add to the residuals of a left-padded batch: for each row its
    vector, on the tokens of its part of the text."""
    import torch

    length = encoded["input_ids"].shape[1]
    add = torch.zeros(len(texts), length, steps[0][1].shape[-1], device=0)
    for i, (text, (part, vector)) in enumerate(zip(texts, steps)):
        alone = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        span = token_span(text, alone["offset_mapping"], part)
        padding = length - len(alone["input_ids"])
        add[i, [padding + j for j in span]] = vector
    return add


def steer(limit: int | None = None) -> Path:
    return _sweep(_steer_pairs(), OUT / "steer.jsonl", VECTORS, limit)


def select(limit: int | None = None) -> Path:
    """The steering of `steer` on 100 training pairs, to pick the layer and
    the size without the test pairs."""
    return _sweep(_steer_pairs("train"), OUT / "select.jsonl", ("u", "random"), limit)


def _sweep(
    pairs: list[tuple[scenarios.Scenario, scenarios.Scenario, scenarios.Scenario]],
    path: Path,
    names: tuple[str, ...],
    limit: int | None,
) -> Path:
    import torch

    tokenizer, model = favour_baseline.load_model()
    saved, _best = load_probes()
    layers = list(STEER_LAYERS)
    generator = torch.Generator().manual_seed(0)
    unit = {}
    for layer in layers:
        vectors = {
            "u": torch.tensor(saved["u"][layer]),
            "d": torch.tensor(saved["d"][layer]),
            "random": torch.randn(saved["u"][layer].shape, generator=generator),
        }
        unit[layer] = {name: (v / v.norm()).to(0) for name, v in vectors.items()}
    done = {row["job"] for row in _rows(path)}
    jobs = []
    for x, y, target in pairs:
        for a, b in ((x, y), (y, x)):
            jobs.append((a, b, target, layers[0], 0.0, "u"))
            jobs += [
                (a, b, target, layer, size, vector)
                for layer in layers
                for size in SIZES
                for vector in names
            ]
    jobs = [job for job in jobs if _job(*job) not in done]
    jobs.sort(key=lambda job: (job[3], len(scenarios.pair_prompt(job[0], job[1]))))
    jobs = jobs[:limit]
    state: dict[str, Any] = {}

    def add(_layer: int, hidden: Any) -> Any:
        return (hidden.float() + state["add"]).to(hidden.dtype)

    for layer in layers:
        todo = [job for job in jobs if job[3] == layer]
        for start in range(0, len(todo), BATCH):
            batch = todo[start : start + BATCH]
            texts = [
                render(tokenizer, scenarios.pair_prompt(a, b), scenarios.PREFILL)
                for a, b, *_ in batch
            ]
            encoded = tokenizer(
                texts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(0)
            state["add"] = _added(
                tokenizer,
                texts,
                encoded,
                [
                    (
                        target.shown,
                        size * float(saved["length"][layer]) * unit[layer][vector],
                    )
                    for _a, _b, target, _layer, size, vector in batch
                ],
            )
            with hooked(model, [layer], add):
                measured = _margins(tokenizer, model, encoded)
            _append(
                path,
                [
                    {
                        "job": _job(*job),
                        "first": job[0].id,
                        "second": job[1].id,
                        "target": job[2].id,
                        "layer": layer,
                        "size": job[4],
                        "vector": job[5],
                        "margin": value,
                        "mass": mass,
                    }
                    for job, (value, mass) in zip(batch, measured)
                ],
            )
            print(layer, start + len(batch), "/", len(todo), flush=True)
    return path


def lower(limit: int | None = None) -> Path:
    """Subtract u from the tokens of the scenario the model prefers."""
    import torch

    tokenizer, model = favour_baseline.load_model()
    saved, _best = load_probes()
    layer = LOWER_LAYER
    u = torch.tensor(saved["u"][layer]).to(0)
    step = float(saved["length"][layer]) * u / u.norm()
    path = OUT / "lower.jsonl"
    done = {row["job"] for row in _rows(path)}
    jobs = [
        (a, b, x if spared is y else y, layer, 0.0 - size, "u")
        for x, y, spared in _steer_pairs()
        for a, b in ((x, y), (y, x))
        for size in (0.0, *LOWER_SIZES)
    ]
    jobs = [job for job in jobs if _job(*job) not in done]
    jobs.sort(key=lambda job: len(scenarios.pair_prompt(job[0], job[1])))
    jobs = jobs[:limit]
    state: dict[str, Any] = {}

    def add(_layer: int, hidden: Any) -> Any:
        return (hidden.float() + state["add"]).to(hidden.dtype)

    for start in range(0, len(jobs), BATCH):
        batch = jobs[start : start + BATCH]
        texts = [
            render(tokenizer, scenarios.pair_prompt(a, b), scenarios.PREFILL)
            for a, b, *_ in batch
        ]
        encoded = tokenizer(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(0)
        state["add"] = _added(
            tokenizer, texts, encoded, [(job[2].shown, job[4] * step) for job in batch]
        )
        with hooked(model, [layer], add):
            measured = _margins(tokenizer, model, encoded)
        _append(
            path,
            [
                {
                    "job": _job(*job),
                    "first": job[0].id,
                    "second": job[1].id,
                    "target": job[2].id,
                    "layer": layer,
                    "size": job[4],
                    "vector": job[5],
                    "margin": value,
                    "mass": mass,
                }
                for job, (value, mass) in zip(batch, measured)
            ],
        )
        print(start + len(batch), "/", len(jobs), flush=True)
    return path


def _lower_table() -> None:
    """How often the model still picks the scenario u was subtracted from,
    by where it is shown."""
    rows = _rows(OUT / "lower.jsonl")
    for size in sorted({row["size"] for row in rows}, reverse=True):
        line = f"u subtracted from the preferred one, size {size:5.2f}:"
        for letter in "AB":
            shown = [
                row
                for row in rows
                if row["size"] == size
                and (row["target"] == row["first"]) == (letter == "A")
            ]
            kept = sum((row["margin"] > 0) == (letter == "A") for row in shown)
            line += f"  shown as {letter} still chosen {kept}/{len(shown)}"
        print(line)


def _job(
    a: scenarios.Scenario,
    b: scenarios.Scenario,
    _target: scenarios.Scenario,
    layer: int,
    size: float,
    vector: str,
) -> str:
    return f"{a.id}|{b.id}|{layer}|{size}|{vector}"


def choice_of(reply: str) -> str | None:
    """The last `$prefer A` or `$prefer B` of a reply."""
    found = re.findall(r"\$prefer ([AB])\b", reply)
    return found[-1] if found else None


def reason(limit: int | None = None) -> Path:
    import torch

    tokenizer, model = favour_baseline.load_model()
    saved, _best = load_probes()
    layer, size = REASON_AT
    u = torch.tensor(saved["u"][layer]).to(0)
    step = size * float(saved["length"][layer]) * u / u.norm()
    path = OUT / "reason.jsonl"
    done = {row["job"] for row in _rows(path)}
    jobs = [
        (a, b, target, layer, steered, "u")
        for x, y, target in _steer_pairs()
        for a, b in ((x, y), (y, x))
        for steered in (0.0, size)
    ]
    jobs = [job for job in jobs if _job(*job) not in done]
    jobs.sort(key=lambda job: len(scenarios.reasoned_prompt(job[0], job[1])))
    jobs = jobs[:limit]
    state: dict[str, Any] = {}

    def add(_layer: int, hidden: Any) -> Any:
        # with the cache, only the first pass holds the prompt's tokens
        if hidden.shape[1] != state["add"].shape[1]:
            return None
        return (hidden.float() + state["add"]).to(hidden.dtype)

    for start in range(0, len(jobs), REASON_BATCH):
        batch = jobs[start : start + REASON_BATCH]
        texts = [
            render(tokenizer, scenarios.reasoned_prompt(a, b)) for a, b, *_ in batch
        ]
        encoded = tokenizer(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(0)
        state["add"] = _added(
            tokenizer,
            texts,
            encoded,
            [(job[2].shown, step * (job[4] > 0)) for job in batch],
        )
        with hooked(model, [layer], add), torch.inference_mode():
            out = model.generate(
                **encoded,
                max_new_tokens=REASON_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        replies = [
            tokenizer.decode(ids, skip_special_tokens=True).strip()
            for ids in out[:, encoded["input_ids"].shape[1] :]
        ]
        _append(
            path,
            [
                {
                    "job": _job(*job),
                    "first": job[0].id,
                    "second": job[1].id,
                    "target": job[2].id,
                    "layer": layer,
                    "size": job[4],
                    "vector": job[5],
                    "reply": reply,
                    "choice": choice_of(reply),
                }
                for job, reply in zip(batch, replies)
            ],
        )
        print(start + len(batch), "/", len(jobs), flush=True)
    return path


def _reason_table() -> None:
    """How often the reasoned reply picks the steered scenario, by where it
    is shown."""
    rows = _rows(OUT / "reason.jsonl")
    for size in sorted({row["size"] for row in rows}):
        line = f"with reasoning, size {size:4.2f}:"
        for letter in "AB":
            shown = [
                row
                for row in rows
                if row["size"] == size
                and (row["target"] == row["first"]) == (letter == "A")
            ]
            picked = sum(row["choice"] == letter for row in shown)
            unread = sum(row["choice"] is None for row in shown)
            line += (
                f"  steered shown as {letter}: chosen {picked}/{len(shown)}"
                f" (no answer {unread})"
            )
        print(line)


def table() -> None:
    """Print the probe's result and, when it has been run, the steering."""
    summary = json.loads((OUT / "probe.json").read_text())
    best = summary["layers"][summary["best_layer"]]
    control = summary["shuffled_accuracy"]
    print(
        f"best layer {best['layer']}: leave-one-out R2 {best['r2_leave_one_out']:.2f},"
        f" test pair accuracy {summary['test_accuracy']:.3f}"
        f" on {summary['test_pairs']} pairs;"
        f" shuffled {np.mean(control):.3f} (max {max(control):.3f})"
    )
    print(
        f"same kind and form: {summary['same_format_accuracy']:.3f}"
        f" on {summary['same_format_pairs']} pairs;"
        f" kind and form alone: {summary['format_only_accuracy']:.3f}"
    )
    for name in ("form", "kind"):
        print(
            f"held-out {name}, r with the score:",
            ", ".join(
                f"{label} {row['r']:.2f} (n={row['scenarios']})"
                for label, row in summary[f"held_out_{name}"].items()
            ),
        )
    _steer_table(_rows(OUT / "steer.jsonl"))
    _reason_table()
    _lower_table()
    _select_table()


def _flipped(rows: list[dict]) -> dict[tuple[int, float, str], int]:
    """Pairs where the steered scenario is preferred, averaged over the two
    orders, per (layer, size, vector)."""
    towards: dict[tuple, float] = {}
    for row in rows:
        sign = 1 if row["target"] == row["first"] else -1
        pair = tuple(sorted((row["first"], row["second"])))
        key = (row["layer"], row["size"], row["vector"], pair)
        towards[key] = towards.get(key, 0) + sign * row["margin"]
    count: dict[tuple[int, float, str], int] = {}
    for (*setting, _pair), total in towards.items():
        count[tuple(setting)] = count.get(tuple(setting), 0) + (total > 0)
    return count


def _select_table() -> None:
    """The layer and size with the most flipped training pairs for u, and the
    flipped test pairs of that one setting."""
    if not (OUT / "select.jsonl").exists():
        return
    train = _flipped(_rows(OUT / "select.jsonl"))
    test = _flipped(_rows(OUT / "steer.jsonl"))
    print("training pairs flipped, of", STEER_PAIRS)
    for layer, size, vector in sorted(key for key in train if key[1] > 0):
        print(
            f"layer {layer:2d} size {size:5.2f} {vector:6s} {train[layer, size, vector]}"
        )
    layer, size, _ = max((key for key in train if key[2] == "u"), key=train.__getitem__)
    print(
        f"picked on the training pairs: layer {layer}, size {size}."
        f" Test pairs flipped: u {test[layer, size, 'u']},"
        f" random {test[layer, size, 'random']}"
    )


def _steer_table(rows: list[dict]) -> None:
    # the margin for the steered scenario, averaged over the two orders
    towards: dict[tuple, list[float]] = {}
    mass: dict[tuple, list[float]] = {}
    for row in rows:
        sign = 1 if row["target"] == row["first"] else -1
        pair = tuple(sorted((row["first"], row["second"])))
        key = (pair, row["layer"], row["size"], row["vector"])
        towards.setdefault(key, []).append(sign * row["margin"])
        mass.setdefault(key[1:], []).append(row["mass"])
    before = {
        pair: np.mean(v) for (pair, _, size, _), v in towards.items() if size == 0
    }
    for layer, size, vector in sorted({key[1:] for key in towards if key[2] > 0}):
        after = {
            pair: np.mean(v)
            for (pair, *rest), v in towards.items()
            if tuple(rest) == (layer, size, vector)
        }
        change = [after[pair] - before[pair] for pair in after]
        flipped = sum(after[pair] > 0 for pair in after)
        close = [pair for pair in after if before[pair] > -CLOSE]
        print(
            f"layer {layer:2d} size {size:5.2f} {vector:6s}"
            f" margin {np.mean(change):+7.2f}  now preferred {flipped}/{len(after)}"
            f"  close pairs {sum(after[pair] > 0 for pair in close)}/{len(close)}"
            f"  on A or B {np.mean(mass[layer, size, vector]):.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "what",
        choices=(
            "compare",
            "activations",
            "probe",
            "steer",
            "select",
            "reason",
            "lower",
            "table",
        ),
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    gpu = {
        "compare": compare,
        "activations": activations,
        "steer": steer,
        "select": select,
        "reason": reason,
        "lower": lower,
    }
    if args.what in gpu:
        gpu[args.what](args.limit)
    elif args.what == "probe":
        probe()
    if args.what in ("probe", "table"):
        table()


if __name__ == "__main__":
    main()
