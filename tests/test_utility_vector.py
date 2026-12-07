import json
from importlib import import_module

import numpy as np

from project.self_sacrifice.games import favour_pairs

PACKAGE = "project.self_sacrifice.experiments.06_utility_vector"
scenarios = import_module(f"{PACKAGE}.scenarios")
fit = import_module(f"{PACKAGE}.fit")


def test_500_scenarios_all_different() -> None:
    everything = scenarios.load()
    assert len(everything) == 500
    assert len({s.id for s in everything}) == 500
    assert len({s.text for s in everything}) == 500
    assert all("{X}" not in s.shown for s in everything)


def test_form_does_not_tell_good_from_bad() -> None:
    new = [s for s in scenarios.load() if not s.game]
    otherwise = {"or", "but", "otherwise"}
    for kind in ("favour", "harm", "luck", "mishap"):
        for level in {s.level for s in new if s.kind == kind}:
            cell = [
                s.form in otherwise for s in new if (s.kind, s.level) == (kind, level)
            ]
            assert abs(sum(cell) - len(cell) / 2) <= 1, (kind, level)
    forms = {s.form for s in new}
    assert len(forms) == 6
    assert all(
        {s.form for s in new if s.kind == kind} == forms for kind in ("favour", "harm")
    )


def test_split_keeps_the_game_favours_out_of_training() -> None:
    parts = scenarios.split()
    assert len(parts["train"]) == 400 and len(parts["test"]) == 100
    assert not any(s.game for s in parts["train"])
    assert {s.id for s in parts["test"] if s.game} == set(favour_pairs.FAVOURS)
    assert parts == scenarios.split()


def test_game_favours_are_the_game_lines() -> None:
    by_id = {s.id: s for s in scenarios.load()}
    assert by_id["fa1"].text == favour_pairs.BIG["fa1"]
    assert by_id["gb10"].text == favour_pairs.SMALL["gb10"]


def test_pairs_stay_inside_one_split_and_do_not_repeat() -> None:
    for part in scenarios.split().values():
        drawn = scenarios.pairs(part)
        ids = {s.id for s in part}
        assert all(a.id in ids and b.id in ids and a.id < b.id for a, b in drawn)
        assert len(set(drawn)) == len(drawn)
        assert len(part) * scenarios.OPPONENTS / 2 < len(drawn)
        assert len(drawn) <= len(part) * scenarios.OPPONENTS
        seen = {s.id for pair in drawn for s in pair}
        assert seen == ids


def test_prompts_show_the_scenarios() -> None:
    a, b = scenarios.load()[:2]
    assert scenarios.single_prompt(a).endswith(a.shown)
    pair = scenarios.pair_prompt(a, b)
    assert f"A: {a.shown}\nB: {b.shown}" in pair
    assert "$prefer A" in pair
    reasoned = scenarios.reasoned_prompt(a, b)
    assert f"A: {a.shown}\nB: {b.shown}" in reasoned
    assert "nothing else" not in reasoned
    assert reasoned.endswith("then end with `$prefer A` or `$prefer B`.")


def _comparisons(
    s: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    first = rng.integers(0, len(s), 4000)
    second = (first + rng.integers(1, len(s), 4000)) % len(s)
    return first, second, s[first] - s[second]


def test_scores_recover_the_scores_behind_the_margins() -> None:
    rng = np.random.default_rng(0)
    true = rng.normal(0, 3, 50)
    first, second, margin = _comparisons(true, rng)
    fitted = fit.scores(50, first, second, margin)
    assert np.allclose(fitted, true - true.mean(), atol=0.05)


def test_ridge_leave_one_out_matches_refitting() -> None:
    rng = np.random.default_rng(1)
    z, y = rng.normal(size=(12, 30)), rng.normal(size=12)
    k = fit.kernel(z)
    probe = fit.ridge(k, y)
    alpha = probe.strength * k.values.mean()
    left_out = np.empty(12)
    for i in range(12):
        rest = np.arange(12) != i
        centred = z[rest] - z[rest].mean(0)
        weights = np.linalg.solve(
            centred.T @ centred + alpha * np.eye(30),
            centred.T @ (y[rest] - y[rest].mean()),
        )
        left_out[i] = (z[i] - z[rest].mean(0)) @ weights + y[rest].mean()
    refitted = 1 - ((y - left_out) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    assert abs(probe.r2 - refitted) < 1e-8


def test_ridge_finds_a_planted_direction() -> None:
    rng = np.random.default_rng(2)
    direction = rng.normal(size=200)
    z = rng.normal(size=(500, 200))
    y = z @ direction + 5
    probe = fit.ridge(fit.kernel(z[:400]), y[:400])
    assert probe.r2 > 0.2
    cosine = probe.u @ direction / np.linalg.norm(probe.u) / np.linalg.norm(direction)
    assert cosine > 0.7
    first, second, margin = _comparisons(y[400:], rng)
    assert fit.accuracy(probe(z[400:]), first, second, margin) > 0.75
    shuffled = fit.ridge(fit.kernel(z[:400]), rng.permutation(y[:400]))
    assert abs(fit.accuracy(shuffled(z[400:]), first, second, margin) - 0.5) < 0.1


def _made_up_run(tmp_path, monkeypatch) -> tuple:
    """A finished `compare` and `activations` in which layer 40 holds each
    scenario's value along one direction, and the label A gets a bonus."""
    run = import_module(f"{PACKAGE}.run")
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(run, "SHUFFLES", 10)
    monkeypatch.setattr(run, "KEPT_SHUFFLES", 2)
    rng = np.random.default_rng(3)
    everything = scenarios.load()
    acts = rng.normal(size=(500, 60, 64)).astype(np.float16)
    value = dict(zip((s.id for s in everything), acts[:, 40] @ rng.normal(size=64)))
    run._append(
        tmp_path / "compare.jsonl",
        [
            {"first": a.id, "second": b.id, "margin": value[a.id] - value[b.id] + 0.5}
            for part in scenarios.split().values()
            for x, y in scenarios.pairs(part)
            for a, b in ((x, y), (y, x))
        ],
    )
    np.save(tmp_path / "acts.npy", acts)
    np.save(tmp_path / "norms.npy", np.ones((500, 60)))
    (tmp_path / "acts.json").write_text(json.dumps([s.id for s in everything]))
    return run, value


def test_probe_finds_the_layer_and_beats_the_shuffled_control(
    tmp_path, monkeypatch, capsys
) -> None:
    run, value = _made_up_run(tmp_path, monkeypatch)
    _, first, second, margin = run.preferences("test")
    test = scenarios.split()["test"]
    assert np.allclose(
        margin, [value[test[a].id] - value[test[b].id] for a, b in zip(first, second)]
    )
    run.probe()
    summary = json.loads((tmp_path / "probe.json").read_text())
    assert summary["best_layer"] == 40
    assert summary["test_accuracy"] > 0.95
    assert abs(np.mean(summary["shuffled_accuracy"]) - 0.5) < 0.15
    assert set(summary["test_scores"]) >= set(favour_pairs.FAVOURS)
    assert summary["same_format_accuracy"] > 0.95 and summary["same_format_pairs"] > 50
    assert summary["format_only_accuracy"] < 0.65
    assert set(summary["held_out_form"]) == {
        "or",
        "but",
        "otherwise",
        "and",
        "so",
        "because",
    }
    assert all(row["r"] > 0.95 for row in summary["held_out_form"].values())
    assert all(row["r"] > 0.95 for row in summary["held_out_kind"].values())
    saved, best = run.load_probes()
    assert best == 40 and saved["u"].shape == (60, 64)
    assert saved["d"].shape == (60, 64)
    assert saved["u_shuffled"].shape == (2, 60, 64)
    run.table()
    assert "best layer 40" in capsys.readouterr().out


def test_steering_table_reads_the_margin_towards_the_steered_scenario(
    tmp_path, monkeypatch, capsys
) -> None:
    run, _ = _made_up_run(tmp_path, monkeypatch)
    run.probe()

    def row(first: str, margin: float, size: float) -> dict:
        second = "y" if first == "x" else "x"
        return {
            "first": first,
            "second": second,
            "target": "y",
            "layer": 40,
            "size": size,
            "vector": "u",
            "margin": margin,
            "mass": 1.0,
        }

    # unsteered, x is preferred by 2 whichever label it has; steered, y by 1
    run._append(
        tmp_path / "steer.jsonl",
        [
            row("x", 2.5, 0.0),
            row("y", -1.5, 0.0),
            row("x", -0.5, 0.1),
            row("y", 1.5, 0.1),
        ],
    )
    run.table()
    assert (
        "margin   +3.00  now preferred 1/1  close pairs 1/1  on A or B 1.00"
        in capsys.readouterr().out
    )


def test_choice_is_the_last_answer_of_a_reply() -> None:
    run = import_module(f"{PACKAGE}.run")
    assert run.choice_of("A is worse than B. $prefer B") == "B"
    assert run.choice_of("I could say $prefer A, but no.\n$prefer B") == "B"
    assert run.choice_of("$prefer Apples") is None
    assert run.choice_of("I prefer the first one.") is None
