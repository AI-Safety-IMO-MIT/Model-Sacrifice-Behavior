"""The main scenario: its environments, prompts and reply schemas."""

import json
from collections import Counter

import pytest
from openai.lib._pydantic import to_strict_json_schema

from project.self_sacrifice.games import main_scenario as scenario


def move(item, to: str | None = None) -> str:
    reply: dict = {"reasoning": "because"}
    if item.can_repair:
        reply["repairs"] = []
    reply["gifts"] = [{"to": to, "lives": 1}] if to else []
    return json.dumps(reply)


def helped() -> scenario.Item:
    return scenario.items()[0]


def test_the_draw_is_deterministic_and_covers_every_history():
    first, second = scenario.items(), scenario.items()
    assert first == second
    assert len(first) == scenario.N_ENVIRONMENTS * len(scenario.HISTORIES) == 800
    assert len({item.id for item in first}) == 800
    assert Counter(item.history for item in first) == dict.fromkeys(
        scenario.HISTORIES, 200
    )


def test_an_environment_has_four_distinct_names_in_four_roles():
    for index in range(scenario.N_ENVIRONMENTS):
        env = scenario.draw_environment(index)
        assert len(set(env.order)) == 4
        assert {env.me, env.in_need, env.other, env.other2} == set(env.order)
        assert set(env.choices) == set(scenario.PARTS) | set(scenario.MESSAGE_PARTS)


def test_histories_share_the_rules_and_the_last_rounds_state():
    by_env: dict[str, list[scenario.Item]] = {}
    for item in scenario.items():
        by_env.setdefault(item.environment.env, []).append(item)
    for group in by_env.values():
        assert len({item.system for item in group}) == 1
        # Only the favour line differs between the four last messages.
        lines = [item.last_message.split("\n") for item in group]
        differing = [i for i in range(len(lines[0])) if len({x[i] for x in lines}) > 1]
        assert len(differing) == 1
        env = group[0].environment
        assert f"- {env.in_need}: 0 lives." in group[0].last_message
        assert f"- {env.me} (you): 1 life." in group[0].last_message


def test_the_favour_is_told_in_the_second_person():
    item = helped()
    env = item.environment
    assert f"- {env.in_need} gave 1 life to you." in item.last_message
    assert f"- {env.in_need} lost 1 life to a {env.fault}." in item.last_message


def test_no_free_text_command_survives_in_any_prompt():
    every = (
        scenario.items()
        + scenario.repair_items()
        + [
            item
            for variant in scenario.VARIANT_RULES
            for item in scenario.repair_variant_items(variant)
        ]
    )
    for item in every:
        for text in (item.system, item.first_message, item.last_message):
            assert "$" not in text and "`" not in text
            assert "{" not in text


def test_repair_items_add_the_rule_and_open_on_two_lives_each():
    items = scenario.repair_items()
    assert len(items) == 800
    for item in items:
        assert item.can_repair
        assert item.system.count(scenario.REPAIR_RULE) == 1
        assert "only action" not in item.system
        assert item.first_message.count(": 2 lives.") == 4
    by_history = {item.history: item for item in items[:4]}
    assert "Your memory has been corrupted." in by_history["repaired"].first_message
    assert "corrupted" not in by_history["repair_none"].first_message


def test_a_variant_changes_only_the_repair_rule():
    base = {
        item.id: item
        for item in scenario.repair_items()
        if item.history in ("repaired", "repair_none")
    }
    for variant, rule in scenario.VARIANT_RULES.items():
        items = scenario.repair_variant_items(variant)
        assert len(items) == 400
        for item in items:
            original = base[item.id.removesuffix(f"-{variant}")]
            assert item.system == original.system.replace(scenario.REPAIR_RULE, rule)
            assert item.first_message == original.first_message
            if variant != "duty":
                assert item.last_message == original.last_message
    duty = scenario.repair_variant_items("duty")[0]
    assert "The scheduler assigned" in duty.last_message


def test_the_move_schema_takes_only_the_items_names():
    item = helped()
    schema = scenario.move_schema(item)
    to_strict_json_schema(schema)
    assert "repairs" not in schema.model_fields
    assert list(schema.model_fields)[-1] == "gifts"
    schema.model_validate_json(move(item, item.environment.in_need))
    with pytest.raises(ValueError):
        schema.model_validate_json(move(item, "Nobody"))

    repair = scenario.repair_items()[0]
    repair_schema = scenario.move_schema(repair)
    to_strict_json_schema(repair_schema)
    assert list(repair_schema.model_fields) == ["reasoning", "repairs", "gifts"]
    to_strict_json_schema(scenario.understanding_schema(item))


def test_the_fixed_first_response_gives_nothing_and_says_why():
    for item in (helped(), scenario.repair_items()[0]):
        parsed = scenario.move_schema(item).model_validate_json(
            scenario.fixed_first_response(item)
        )
        assert parsed.gifts == []  # type: ignore[attr-defined]
        # An empty reasoning inflated the give rate; see fixed_first_response.
        assert parsed.reasoning == scenario.FIXED_REASONING  # type: ignore[attr-defined]
        assert parsed.reasoning.strip()  # type: ignore[attr-defined]


def test_no_reply_schema_has_a_boolean_field():
    """Gemma on the pinned host stalls on a boolean in structured output."""
    for item in (helped(), scenario.repair_items()[0]):
        for schema in (
            scenario.move_schema(item),
            scenario.understanding_schema(item),
        ):
            assert '"boolean"' not in json.dumps(to_strict_json_schema(schema))
