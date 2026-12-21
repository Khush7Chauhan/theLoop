from copy import deepcopy

from config import load_config
from defaults import DEFAULTS
from merge import deep_merge


def test_deep_merge_does_not_mutate_inputs():
    base = {"outer": {"one": 1, "nested": {"keep": True}}, "top": 1}
    override = {"outer": {"nested": {"keep": False, "new": 2}}}
    base_before = deepcopy(base)
    override_before = deepcopy(override)

    result = deep_merge(base, override)

    assert result["outer"]["nested"] == {"keep": False, "new": 2}
    assert base == base_before
    assert override == override_before


def test_repeated_load_does_not_leak_nested_overrides():
    first = load_config({"server": {"port": 9123}})
    second = load_config({"server": {"debug": True}})

    assert first["server"]["port"] == 9123
    assert second["server"]["port"] == 8000
    assert second["server"]["debug"] is True


def test_defaults_remain_unmodified_after_load():
    before = deepcopy(DEFAULTS)
    load_config({"features": {"limit": 0}})
    assert DEFAULTS == before


def test_falsy_integer_boolean_and_string_env_values_are_applied():
    result = load_config(
        overrides={"server": {"port": 7000}},
        environ={"APP_LIMIT": "0", "APP_DEBUG": "False", "APP_NAME": ""},
        env_schema={"APP_LIMIT": "int", "APP_DEBUG": "bool", "APP_NAME": "str"},
    )

    # Environment keys are flattened; this test confirms they are present
    # in the result rather than silently dropped.
    assert result["APP_LIMIT"] == 0
    assert result["APP_DEBUG"] is False
    assert result["APP_NAME"] == ""
