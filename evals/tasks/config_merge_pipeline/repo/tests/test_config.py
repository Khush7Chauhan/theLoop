from config import load_config
from merge import deep_merge


def test_nested_override():
    result = load_config({"server": {"port": 9000}})
    assert result["server"]["port"] == 9000
    assert result["server"]["host"] == "127.0.0.1"


def test_partial_deep_merge():
    base = {"a": {"x": 1, "y": 2}}
    override = {"a": {"x": 5}}
    assert deep_merge(base, override) == {"a": {"x": 5, "y": 2}}


def test_env_integer_override():
    result = load_config(
        environ={"APP_PORT": "0"},
        env_schema={"APP_PORT": "int"},
    )
    assert result == {
        "server": {"host": "127.0.0.1", "port": 8000, "debug": False, "name": ""},
        "features": {"enabled": True, "limit": 10},
    }
