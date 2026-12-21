from defaults import DEFAULTS
from env_loader import load_env_overrides
from merge import deep_merge


def load_config(overrides=None, environ=None, env_schema=None):
    if environ is None:
        environ = {}
    if env_schema is None:
        env_schema = {}

    merged = deep_merge(DEFAULTS, overrides or {})
    env_values = load_env_overrides(environ, env_schema)
    return deep_merge(merged, env_values)
