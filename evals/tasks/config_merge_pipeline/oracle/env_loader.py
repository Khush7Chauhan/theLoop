import os


def parse_env_value(text, kind):
    if kind == "bool":
        lowered = text.lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        raise ValueError("invalid boolean environment value")
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "str":
        return text
    raise ValueError("unknown environment value kind")


def load_env_overrides(environ, schema):
    result = {}
    for key, kind in schema.items():
        val = environ.get(key)
        if val is not None:
            result[key] = parse_env_value(val, kind)
    return result
