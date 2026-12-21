def deep_merge(base, override):
    """Merge override into base recursively."""
    result = base
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            deep_merge(result[key], value)
        else:
            result[key] = value
    return result
