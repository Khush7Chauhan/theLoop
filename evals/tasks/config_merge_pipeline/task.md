# Config merge pipeline

This project loads application settings from defaults, a dictionary override,
and environment variables.

The public tests cover ordinary nested overrides and string environment values.
Fix the two bugs that make repeated loads inconsistent:

- Deep merging must not mutate defaults or an earlier configuration. Callers
  may retain both arguments after a merge.
- Environment variable overrides for valid falsy values (`0`, `False`, and an
  empty string) must be applied. Environment values are strings, and only an
  absent variable (`None`) should mean “no override”.

Keep the existing `load_config`, `deep_merge`, `load_env_overrides`, and
`parse_env_value` APIs working. Supported environment schemas are booleans,
integers, floats, and strings.
