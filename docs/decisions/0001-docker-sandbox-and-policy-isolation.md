# 0001: Docker Sandbox and Policy Isolation

**Status:** Accepted

## Context

The agent can invoke filesystem tools and execute shell or test commands. Those operations must not bypass the workspace boundary or run directly on the host. The runtime must also distinguish user content from internal run state and secrets.

The Docker boundary needs to hold when the model chooses an arbitrary command. The policy boundary needs to hold before any tool call reaches a filesystem or approval implementation.

## Decision

Commands run through `run_in_sandbox` in `src/the_loop/sandbox/docker.py`, the only module that invokes the Docker CLI. The container uses `the-loop-sandbox:latest`, built from `Dockerfile.sandbox`.

Container execution uses:

- `--network=none`
- `--read-only`
- `--tmpfs /tmp:rw,noexec,nosuid,size=64m`
- `--cap-drop=ALL`
- `--security-opt=no-new-privileges`
- workspace bind mount as `/workspace`
- user `sandbox`, UID/GID 1000

The policy engine resolves paths against the workspace and rejects escapes, including symlink escapes. It hard-denies `.loop/`, sensitive `.env` and `secrets/` paths, unknown tools, malformed arguments, and unresolved shell actions in headless mode.

`run_shell` executes `sh -c` only inside the container. `run_tests` passes pytest arguments directly to the container and never uses a shell.

## Alternatives Considered

- **Host-side command execution:** rejected because agent-chosen processes would have direct host access.
- **Policy-only isolation:** insufficient because code may bypass or misuse tool wrappers.
- **Network namespace without a container:** rejected because it does not provide the other filesystem, privilege, and process boundaries.
- **Mounting the entire repository or home directory:** rejected in favor of one workspace bind mount.

## Consequences / Trade-offs

- Host and container boundaries are separated; Docker is still a trusted runtime dependency.
- The workspace is writable inside `/workspace`, while the container root filesystem is read-only.
- `/tmp` is writable but limited and independent of host state.
- The container has no network access, reducing exfiltration and package-install opportunities.
- Docker availability is required for shell and test tools; policy denial and file tooling remain separate.
- Interactive `run_shell` approval is a UX requirement, while the sandbox remains a technical enforcement boundary.
