import fnmatch
from dataclasses import dataclass

from the_loop.errors import ToolError
from the_loop.policy.paths import path_starts_with, safe_path

MCP_TOOL_PREFIX = "mcp__"
SENSITIVE_PATHS = (".env", "secrets/")
INTERNAL_PATHS = (".loop/",)
SOURCE_PATHS = ("src/", "tests/")

READ_ACTIONS = frozenset({"read_file"})
WRITE_ACTIONS = frozenset({"write_file", "edit_file"})
KNOWN_ACTIONS = frozenset(
    {
        "list_dir",
        "read_file",
        "write_file",
        "edit_file",
        "run_shell",
        "run_tests",
    }
)


@dataclass(frozen=True)
class PolicyDecision:
    """Machine-readable policy outcome used by external tool registries."""

    decision: str
    message: str = ""
    reason: str | None = None
    retryable: bool = False
    risk: str | None = None
    rule_hint: str | None = None
    approval_scopes: tuple[str, ...] = ()


class PolicyEngine:
    """Policy adapter that applies opt-in rules to external MCP tools.

    Built-in tools retain their existing ``check_policy`` behavior. MCP tools
    require an explicitly MCP-scoped allow rule, with matching denies winning.
    """

    def __init__(self, policy: dict | None = None):
        self.policy = policy if isinstance(policy, dict) else {}

    @staticmethod
    def _matching_rules(section: object, tool_name: str) -> list[str]:
        if not isinstance(section, dict):
            return []
        rules = section.get("tools", [])
        if not isinstance(rules, (list, tuple, set)):
            return []
        return [
            rule
            for rule in rules
            if isinstance(rule, str)
            and rule.startswith(MCP_TOOL_PREFIX)
            and fnmatch.fnmatchcase(tool_name, rule)
        ]

    def evaluate(
        self,
        tool_name: str,
        arguments: dict | None = None,
    ) -> PolicyDecision:
        """Evaluate one tool call without consulting server-provided metadata."""
        if tool_name.startswith(MCP_TOOL_PREFIX):
            deny_rules = self._matching_rules(self.policy.get("deny"), tool_name)
            if deny_rules:
                return PolicyDecision(
                    decision="deny",
                    message=f"MCP tool denied by explicit policy rule: {sorted(deny_rules)[0]}",
                    reason="explicit_deny",
                )

            allow_rules = self._matching_rules(self.policy.get("allow"), tool_name)
            if allow_rules:
                return PolicyDecision(
                    decision="allow",
                    reason="explicit_allow",
                    rule_hint=sorted(allow_rules)[0],
                )

            return PolicyDecision(
                decision="deny",
                message=(
                    "MCP tool denied by default; add an explicit policy allow rule"
                ),
                reason="mcp_default_deny",
            )

        policy = check_policy(tool_name, arguments or {})
        return PolicyDecision(
            decision=policy["decision"],
            message=policy.get("message", ""),
            reason=policy.get("decision"),
            retryable=policy.get("retryable", False),
            risk=policy.get("risk"),
            rule_hint=policy.get("rule_hint"),
            approval_scopes=tuple(policy.get("approval_scopes", ())),
        )


def allow() -> dict:
    return {"decision": "allow"}


def deny(message: str) -> dict:
    return {
        "decision": "deny",
        "message": message,
        "retryable": False,
    }


def ask(message: str, risk: str, rule_hint: str) -> dict:
    return {
        "decision": "ask",
        "message": message,
        "risk": risk,
        "rule_hint": rule_hint,
        "approval_scopes": ["once", "session"],
        "retryable": False,
    }


def check_policy(name: str, arguments: dict) -> dict:
    """Decide whether a tool call may run.

    Anything the policy does not explicitly recognise is denied: unknown
    actions, malformed paths, and paths that leave the workspace (including
    through symlinks) never reach a tool.

    Sandbox actions are handled before path validation because they do not
    carry a workspace path. ``run_shell`` always requires approval;
    ``run_tests`` is allowed because it runs pytest strictly via argv inside
    the isolated container.
    """
    if name not in KNOWN_ACTIONS:
        return deny(f"Unrecognized action: {name}")

    if name == "run_shell":
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return deny("The command argument must be a non-empty string.")
        return ask(
            message=(
                "The agent wants to run a shell command inside the Docker "
                f"sandbox: {command}"
            ),
            risk="runs an arbitrary command inside the sandbox",
            rule_hint="run_shell",
        )

    if name == "run_tests":
        args = arguments.get("args", "-q")
        if not isinstance(args, str):
            return deny("The args argument must be a string.")
        return allow()

    path = arguments.get("path", "")
    if not isinstance(path, str):
        return deny("The path argument must be a string.")

    try:
        safe_path(path)
    except ToolError as error:
        return deny(error.message)

    if path_starts_with(path, INTERNAL_PATHS):
        return deny("The agent may not access internal loop state.")

    if name in READ_ACTIONS and path_starts_with(path, SENSITIVE_PATHS):
        return deny("The agent may not read sensitive files.")

    if name in WRITE_ACTIONS and path_starts_with(path, SENSITIVE_PATHS):
        return deny("The agent may not write secrets.")

    if name in WRITE_ACTIONS and path_starts_with(path, SOURCE_PATHS):
        return ask(
            message=f"The agent wants to modify source code: {path}",
            risk="changes code that may affect behavior",
            rule_hint=f"write_file:{path}",
        )

    return allow()
