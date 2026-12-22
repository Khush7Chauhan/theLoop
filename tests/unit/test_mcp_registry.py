import json
import sys
import textwrap

import pytest

from the_loop.mcp import (
    McpCallResult,
    McpConfig,
    McpError,
    McpProtocolError,
    McpServerConfig,
    McpTimeoutError,
    McpToolRegistry,
    McpToolSpec,
)
from the_loop.policy import PolicyEngine
from the_loop.policy.rules import check_policy


def _server(name="docs", **kwargs):
    return McpServerConfig(name=name, command=sys.executable, **kwargs)


def _tool(server="docs", name="search", **kwargs):
    return McpToolSpec(server_name=server, name=name, **kwargs)


class FakeClient:
    def __init__(
        self,
        config,
        tools=None,
        *,
        start_error=None,
        list_error=None,
        call_result=None,
        call_error=None,
        close_error=None,
    ):
        self.config = config
        self.tools = tools if tools is not None else [_tool(config.name)]
        self.start_error = start_error
        self.list_error = list_error
        self.call_result = call_result or McpCallResult(ok=True, text="result")
        self.call_error = call_error
        self.close_error = close_error
        self.started = False
        self.closed = False
        self.calls = []

    def start(self):
        if self.start_error is not None:
            raise self.start_error
        self.started = True
        return self

    def list_tools(self):
        if self.list_error is not None:
            raise self.list_error
        return self.tools

    def call_tool(self, name, arguments, *, max_chars):
        self.calls.append((name, arguments, max_chars))
        if self.call_error is not None:
            raise self.call_error
        return self.call_result

    def close(self):
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def test_mcp_default_deny_ignores_read_only_annotation():
    server = _server()
    client = FakeClient(
        server,
        tools=[_tool(annotations={"readOnlyHint": True})],
    )
    registry = McpToolRegistry(
        McpConfig(servers=[server]),
        PolicyEngine(),
        client_factory=lambda _: client,
    ).start()

    result, decision = registry.execute("mcp__docs__search")

    assert result.ok is False
    assert result.error_type == "denied"
    assert result.retryable is False
    assert decision.decision == "deny"
    assert "denied by default" in result.message
    assert client.calls == []
    registry.close()


def test_mcp_allow_glob_is_opt_in_and_explicit_deny_wins():
    config = McpConfig(
        servers=[
            _server("docs"),
            _server("other"),
        ]
    )
    clients = {
        "docs": FakeClient(_server("docs")),
        "other": FakeClient(_server("other"), tools=[_tool("other", "run")]),
    }
    policy = PolicyEngine(
        {
            "allow": {"tools": ["mcp__docs__*"]},
            "deny": {"tools": ["mcp__docs__delete"]},
        }
    )
    registry = McpToolRegistry(
        config,
        policy,
        client_factory=lambda server: clients[server.name],
    ).start()

    allowed, _ = registry.execute("mcp__docs__search")
    unrelated, _ = registry.execute("mcp__other__run")
    assert allowed.ok is True
    assert clients["docs"].calls == [("search", {}, 16000)]
    assert unrelated.error_type == "denied"
    assert clients["other"].calls == []

    clients["docs"].tools.append(_tool("docs", "delete"))
    # Discovery is immutable after start; the separate registry verifies the
    # deny-over-allow precedence on a registered tool name.
    denied_client = FakeClient(
        _server("docs"),
        tools=[_tool("docs", "delete")],
    )
    denied_registry = McpToolRegistry(
        McpConfig(servers=[_server("docs")]),
        policy,
        client_factory=lambda _: denied_client,
    ).start()
    denied, decision = denied_registry.execute("mcp__docs__delete")
    assert denied.error_type == "denied"
    assert decision.reason == "explicit_deny"
    assert denied_client.calls == []
    registry.close()
    denied_registry.close()


def test_policy_engine_keeps_builtin_rules_unchanged():
    wildcard_allow = PolicyEngine({"allow": {"tools": ["*"]}})
    assert wildcard_allow.evaluate("mcp__docs__search").decision == "deny"

    policy = PolicyEngine(
        {
            "allow": {"tools": ["*"]},
            "deny": {"tools": ["mcp__*"]},
        }
    )
    assert policy.evaluate("read_file", {"path": "README.md"}).decision == "allow"
    assert policy.evaluate("run_tests", {"args": "-q"}).decision == "allow"
    assert policy.evaluate("write_file", {"path": ".loop/state", "content": "x"}).decision == "deny"
    assert check_policy("read_file", {"path": "README.md"}) == {"decision": "allow"}
    assert check_policy("run_tests", {"args": "-q"}) == {"decision": "allow"}
    assert check_policy("write_file", {"path": ".loop/state", "content": "x"})["decision"] == "deny"


def test_none_policy_engine_fails_closed():
    server = _server()
    client = FakeClient(server)
    registry = McpToolRegistry(
        McpConfig(servers=[server]),
        client_factory=lambda _: client,
    ).start()

    result, decision = registry.execute("mcp__docs__search")

    assert result.error_type == "denied"
    assert decision is None
    assert client.calls == []
    registry.close()


def test_disabled_servers_and_allowed_tools_filter_discovery_and_calls():
    disabled = _server("disabled", enabled=False)
    docs = _server("docs", allowed_tools=["search"])
    docs_client = FakeClient(
        docs,
        tools=[_tool("docs", "search"), _tool("docs", "secret_tool")],
    )
    started = []

    def factory(server):
        started.append(server.name)
        return docs_client

    registry = McpToolRegistry(
        McpConfig(servers=[disabled, docs]),
        PolicyEngine({"allow": {"tools": ["mcp__docs__*"]}}),
        client_factory=factory,
    ).start()

    assert started == ["docs"]
    assert [tool.name for tool in registry.list_tools()] == ["search"]
    assert [
        schema["function"]["name"] for schema in registry.openai_tool_schemas()
    ] == ["mcp__docs__search"]
    result, _ = registry.execute("mcp__docs__secret_tool")
    assert result.error_type == "not_found"
    assert docs_client.calls == []
    registry.close()


def test_execute_maps_success_and_server_tool_error():
    server = _server()
    success_client = FakeClient(server, call_result=McpCallResult(ok=True, text="hello"))
    success_registry = McpToolRegistry(
        McpConfig(servers=[server]),
        PolicyEngine({"allow": {"tools": ["mcp__docs__search"]}}),
        client_factory=lambda _: success_client,
    ).start()
    success, _ = success_registry.execute("mcp__docs__search")
    assert success.ok is True
    assert success.data == "hello"
    assert success.duration_ms >= 0
    success_registry.close()

    failed_client = FakeClient(
        server,
        call_result=McpCallResult(ok=False, is_error=True, text="tool failed"),
    )
    failed_registry = McpToolRegistry(
        McpConfig(servers=[server]),
        PolicyEngine({"allow": {"tools": ["mcp__docs__search"]}}),
        client_factory=lambda _: failed_client,
    ).start()
    failed, _ = failed_registry.execute("mcp__docs__search")
    assert failed.ok is False
    assert failed.error_type == "mcp_tool_error"
    assert failed.retryable is True
    assert failed.message == "tool failed"
    failed_registry.close()


@pytest.mark.parametrize(
    ("error", "error_type", "retryable"),
    [
        (McpTimeoutError("expired"), "timeout", True),
        (McpProtocolError("broken"), "mcp_protocol_error", False),
        (McpError("failed"), "mcp_protocol_error", False),
    ],
)
def test_execute_maps_mcp_exceptions(error, error_type, retryable):
    server = _server()
    client = FakeClient(server, call_error=error)
    registry = McpToolRegistry(
        McpConfig(servers=[server]),
        PolicyEngine({"allow": {"tools": ["mcp__docs__search"]}}),
        client_factory=lambda _: client,
    ).start()

    result, _ = registry.execute("mcp__docs__search")

    assert result.ok is False
    assert result.error_type == error_type
    assert result.retryable is retryable
    assert result.duration_ms >= 0
    registry.close()


def test_execute_rejects_non_dict_arguments_after_policy():
    server = _server()
    client = FakeClient(server)
    registry = McpToolRegistry(
        McpConfig(servers=[server]),
        PolicyEngine({"allow": {"tools": ["mcp__docs__search"]}}),
        client_factory=lambda _: client,
    ).start()

    result, _ = registry.execute("mcp__docs__search", ["not", "a", "dict"])

    assert result.error_type == "validation_error"
    assert result.retryable is False
    assert client.calls == []
    registry.close()


def test_start_failure_rolls_back_previously_started_clients():
    first_server = _server("first")
    second_server = _server("second")
    first_client = FakeClient(first_server)
    failing_client = FakeClient(second_server, start_error=RuntimeError("start failed"))
    clients = {"first": first_client, "second": failing_client}
    registry = McpToolRegistry(
        McpConfig(servers=[first_server, second_server]),
        client_factory=lambda server: clients[server.name],
    )

    with pytest.raises(McpError, match="start failed"):
        registry.start()

    assert first_client.closed is True
    assert failing_client.closed is True


def test_list_tools_failure_rolls_back_started_clients():
    first_server = _server("first")
    second_server = _server("second")
    first_client = FakeClient(first_server)
    failing_client = FakeClient(
        second_server,
        list_error=McpProtocolError("discovery failed"),
    )
    clients = {"first": first_client, "second": failing_client}
    registry = McpToolRegistry(
        McpConfig(servers=[first_server, second_server]),
        client_factory=lambda server: clients[server.name],
    )

    with pytest.raises(McpError, match="discovery failed"):
        registry.start()

    assert first_client.closed is True
    assert failing_client.closed is True


def test_duplicate_namespaced_tools_fail_start_and_roll_back():
    server = _server()
    client = FakeClient(server, tools=[_tool(), _tool()])
    registry = McpToolRegistry(
        McpConfig(servers=[server]),
        client_factory=lambda _: client,
    )

    with pytest.raises(McpError, match="Duplicate namespaced"):
        registry.start()

    assert client.closed is True


def test_close_attempts_remaining_clients_after_one_shutdown_fails():
    first_server = _server("first")
    second_server = _server("second")
    first_client = FakeClient(first_server, close_error=RuntimeError("close failed"))
    second_client = FakeClient(second_server)
    clients = {"first": first_client, "second": second_client}
    registry = McpToolRegistry(
        McpConfig(servers=[first_server, second_server]),
        client_factory=lambda server: clients[server.name],
    ).start()

    with pytest.raises(McpError, match="close failed"):
        registry.close()

    assert first_client.closed is True
    assert second_client.closed is True
    registry.close()


def _started_manifest(config, tools_by_server):
    clients = {
        server.name: FakeClient(
            server,
            tools=tools_by_server.get(server.name, []),
        )
        for server in config.servers
        if server.enabled
    }
    registry = McpToolRegistry(
        config,
        client_factory=lambda server: clients[server.name],
    ).start()
    return registry


def test_manifest_hash_excludes_env_and_tracks_tools_args_and_allowlist():
    base = _started_manifest(
        McpConfig(
            servers=[
                _server(
                    env={"TOKEN": "first-secret"},
                    args=["--mode", "one"],
                    allowed_tools=["search"],
                )
            ]
        ),
        {"docs": [_tool(name="search")]},
    )
    changed_secret = _started_manifest(
        McpConfig(
            servers=[
                _server(
                    env={"TOKEN": "second-secret"},
                    args=["--mode", "one"],
                    allowed_tools=["search"],
                )
            ]
        ),
        {"docs": [_tool(name="search")]},
    )
    assert base.manifest() == changed_secret.manifest()
    assert base.manifest_hash() == changed_secret.manifest_hash()
    assert "first-secret" not in json.dumps(base.manifest())
    assert "second-secret" not in base.manifest_hash()

    changes = [
        McpConfig(servers=[_server(args=["--mode", "two"], allowed_tools=["search"])]),
        McpConfig(servers=[_server(args=["--mode", "one"], allowed_tools=["other"])]),
    ]
    for changed_config in changes:
        changed = _started_manifest(
            changed_config,
            {"docs": [_tool(name="search")]},
        )
        assert changed.manifest_hash() != base.manifest_hash()

    changed_tools = _started_manifest(
        McpConfig(servers=[_server(args=["--mode", "one"], allowed_tools=["search"])]),
        {"docs": [_tool(name="different")]},
    )
    assert changed_tools.manifest_hash() != base.manifest_hash()


def test_real_stdio_registry_enforces_allow_and_deny(tmp_path):
    script = tmp_path / "fake_mcp_server.py"
    script.write_text(
        textwrap.dedent(
            """
            import json
            import sys

            for line in sys.stdin:
                request = json.loads(line)
                method = request["method"]
                if method == "notifications/initialized":
                    continue
                if method == "initialize":
                    result = {}
                elif method == "tools/list":
                    result = {"tools": [
                        {"name": "search", "annotations": {"readOnlyHint": True}},
                        {"name": "secret"},
                    ]}
                elif method == "tools/call":
                    result = {"content": [{"type": "text", "text": "local result"}]}
                else:
                    result = {}
                if "id" in request:
                    print(json.dumps({
                        "jsonrpc": "2.0",
                        "id": request["id"],
                        "result": result,
                    }), flush=True)
            """
        ),
        encoding="utf-8",
    )
    server = McpServerConfig(
        name="docs",
        command=sys.executable,
        args=[str(script)],
    )
    registry = McpToolRegistry(
        McpConfig(servers=[server]),
        PolicyEngine({"allow": {"tools": ["mcp__docs__search"]}}),
    )

    with registry:
        allowed, _ = registry.execute("mcp__docs__search")
        denied, decision = registry.execute("mcp__docs__secret")

    assert allowed.ok is True
    assert allowed.data == "local result"
    assert denied.error_type == "denied"
    assert decision.reason == "mcp_default_deny"
