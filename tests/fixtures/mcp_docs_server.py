"""Offline, read-only MCP stdio server for local Markdown documentation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROTOCOL_VERSIONS = ("2026-07-28", "2025-11-25")
SERVER_INFO = {"name": "the-loop-docs", "version": "1.0.0"}
CAPABILITIES = {"tools": {}}


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


class DocsServer:
    def __init__(self, root: Path):
        self.root = root.resolve()

    @staticmethod
    def _object(value: Any, label: str) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise RpcError(-32602, f"{label} must be an object")
        return value

    @staticmethod
    def _only_keys(value: dict[str, Any], allowed: set[str]) -> None:
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise RpcError(-32602, f"Unknown parameter(s): {', '.join(unknown)}")

    def _documents(self) -> list[tuple[str, Path]]:
        documents = []
        for candidate in self.root.rglob("*.md"):
            resolved = candidate.resolve()
            try:
                relative = resolved.relative_to(self.root)
            except ValueError:
                continue
            if resolved.is_file():
                documents.append((relative.as_posix(), resolved))
        return sorted(documents, key=lambda item: item[0])

    def _read_document(self, raw_path: str) -> tuple[str, str]:
        normalized = raw_path.replace("\\", "/")
        parts = normalized.split("/")
        if (
            not normalized
            or normalized.startswith("/")
            or any(part == ".." for part in parts)
        ):
            raise ValueError("Path must stay inside the documentation root")

        target = (self.root / Path(*parts)).resolve()
        try:
            relative = target.relative_to(self.root).as_posix()
        except ValueError as error:
            raise ValueError("Path must stay inside the documentation root") from error
        if target.suffix != ".md" or not target.is_file():
            raise ValueError("Path must name an existing Markdown file")
        return relative, target.read_text(encoding="utf-8", errors="replace")

    @staticmethod
    def _tool(name: str, description: str, properties: dict, required=()) -> dict:
        return {
            "name": name,
            "description": description,
            "inputSchema": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": False,
            },
        }

    def _tools(self) -> list[dict]:
        return [
            self._tool(
                "list_docs",
                "List Markdown documentation paths relative to the configured root.",
                {},
            ),
            self._tool(
                "search_docs",
                "Search Markdown documentation for a case-insensitive substring.",
                {
                    "query": {"type": "string"},
                    "max_results": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 5,
                    },
                },
                ("query",),
            ),
            self._tool(
                "read_doc",
                "Read one Markdown file beneath the configured documentation root.",
                {
                    "path": {"type": "string"},
                    "max_chars": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 4000,
                    },
                },
                ("path",),
            ),
        ]

    def _call(self, params: Any) -> dict[str, Any]:
        values = self._object(params, "tools/call params")
        self._only_keys(values, {"name", "arguments"})
        name = values.get("name")
        if not isinstance(name, str):
            raise RpcError(-32602, "tools/call requires a string tool name")
        arguments = self._object(values.get("arguments", {}), "arguments")

        if name == "list_docs":
            self._only_keys(arguments, set())
            result = {"paths": [path for path, _ in self._documents()]}
        elif name == "search_docs":
            self._only_keys(arguments, {"query", "max_results"})
            query = arguments.get("query")
            limit = arguments.get("max_results", 5)
            if not isinstance(query, str):
                raise RpcError(-32602, "search_docs query must be a string")
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise RpcError(-32602, "search_docs max_results must be a non-negative integer")
            matches = []
            needle = query.casefold()
            if needle and limit:
                for path, document in self._documents():
                    for line_number, line in enumerate(
                        document.read_text(encoding="utf-8", errors="replace").splitlines(),
                        start=1,
                    ):
                        if needle in line.casefold():
                            matches.append(
                                {
                                    "path": path,
                                    "line": line_number,
                                    "snippet": line[:240],
                                }
                            )
                            if len(matches) >= limit:
                                break
                    if len(matches) >= limit:
                        break
            result = {"matches": matches}
        elif name == "read_doc":
            self._only_keys(arguments, {"path", "max_chars"})
            raw_path = arguments.get("path")
            max_chars = arguments.get("max_chars", 4000)
            if not isinstance(raw_path, str):
                raise RpcError(-32602, "read_doc path must be a string")
            if (
                isinstance(max_chars, bool)
                or not isinstance(max_chars, int)
                or max_chars < 0
            ):
                raise RpcError(-32602, "read_doc max_chars must be a non-negative integer")
            try:
                path, text = self._read_document(raw_path)
            except ValueError as error:
                return self._tool_result({"error": str(error)}, is_error=True)
            result = {
                "path": path,
                "content": text[:max_chars],
                "truncated": len(text) > max_chars,
            }
        else:
            raise RpcError(-32602, f"Unknown tool: {name}")
        return self._tool_result(result)

    @staticmethod
    def _tool_result(structured: dict[str, Any], *, is_error: bool = False) -> dict:
        text = json.dumps(structured, ensure_ascii=False, separators=(",", ":"))
        return {
            "content": [{"type": "text", "text": text}],
            "structuredContent": structured,
            "resultType": "complete",
            **({"isError": True} if is_error else {}),
        }

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        method = request.get("method")
        params = request.get("params", {})
        if method == "initialize":
            values = self._object(params, "initialize params")
            requested = values.get("protocolVersion")
            if requested is not None and not isinstance(requested, str):
                raise RpcError(-32602, "initialize protocolVersion must be a string")
            for key in ("capabilities", "clientInfo"):
                if key in values and not isinstance(values[key], dict):
                    raise RpcError(-32602, f"initialize {key} must be an object")
            protocol = (
                requested
                if requested in PROTOCOL_VERSIONS
                else PROTOCOL_VERSIONS[-1]
            )
            result = {
                "protocolVersion": protocol,
                "serverInfo": SERVER_INFO,
                "capabilities": CAPABILITIES,
            }
        elif method == "server/discover":
            self._object(params, "server/discover params")
            result = {
                "protocolVersions": list(PROTOCOL_VERSIONS),
                "serverInfo": SERVER_INFO,
                "capabilities": CAPABILITIES,
            }
        elif method == "notifications/initialized":
            self._object(params, "notifications/initialized params")
            result = {}
        elif method == "tools/list":
            values = self._object(params, "tools/list params")
            self._only_keys(values, {"cursor"})
            if values.get("cursor") is not None:
                raise RpcError(-32602, "Pagination is not supported")
            result = {"tools": self._tools()}
        elif method == "tools/call":
            result = self._call(params)
        else:
            raise RpcError(-32601, f"Unknown method: {method}")
        return {"jsonrpc": "2.0", "id": request.get("id"), "result": result}


def _response(request_id: Any, *, result: Any = None, error: RpcError | None = None) -> dict:
    message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id}
    if error is None:
        message["result"] = result
    else:
        message["error"] = {"code": error.code, "message": str(error)}
    return message


def _write(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=True, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def serve(root: Path) -> int:
    server = DocsServer(root)
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            _write(_response(None, error=RpcError(-32700, "Parse error")))
            continue
        if (
            not isinstance(request, dict)
            or request.get("jsonrpc") != "2.0"
            or not isinstance(request.get("method"), str)
        ):
            _write(_response(None, error=RpcError(-32600, "Invalid Request")))
            continue

        is_request = "id" in request
        try:
            response = server.handle(request)
        except RpcError as error:
            if is_request:
                _write(_response(request["id"], error=error))
        else:
            if is_request:
                _write(response)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Documentation root directory")
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve(strict=True)
    except OSError as error:
        print(f"Could not resolve documentation root: {error}", file=sys.stderr)
        return 2
    if not root.is_dir():
        print(f"Documentation root is not a directory: {root}", file=sys.stderr)
        return 2
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="strict")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="strict")
    return serve(root)


if __name__ == "__main__":
    raise SystemExit(main())
