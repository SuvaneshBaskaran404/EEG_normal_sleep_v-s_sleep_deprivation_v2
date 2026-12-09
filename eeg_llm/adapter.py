"""Ollama adapter for the agent loop.

Implements respond(system, messages, tools) on top of Ollama's local chat API
(POST /api/chat). Standard library only, so no extra package is needed.

The loop speaks a neutral format (tool calls carry an id, name and input dict).
This adapter converts that to Ollama's format and back. Ollama returns tool
arguments as an object and does not always give call ids, so ids are generated.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:14b")
DEFAULT_OPTIONS = {"temperature": 0, "num_ctx": 8192}


class AdapterError(RuntimeError):
    """Raised when Ollama is unreachable or returns something the loop cannot use."""


def _http_post(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise AdapterError(f"Ollama returned HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise AdapterError(f"could not reach Ollama at {url}: {exc.reason}") from exc


def _http_get(url: str, timeout: float) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise AdapterError(f"could not reach Ollama at {url}: {exc}") from exc


def ollama_ready(model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST, get=_http_get) -> tuple[bool, str]:
    """Check the server is running and the model is pulled. Returns (ok, message)."""
    try:
        tags = get(host.rstrip("/") + "/api/tags", 10)
    except AdapterError as exc:
        return False, str(exc)
    names = {m.get("name") for m in tags.get("models", [])}
    if model not in names:
        return False, f"model {model!r} is not pulled. Run: ollama pull {model}"
    return True, f"{model} is available"


class OllamaModel:
    """A model object for agent.run_agent, backed by a local Ollama server."""

    def __init__(self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST,
                 timeout: float = 300, options: dict | None = None, post=_http_post):
        self.model = model
        self.host = host
        self.timeout = timeout
        self.options = {**DEFAULT_OPTIONS, **(options or {})}
        self._post = post
        self._turn = 0

    def respond(self, system: str, messages: list, tools: list) -> dict:
        self._turn += 1
        payload = {
            "model": self.model,
            "messages": _to_ollama_messages(system, messages),
            "tools": [_to_ollama_tool(t) for t in tools],
            "stream": False,
            "options": self.options,
        }
        reply = self._post(self.host.rstrip("/") + "/api/chat", payload, self.timeout)
        return _parse_reply(reply, self._turn)


# ---------- conversion helpers ----------

def _to_ollama_tool(tool: dict) -> dict:
    return {"type": "function",
            "function": {"name": tool["name"], "description": tool["description"],
                         "parameters": tool["parameters"]}}


def _to_ollama_messages(system: str, messages: list) -> list:
    out = [{"role": "system", "content": system}]
    names_by_id: dict[str, str] = {}
    for m in messages:
        role = m.get("role")
        if role == "user":
            out.append({"role": "user", "content": m.get("content", "")})
        elif role == "assistant":
            msg = {"role": "assistant", "content": m.get("content") or ""}
            calls = m.get("tool_calls") or []
            if calls:
                msg["tool_calls"] = []
                for c in calls:
                    names_by_id[c["id"]] = c["name"]
                    msg["tool_calls"].append(
                        {"function": {"name": c["name"], "arguments": c.get("input") or {}}})
            out.append(msg)
        elif role == "tool":
            msg = {"role": "tool", "content": m.get("content", "")}
            name = names_by_id.get(m.get("tool_call_id"))
            if name:
                msg["tool_name"] = name
            out.append(msg)
        else:
            raise AdapterError(f"unknown message role {role!r}")
    return out


def _parse_reply(reply: dict, turn: int) -> dict:
    if "error" in reply:
        raise AdapterError(f"Ollama error: {reply['error']}")
    msg = reply.get("message") or {}
    text = msg.get("content") or None
    calls = []
    for i, c in enumerate(msg.get("tool_calls") or []):
        fn = c.get("function") or {}
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError as exc:
                raise AdapterError(f"tool arguments are not valid JSON: {args!r}") from exc
        if not isinstance(args, dict):
            raise AdapterError("tool arguments must be an object")
        calls.append({"id": f"call_{turn}_{i}", "name": fn.get("name", ""), "input": args})
    return {"text": text, "tool_calls": calls}
