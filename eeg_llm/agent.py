"""Agent loop for the EEG results assistant.

The loop is provider-neutral. It talks to any object with:

    respond(system: str, messages: list, tools: list) -> dict
        returns {"text": str | None, "tool_calls": [{"id", "name", "input"}]}

A real provider adapter can be added later without changing this loop.
FakeModel (below) drives the tests, so the plumbing can be checked without an API.

Guarantees:
- Only the four registered tools can be called. Anything else is returned to the
  model as an error, not executed.
- Arguments are validated against the schema before a tool runs.
- Every tool call is recorded in the trace, with its input and output or error.
- The loop stops after max_steps.
- After the final answer, numbers are checked against the tool results. Numbers
  that no tool returned are reported as warnings.
"""
from __future__ import annotations

import json
import re

from tools import tools as T

MODEL_CHOICES = ["RandomForest", "XGBoost", "SVC", "KNN", "EEGNet"]
ABLATION_CHOICES = ["RandomForest", "SVC", "XGBoost"]

SYSTEM_PROMPT = """You answer questions about an EEG sleep-deprivation study (66 subjects, eyes-open rest).

Rules:
1. Every number you state must come from a tool result. Never recall values.
2. Use epoch_model_results or epoch_ablation for epoch-level questions, and
   subject_model_results or subject_ablation for subject (session) questions. Never mix the two levels.
3. Describe ablation results as holdout performance. Band combinations were ranked on the test set.
4. State the sign convention when you describe direction: positive t means SD > NS.
5. Separate what your data shows from what the literature says. You have no literature tool yet,
   so say so when asked for background.
6. If the data cannot answer a question (for example, localising a source from scalp EEG),
   say so and explain the limit.
7. Do not run new statistics. You may suggest an analysis for the researcher to decide on.
"""

TOOL_SCHEMAS = [
    {"name": "epoch_model_results", "description": T.epoch_model_results.__doc__.strip(),
     "parameters": {"type": "object", "properties": {
         "model": {"type": "string", "enum": MODEL_CHOICES,
                   "description": "Model name, exactly as listed."}},
         "required": ["model"]}},
    {"name": "epoch_ablation", "description": T.epoch_ablation.__doc__.strip(),
     "parameters": {"type": "object", "properties": {
         "model": {"type": "string", "enum": ABLATION_CHOICES},
         "combination": {"type": "string",
                         "description": "Bands joined by '+', e.g. 'Theta+Alpha+Beta'. Optional."}},
         "required": ["model"]}},
    {"name": "subject_model_results", "description": T.subject_model_results.__doc__.strip(),
     "parameters": {"type": "object", "properties": {
         "model": {"type": "string", "enum": MODEL_CHOICES,
                   "description": "Model name, exactly as listed."}},
         "required": ["model"]}},
    {"name": "subject_ablation", "description": T.subject_ablation.__doc__.strip(),
     "parameters": {"type": "object", "properties": {
         "model": {"type": "string", "enum": ABLATION_CHOICES},
         "combination": {"type": "string",
                         "description": "Bands joined by '+', e.g. 'Theta+Gamma'. Optional."}},
         "required": ["model"]}},
]
SCHEMA_BY_NAME = {s["name"]: s for s in TOOL_SCHEMAS}


def _validate(schema: dict, args: dict) -> str | None:
    """Return an error message if args do not match the schema, else None."""
    params = schema["parameters"]
    props = params["properties"]
    for name in params.get("required", []):
        if name not in args:
            return f"missing required argument '{name}'"
    for key, value in args.items():
        if key not in props:
            return f"unknown argument '{key}'"
        spec = props[key]
        if spec.get("type") == "string" and not isinstance(value, str):
            return f"'{key}' must be a string"
        if "enum" in spec and value not in spec["enum"]:
            return f"'{key}' must be one of {spec['enum']}"
    return None


def execute_tool(name: str, args) -> dict:
    """Run one tool call. Returns {"ok": True, "result": ...} or {"ok": False, "error": ...}."""
    if name not in T.TOOLS:
        return {"ok": False, "error": f"unknown tool '{name}'. Available: {sorted(T.TOOLS)}"}
    if not isinstance(args, dict):
        return {"ok": False, "error": "arguments must be an object"}
    args = {k: v for k, v in args.items() if v is not None}   # treat null as omitted
    problem = _validate(SCHEMA_BY_NAME[name], args)
    if problem:
        return {"ok": False, "error": problem}
    try:
        return {"ok": True, "result": T.TOOLS[name](**args)}
    except (ValueError, KeyError) as exc:
        return {"ok": False, "error": str(exc)}


# ---------- grounding check ----------

_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def _numbers_in_text(text: str) -> list[tuple[float, int]]:
    """Return (value, decimal_places) for each number in text."""
    found = []
    for token in _NUMBER.findall(text):
        clean = token.replace(",", "")
        decimals = len(clean.split(".")[1]) if "." in clean else 0
        found.append((float(clean), decimals))
    return found


def _numbers_in_result(obj) -> list[float]:
    """Every number a tool returned, including numbers inside strings."""
    out: list[float] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out.extend(_numbers_in_result(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_numbers_in_result(v))
    elif isinstance(obj, bool) or obj is None:
        return out
    elif isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        out.extend(float(t.replace(",", "")) for t in _NUMBER.findall(obj))
    return out


def check_answer(answer: str, trace: list[dict]) -> list[str]:
    """Warn about numbers in the answer that no successful tool result contains.

    A fraction (0.6006) also matches its percent form (60.06). Integers below 10 are
    skipped because they are usually counts in words, not results.
    """
    warnings: list[str] = []
    successes = [t for t in trace if t["ok"]]
    stated = [(v, d) for v, d in _numbers_in_text(answer) if v >= 10 or d > 0]
    if stated and not successes:
        return ["the answer states numbers but no tool call succeeded"]
    grounded = [g for t in successes for g in _numbers_in_result(t["output"])]
    for value, decimals in stated:
        tol = 0.5 * 10 ** (-decimals) + 1e-9
        ok = any(abs(value - g) <= tol or abs(value - g * 100) <= tol
                 or abs(value * 100 - g) <= tol * 100 for g in grounded)
        if not ok:
            warnings.append(f"number {value:g} in the answer does not appear in any tool result")
    return warnings


# ---------- the loop ----------

def run_agent(question: str, model, max_steps: int = 6) -> dict:
    """Ask the model a question, run its tool calls, and return the answer and trace."""
    messages = [{"role": "user", "content": question}]
    trace: list[dict] = []
    for step in range(1, max_steps + 1):
        turn = model.respond(system=SYSTEM_PROMPT, messages=messages, tools=TOOL_SCHEMAS)
        calls = turn.get("tool_calls") or []
        if not calls:
            answer = turn.get("text") or ""
            return {"answer": answer, "trace": trace, "stopped_reason": "answered",
                    "warnings": check_answer(answer, trace)}
        messages.append({"role": "assistant", "content": turn.get("text") or "",
                         "tool_calls": calls})
        for call in calls:
            outcome = execute_tool(call.get("name", ""), call.get("input"))
            trace.append({"step": step, "tool": call.get("name"), "input": call.get("input"),
                          "ok": outcome["ok"], "output": outcome.get("result"),
                          "error": outcome.get("error")})
            messages.append({"role": "tool", "tool_call_id": call.get("id"),
                             "content": json.dumps(outcome, default=str)})
    return {"answer": "", "trace": trace, "stopped_reason": "max_steps",
            "warnings": [f"stopped after {max_steps} tool steps without a final answer"]}


# ---------- fake model for tests ----------

class FakeModel:
    """Plays back a fixed script of turns. Use it to test the loop without an API."""

    def __init__(self, script: list[dict]):
        self._script = list(script)
        self.turns_seen = 0

    def respond(self, system: str, messages: list, tools: list) -> dict:
        self.turns_seen += 1
        if not self._script:
            raise RuntimeError("FakeModel script exhausted")
        return self._script.pop(0)


def call(name: str, args: dict, call_id: str = "c1") -> dict:
    """Helper: a turn that asks for one tool call."""
    return {"text": None, "tool_calls": [{"id": call_id, "name": name, "input": args}]}


def answer(text: str) -> dict:
    """Helper: a turn that gives a final answer."""
    return {"text": text, "tool_calls": []}
