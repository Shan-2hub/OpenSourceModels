"""Task 3: a strict prompt-based tool protocol with bounded retries and execution."""

from __future__ import annotations

from typing import Any

from open_models import (
    InvalidModelOutput,
    ModelClient,
    StepLimitExceeded,
    TraceWriter,
    parse_json_object,
    quarantine,
)

MAX_TOOL_HOPS = 3
PROTOCOL = (
    'Reply with exactly one JSON object: {"action":"tool|final","args":{},"answer":""}. '
    'For calculations use action "tool", args {"name":"add","a":number,"b":number}; '
    'to finish use action "final" and a non-empty answer. No markdown.'
)


def _parse_action(raw: str) -> dict[str, Any]:
    action = parse_json_object(raw, required={"action", "args", "answer"}, allowed={"action", "args", "answer"})
    if action["action"] not in {"tool", "final"}:
        raise InvalidModelOutput("action must be tool or final.")
    if not isinstance(action["args"], dict) or not isinstance(action["answer"], str):
        raise InvalidModelOutput("args must be an object and answer must be a string.")
    if action["action"] == "final" and not action["answer"].strip():
        raise InvalidModelOutput("final answer must not be empty.")
    if action["action"] == "tool":
        args = action["args"]
        if set(args) != {"name", "a", "b"} or args["name"] != "add":
            raise InvalidModelOutput("Only the add tool with a and b is allowed.")
        if any(isinstance(args[key], bool) or not isinstance(args[key], (int, float)) for key in ("a", "b")):
            raise InvalidModelOutput("add arguments a and b must be numbers.")
    return action


def run_tool_goal(goal: str, client: ModelClient | None = None) -> str:
    trace = client.trace if client else TraceWriter("tools")
    model = client or ModelClient(trace=trace)
    messages = [
        {"role": "system", "content": PROTOCOL},
        {"role": "user", "content": goal},
    ]
    for hop in range(1, MAX_TOOL_HOPS + 1):
        reply = model.complete(messages, task="tool_calling")
        try:
            action = _parse_action(reply.content)
        except InvalidModelOutput as error:
            quarantine(trace, "tool_calling", str(error))
            messages.append({
                "role": "user",
                "content": f"Invalid tool protocol ({error}). Reply with a valid protocol object.",
            })
            continue
        if action["action"] == "final":
            return action["answer"].strip()
        result = action["args"]["a"] + action["args"]["b"]
        trace.write({
            "event": "tool_execution",
            "tool": "add",
            "hop": hop,
            "status": "ok",
        })
        messages.extend([
            {"role": "assistant", "content": reply.content},
            {"role": "user", "content": f"Tool add result: {result}. Continue or return a final answer."},
        ])
    trace.write({"event": "step_limit", "task_name": "tool_calling", "limit": MAX_TOOL_HOPS})
    raise StepLimitExceeded(f"Tool protocol exceeded {MAX_TOOL_HOPS} hops.")


if __name__ == "__main__":
    print(run_tool_goal("What is 19 plus 23? Use the add tool."))
