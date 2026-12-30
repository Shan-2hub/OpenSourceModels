"""Task 1: call a local Ollama model through its OpenAI-compatible endpoint."""

from __future__ import annotations

from open_models import InvalidModelOutput, ModelClient, TraceWriter


def ask_local(prompt: str, client: ModelClient | None = None) -> str:
    trace = client.trace if client else TraceWriter("local")
    model = client or ModelClient(trace=trace)
    reply = model.complete(
        [{"role": "user", "content": prompt}],
        task="local_inference",
    )
    answer = reply.content.strip()
    if not answer:
        trace.write({"event": "quarantined_output", "task_name": "local_inference", "reason": "empty"})
        raise InvalidModelOutput("Local model returned an empty response.")
    return answer


if __name__ == "__main__":
    print(ask_local("In one sentence, explain what an open-weight model is."))
