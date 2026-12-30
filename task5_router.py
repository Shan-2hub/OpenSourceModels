"""Task 5: route invalid or low-confidence local output to the hosted model."""

from __future__ import annotations

import json
import os
from typing import Any

from open_models import (
    InvalidModelOutput,
    ModelError,
    ModelClient,
    TraceWriter,
    parse_json_object,
    quarantine,
)


def _validated_answer(raw: str) -> dict[str, Any]:
    result = parse_json_object(raw, required={"answer", "confidence"}, allowed={"answer", "confidence"})
    if not isinstance(result["answer"], str) or not result["answer"].strip():
        raise InvalidModelOutput("answer must be a non-empty string.")
    confidence = result["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise InvalidModelOutput("confidence must be a number between 0 and 1.")
    return result


def answer_with_fallback(
    prompt: str,
    local_client: ModelClient | None = None,
    hosted_client: ModelClient | None = None,
    confidence_threshold: float | None = None,
) -> dict[str, Any]:
    threshold = confidence_threshold
    if threshold is None:
        threshold = float(os.getenv("FALLBACK_CONFIDENCE_THRESHOLD", "0.65"))
    if not 0 <= threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1.")
    trace = local_client.trace if local_client else TraceWriter("router")
    hosted_trace = hosted_client.trace if hosted_client else trace
    messages = [
        {
            "role": "system",
            "content": 'Return exactly JSON: {"answer": string, "confidence": number from 0 to 1}. No markdown.',
        },
        {"role": "user", "content": prompt},
    ]

    try:
        local_reply = (local_client or ModelClient(trace=trace)).complete(messages, task="router_local")
        local_result = _validated_answer(local_reply.content)
        if local_result["confidence"] >= threshold:
            trace.write({
                "event": "route",
                "selected": "local",
                "confidence": local_result["confidence"],
                "threshold": threshold,
            })
            return {"source": "local", **local_result}
        trace.write({
            "event": "route",
            "selected": "hosted",
            "reason": "low_confidence",
            "confidence": local_result["confidence"],
            "threshold": threshold,
        })
    except ModelError as error:
        if isinstance(error, InvalidModelOutput):
            quarantine(trace, "router_local", str(error))
            reason = "invalid_local_output"
        else:
            reason = "local_call_failed"
        trace.write({"event": "route", "selected": "hosted", "reason": reason})

    hosted_reply = (hosted_client or ModelClient(hosted=True, trace=hosted_trace)).complete(
        messages,
        task="router_hosted_fallback",
    )
    try:
        hosted_result = _validated_answer(hosted_reply.content)
    except InvalidModelOutput as error:
        quarantine(hosted_trace, "router_hosted_fallback", str(error))
        raise
    return {"source": "hosted", **hosted_result}


if __name__ == "__main__":
    print(json.dumps(answer_with_fallback("Why might a local model be slower than a hosted one?"), indent=2))
