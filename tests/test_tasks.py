import json
from types import SimpleNamespace

import httpx
import pytest
from openai import APITimeoutError

import open_models
from open_models import (
    BudgetExceeded,
    InvalidModelOutput,
    ModelClient,
    ModelError,
    ModelReply,
    TraceWriter,
)
from task1_local import ask_local
from task2_json import generate_json
from task3_tools import run_tool_goal
from task4_benchmark import PROMPTS, benchmark, quality_score
from task5_router import answer_with_fallback


class FakeClient:
    def __init__(self, replies, trace):
        self.replies = iter(replies)
        self.trace = trace
        self.calls = 0

    def complete(self, messages, *, task, max_tokens=None, max_attempts=3):
        self.calls += 1
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return ModelReply(reply, "fake-model", 10, 5, 0.1)


def test_local_inference_success_and_empty_output_quarantine(tmp_path):
    trace = TraceWriter("local", tmp_path)
    assert ask_local("Explain local inference.", FakeClient(["Runs on-device."], trace)) == "Runs on-device."

    with pytest.raises(InvalidModelOutput):
        ask_local("Explain local inference.", FakeClient(["  "], trace))


def test_json_generation_accepts_valid_and_retries_invalid_output(tmp_path):
    trace = TraceWriter("json", tmp_path)
    client = FakeClient(["not json", '{"answer":"quantised weights","confidence":0.9}'], trace)

    assert generate_json("Explain quantisation.", client) == {
        "answer": "quantised weights",
        "confidence": 0.9,
    }
    assert client.calls == 2
    records = [json.loads(line) for line in (tmp_path / "json.jsonl").read_text().splitlines()]
    assert any(record["event"] == "quarantined_output" for record in records)


def test_json_generation_rejects_invalid_output_after_retry(tmp_path):
    client = FakeClient(["{}", "{}"], TraceWriter("json", tmp_path))

    with pytest.raises(InvalidModelOutput):
        generate_json("Return JSON.", client)
    records = [json.loads(line) for line in (tmp_path / "json.jsonl").read_text().splitlines()]
    assert any(record["event"] == "step_limit" for record in records)


def test_tool_protocol_executes_allowlisted_tool_then_finishes(tmp_path):
    trace = TraceWriter("tools", tmp_path)
    client = FakeClient([
        '{"action":"tool","args":{"name":"add","a":19,"b":23},"answer":""}',
        '{"action":"final","args":{},"answer":"42"}',
    ], trace)

    assert run_tool_goal("What is 19 plus 23?", client) == "42"
    assert client.calls == 2


def test_tool_protocol_quarantines_bad_tool_and_enforces_hop_limit(tmp_path):
    trace = TraceWriter("tools", tmp_path)
    client = FakeClient(["not json"] * 3, trace)

    with pytest.raises(open_models.StepLimitExceeded):
        run_tool_goal("Calculate something.", client)
    records = [json.loads(line) for line in (tmp_path / "tools.jsonl").read_text().splitlines()]
    assert any(record["event"] == "quarantined_output" for record in records)
    assert any(record["event"] == "step_limit" for record in records)


def test_benchmark_measures_all_twenty_prompts_for_both_providers(tmp_path, monkeypatch):
    monkeypatch.delenv("HOSTED_INPUT_USD_PER_1M", raising=False)
    monkeypatch.delenv("HOSTED_OUTPUT_USD_PER_1M", raising=False)
    local = FakeClient(["4" for _ in PROMPTS], TraceWriter("benchmark", tmp_path))
    hosted = FakeClient(["4" for _ in PROMPTS], TraceWriter("benchmark", tmp_path))

    report = benchmark(local, hosted)

    assert report["prompt_count"] == 20
    assert len(report["rows"]) == 40
    assert report["summary"]["local"]["successes"] == 20
    assert report["summary"]["hosted"]["estimated_cost_usd"] is None
    assert quality_score("The result is 14.", ["4"]) == 0.0


def test_benchmark_records_provider_failure_without_counting_it_as_success(tmp_path):
    local = FakeClient([ModelError("offline"), *("4" for _ in PROMPTS[1:])], TraceWriter("benchmark", tmp_path))
    hosted = FakeClient(["4" for _ in PROMPTS], TraceWriter("benchmark", tmp_path))

    report = benchmark(local, hosted)

    assert report["summary"]["local"]["successes"] == 19
    assert report["rows"][0]["status"] == "error"
    assert report["summary"]["hosted"]["successes"] == 20


def test_fallback_router_uses_local_when_confident_and_hosted_when_not(tmp_path):
    local_trace = TraceWriter("router", tmp_path)
    hosted_trace = TraceWriter("router", tmp_path)
    confident = FakeClient(['{"answer":"local result","confidence":0.9}'], local_trace)
    unused_hosted = FakeClient(['{"answer":"hosted result","confidence":0.8}'], hosted_trace)
    assert answer_with_fallback("Question?", confident, unused_hosted)["source"] == "local"
    assert unused_hosted.calls == 0

    low_confidence = FakeClient(['{"answer":"uncertain","confidence":0.2}'], local_trace)
    hosted = FakeClient(['{"answer":"verified","confidence":0.95}'], hosted_trace)
    assert answer_with_fallback("Question?", low_confidence, hosted)["source"] == "hosted"
    assert hosted.calls == 1


def test_fallback_router_routes_invalid_local_output_and_rejects_invalid_hosted(tmp_path):
    trace = TraceWriter("router", tmp_path)
    local = FakeClient(["invalid"], trace)
    hosted = FakeClient(['{"answer":"hosted answer","confidence":0.9}'], trace)
    assert answer_with_fallback("Question?", local, hosted)["answer"] == "hosted answer"

    with pytest.raises(InvalidModelOutput):
        answer_with_fallback("Question?", FakeClient(["bad"], trace), FakeClient(["bad"], trace))


def test_model_client_rejects_over_budget_without_api_call(tmp_path):
    client = ModelClient(trace=TraceWriter("budget", tmp_path), max_input_tokens=1)
    client._client.chat.completions.create = lambda **kwargs: pytest.fail("API should not be called")

    with pytest.raises(BudgetExceeded):
        client.complete([{"role": "user", "content": "a much longer prompt"}], task="budget_check")


def test_model_client_retries_timeouts_and_logs_timeout_and_step_limit(tmp_path):
    client = ModelClient(
        trace=TraceWriter("timeout", tmp_path),
        sleep=lambda _: None,
    )
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    calls = {"count": 0}

    def timeout(**kwargs):
        calls["count"] += 1
        raise APITimeoutError(request=request)

    client._client.chat.completions.create = timeout
    with pytest.raises(ModelError):
        client.complete([{"role": "user", "content": "hello"}], task="timeout_check")

    assert calls["count"] == 3
    records = [json.loads(line) for line in (tmp_path / "timeout.jsonl").read_text().splitlines()]
    assert sum(record.get("status") == "timeout" for record in records) == 3
    assert any(record["event"] == "retry_scheduled" for record in records)
    assert any(record["event"] == "step_limit" for record in records)
