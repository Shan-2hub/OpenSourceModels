# Topic 16 — Implement Open Source Models in Code

Five small runnable exercises: local Ollama serving, prompt-constrained JSON, a strict tool shim, a 20-prompt benchmark, and a confidence/validation fallback router. No model output is returned before validation.

## Setup

Requirements: Python 3.10+ and Ollama. From this folder:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b-instruct
ollama serve
```

In another terminal, edit `.env` and set `OPENAI_API_KEY` to use hosted calls. It is blank by default and ignored by Git. `HOSTED_BASE_URL`/`HOSTED_MODEL` can be changed for a compatible hosted service. Optional `HOSTED_INPUT_USD_PER_1M` and `HOSTED_OUTPUT_USD_PER_1M` rates enable cost estimates; costs are reported as unknown when those rates are omitted. No API key is needed for local-only exercises. The SDK request timeout, input/output budgets, fallback threshold, models, and trace destination are configurable in `.env`.

## Run each task

```powershell
python task1_local.py
python task2_json.py
python task3_tools.py
python task4_benchmark.py
python task5_router.py
```

Task 4 requires a running local server and hosted credentials; it measures 20 fixed prompts on each endpoint and writes `benchmark_results.json`. It reports latency, completion tokens/second, a simple expected-answer match rate, and estimated cost (not a provider invoice). Task 5 requires hosted credentials if the local answer is invalid, below the configured confidence threshold, or the local call fails.

## Tests and trace evidence

```powershell
python -m pytest -q
```

Latest offline test run:

```text
11 passed
```

The tests use deterministic fake replies; they do not claim to have contacted Ollama or a hosted model. `traces/local.json`, `traces/json.json`, `traces/tools.json`, and `traces/guardrails.json` are explicitly labeled automated-test fixtures, not live inference evidence. Actual runs append structured, prompt-free records to `traces/<task>.jsonl`. Logs record attempts, timeout/retry events, budget rejection, validation quarantine, tool execution, routing decisions, and step limits. Request contents and credentials are not written to traces.

Guardrails are shared across tasks: each request has a timeout, three capped attempts with exponential backoff for transient API errors, a conservative preflight input-token estimate, a capped output-token limit, and structured traces. JSON generation retries once after invalid output; the tool protocol stops after three hops. Tool names/arguments are allowlisted, and malformed responses are quarantined. The benchmark records individual failures instead of presenting them as successful measurements.

## Reflection

The project uses Ollama’s OpenAI-compatible endpoint so local inference is exercised through the same SDK shape as hosted inference. Keeping endpoint/model configuration in environment variables makes the examples easy to run with other compatible services and keeps credentials out of source. The shared client centralizes timeouts, retry policy, token budgeting, usage collection, and traces; individual tasks remain small and demonstrate their main technique directly.

For JSON output, a system prompt describes a narrow object grammar and a strict parser enforces required keys, types, confidence bounds, and absence of extra keys. Invalid output is quarantined and gets one repair attempt. This does not claim formal grammar decoding: it provides prompt-level constraints plus runtime validation for a model without native structured output. The tool shim applies the same principle to a JSON action protocol, validates tool arguments against an allowlist, and caps the loop so malformed or repetitive model behavior cannot run indefinitely.

The benchmark evaluates a reproducible set of 20 short questions on each provider. It records per-call latency and token throughput, scores exact expected-answer matches, and estimates hosted cost only when pricing rates are configured. This quality score is intentionally transparent and lightweight; it is not a substitute for human evaluation. The fallback router validates both local and hosted output and switches providers on low confidence, malformed output, or local-call failure.

Offline tests cover success paths, malformed responses, retry and hop limits, budget rejection, timeout reporting, benchmark row counts, and fallback selection. Live model latency, answer quality, and hosted cost vary by hardware, model version, network, and provider pricing; no live results are fabricated in this repository. For a stronger submission, run the scripts against the chosen models, preserve their generated JSONL traces and benchmark report, and record a short demonstration of those runs. One limitation is that the preflight token estimate is approximate; a tokenizer-specific estimate would be more precise. Improvements could include a broader domain-specific benchmark, human-scored answer quality, richer model metadata, and comparison across quantization levels.

## Submission notes

The scripts, tests, configuration template, test-fixture traces, and setup instructions are included. A public GitHub repository and Loom/YouTube demo are external submission steps and cannot be published or recorded by these scripts; add your own live execution traces/results and video link before submitting.
