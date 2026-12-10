"""One-pass scientific claim labeling using OpenRouter."""

import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import requests
from dotenv import load_dotenv
from jsonschema import validate


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL = "openai/gpt-4o-mini"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = (
    'You are a scientific claim verification system.\n'
    '\n'
    'Your task is to determine whether a given scientific claim is '
    'supported by the content of a provided research paper.\n'
    '\n'
    'The paper is represented as a collection of structured blocks. '
    'Each block contains a unique identifier (`bid`), its type, '
    'section, page number, and textual content.\n'
    '\n'
    '## Instructions\n'
    '\n'
    '1. Examine the entire provided paper and independently identify '
    'the blocks containing evidence relevant to the claim.\n'
    '2. Carefully compare the claim with the reported experimental '
    'results, numerical values, theoretical findings, assumptions, and '
    'limitations.\n'
    '3. Pay particular attention to quantifiers, comparison '
    'directions, datasets, metrics, experimental conditions, and the '
    'scope of the claim.\n'
    '4. Assign exactly one of the following verdicts:\n'
    '\n'
    '- `warranted`: The evidence supports the claim as stated.\n'
    '- `overclaimed`: The evidence supports a weaker or narrower '
    'conclusion than the claim as stated.\n'
    '- `contradicted`: The evidence directly contradicts the claim.\n'
    '- `insufficient`: The available paper does not contain sufficient '
    'evidence to support or contradict the claim.\n'
    '\n'
    '## Evidence selection\n'
    '\n'
    '- Use only evidence from the provided paper.\n'
    '- Do not use external knowledge to justify your verdict.\n'
    '- Reference evidence exclusively through existing block '
    'identifiers (`bid`).\n'
    '- Select only relevant blocks that provide substantive evidence '
    'for your decision.\n'
    '- Consider both supporting and conflicting evidence.\n'
    '- Do not treat the original statement of the claim as sufficient '
    'evidence of its correctness.\n'
    '- Never invent block identifiers, numerical results, or '
    'experimental findings.\n'
    '- If no sufficient evidence is available, an empty evidence list '
    'is acceptable.\n'
    '\n'
    '## Confidence\n'
    '\n'
    'Provide a confidence score between 0 and 1 representing your '
    'estimated confidence in the correctness of the assigned verdict, '
    'rather than the degree to which the claim is supported.\n'
    '\n'
    '## Issue tags\n'
    '\n'
    'Identify the types of issues affecting the claim using the '
    'allowed issue tags. Return an empty list if no applicable issues '
    'are identified.\n'
    '\n'
    '## Output format\n'
    '\n'
    'Return exactly one valid JSON object with the following fields:\n'
    '{\n'
    '    "verdict": "warranted | overclaimed | contradicted | '
    'insufficient",\n'
    '    "confidence": 0.0,\n'
    '    "predicted_eids": [],\n'
    '    "issue_tags": [],\n'
    '    "rationale_short": ""\n'
    '}\n'
    '\n'
    'The `rationale_short` field must contain a concise, '
    'evidence-based explanation of the verdict, including relevant '
    'numerical values and experimental conditions where applicable.\n'
    '\n'
    'Do not return Markdown, code fences, additional fields, or any '
    'text outside the JSON object.\n'
)


def prediction_schema():
    """Return the teacher's prediction schema without the CLI instance ID."""
    path = PROJECT_ROOT / "schemas/prediction.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    schema["required"].remove("instance_id")
    del schema["properties"]["instance_id"]
    return schema


def validate_prediction(prediction, blocks):
    """Validate the answer and restrict references to supplied blocks."""
    validate(instance=prediction, schema=prediction_schema())
    if not math.isfinite(prediction["confidence"]):
        raise ValueError("Confidence must be finite.")
    unknown_ids = set(prediction["predicted_eids"]) - {
        block["bid"] for block in blocks
    }
    if unknown_ids:
        raise ValueError(f"Unknown evidence block IDs: {sorted(unknown_ids)}")


def write_log(path, record):
    """Append an agent event, or write a standalone baseline request log."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, ensure_ascii=False, allow_nan=False)
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    mode = "a" if path.suffix == ".jsonl" else "w"
    with path.open(mode, encoding="utf-8") as output:
        output.write(text + "\n")


def call_llm(system_prompt, user_prompt, *, model, max_tokens,
             log_path, metadata=None, usage_records=None):
    """Make one JSON request; record actual usage even for invalid answers.

    Retry rate limits up to three times with exponential backoff and jitter.
    Output costs already include reasoning tokens. Missing cost data remains
    unknown in the log and raises an error rather than inventing a price.
    ``spent`` is upstream input/output
    cost; ``cost_usd`` is the separately reported OpenRouter charge.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Set OPENROUTER_API_KEY in .env or the environment.")
    request_payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "provider": {"allow_fallbacks": True},
    }
    provider = os.getenv("OPENROUTER_PROVIDER")
    if provider:
        request_payload["provider"] = {
            "only": [provider], "allow_fallbacks": False,
        }
    record = {
        **(metadata or {}),
        "event": "llm_call",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "request": request_payload,
        "input_tokens": None,
        "output_tokens": None,
        "reasoning_tokens": None,
        "cost_usd": None,
        "spent": None,
        "llm_calls": 1,
        "attempts": [],
        "status": "started",
    }
    started_at = time.perf_counter()
    try:
        for attempt in range(3):
            attempt_started = time.perf_counter()
            try:
                response = requests.post(
                    API_URL,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=request_payload,
                    timeout=(10, 180),
                )
                response_data = response.json()
            except Exception as error:
                record["attempts"].append({
                    "attempt": attempt + 1,
                    "latency_seconds": time.perf_counter() - attempt_started,
                    "error": type(error).__name__,
                })
                raise
            error_data = response_data.get("error") or {}
            provider_error = error_data.get("metadata") or {}
            record["attempts"].append({
                "attempt": attempt + 1,
                "http_status": response.status_code,
                "latency_seconds": time.perf_counter() - attempt_started,
                "provider": response_data.get("provider"),
                "served_model": response_data.get("model"),
                "error": error_data or None,
            })
            record["http_status"] = response.status_code
            record["response"] = response_data
            if response.status_code != 429 or attempt == 2:
                break
            delay = 2 ** (attempt + 1) + random.uniform(0, 0.5)
            record["attempts"][-1]["retry_delay_seconds"] = delay
            time.sleep(delay)
        usage = record["response"].get("usage") or {}
        details = usage.get("cost_details") or {}
        input_cost = details.get("upstream_inference_prompt_cost")
        output_cost = details.get("upstream_inference_completions_cost")
        record.update(
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            reasoning_tokens=(usage.get("completion_tokens_details") or {})
            .get("reasoning_tokens"),
            cost_usd=usage.get("cost"),
            cost_source="api_usage_cost",
        )
        if input_cost is not None and output_cost is not None:
            record["spent"] = (input_cost, output_cost)
        response.raise_for_status()
        if "error" in record["response"]:
            raise ValueError("OpenRouter returned an error; see request log.")
        if record["spent"] is None or record["cost_usd"] is None:
            raise ValueError("API response is missing actual cost data.")
        choice = record["response"]["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError("Model response did not finish normally.")
        answer = json.loads(choice["message"]["content"])
        if not isinstance(answer, dict):
            raise ValueError("Expected a JSON object from the model.")
        record["status"] = "success"
        return answer, record
    except Exception as error:
        record["status"] = "error"
        record["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        record["latency_seconds"] = time.perf_counter() - started_at
        record["provider"] = record.get("attempts", [{}])[-1].get("provider")
        record["served_model"] = record.get("attempts", [{}])[-1].get(
            "served_model"
        )
        if usage_records is not None:
            usage_records.append(record)
        write_log(log_path, record)


def run_llm_labeling(article_path, claim, *, model=None, max_tokens=2048):
    """Label a claim using the whole article and one paid request."""
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("claim must be a non-empty string.")
    article_path = Path(article_path)
    if not article_path.is_absolute():
        article_path = PROJECT_ROOT / article_path
    article_text = article_path.read_text(encoding="utf-8")
    article = json.loads(article_text)
    tags = prediction_schema()["properties"]["issue_tags"]["items"]["enum"]
    system_prompt = SYSTEM_PROMPT + "\nAllowed issue tags: " + ", ".join(tags)
    user_prompt = f"""<article>
{article_text}
</article>

<claim>
{claim}
</claim>

Verify the claim using the provided article.
"""
    log_path = PROJECT_ROOT / "logs" / f"baseline_{uuid4().hex}.json"
    prediction, record = call_llm(
        system_prompt, user_prompt, model=model or MODEL,
        max_tokens=max_tokens, log_path=log_path,
        metadata={"article_path": str(article_path)},
    )
    try:
        validate_prediction(prediction, article["blocks"])
    except Exception as error:
        record.update(status="error", validation_error=str(error))
        write_log(log_path, record)
        raise
    return {**prediction, "spent": tuple(record["spent"])}
