import asyncio
import json

import httpx
import pytest

from llm_group_control.models import APIError, OpenRouterClient

KEY = "sk-or-test-key-not-real"


def make_client(monkeypatch, handler, slug="anthropic/claude-haiku-5.5", **kw):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setattr("llm_group_control.models.OpenRouterClient._backoff", lambda self, a, r: asyncio.sleep(0))
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenRouterClient("m", slug, {"reasoning": {"effort": "low"}, "max_tokens": 100}, http=http, **kw)


OK = {"id": "gen-1", "provider": "Anthropic", "choices": [{"finish_reason": "tool_calls", "message": {
    "content": "", "reasoning": "thinking...", "reasoning_details": [{"type": "reasoning.text", "text": "thinking..."}],
    "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "ask_human", "arguments": "{\"message\": \"hi\"}"}}]}}],
      "usage": {"prompt_tokens": 1200, "completion_tokens": 40, "cost": 0.00014, "prompt_tokens_details": {"cached_tokens": 1000}}}


def test_request_body_and_parsing(monkeypatch):
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        seen["auth"] = req.headers["authorization"]
        return httpx.Response(200, json=OK)

    c = make_client(monkeypatch, handler)
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "u2"}]
    comp = asyncio.run(c.complete(msgs, [{"type": "function", "function": {"name": "ask_human", "parameters": {}}}]))
    b = seen["body"]
    assert b["model"] == "anthropic/claude-haiku-5.5" and b["reasoning"] == {"effort": "low"} and b["usage"] == {"include": True}
    assert "temperature" not in b
    assert b["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert b["messages"][-1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert msgs[0]["content"] == "sys"      # caller's history not mutated
    assert comp.tool_calls[0]["function"]["name"] == "ask_human"
    assert comp.message["reasoning_details"] and comp.cost == pytest.approx(0.00014)
    assert comp.usage["cached_tokens"] == 1000
    assert KEY not in json.dumps(comp.request) and KEY not in json.dumps(comp.message)
    assert seen["auth"] == f"Bearer {KEY}"


def test_no_cache_control_for_openai(monkeypatch):
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=OK)

    c = make_client(monkeypatch, handler, slug="openai/gpt-6-luna")
    asyncio.run(c.complete([{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}], None))
    assert seen["body"]["messages"][0]["content"] == "sys"


def test_retry_then_success(monkeypatch):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(200, json=OK)

    comp = asyncio.run(make_client(monkeypatch, handler).complete([{"role": "user", "content": "u"}], None))
    assert comp.attempts == 3


def test_error_in_body_is_retried_then_fails(monkeypatch):
    c = make_client(monkeypatch, lambda req: httpx.Response(200, json={"error": {"message": "upstream"}}), max_retries=2)
    with pytest.raises(APIError):
        asyncio.run(c.complete([{"role": "user", "content": "u"}], None))


def test_non_retryable_400(monkeypatch):
    c = make_client(monkeypatch, lambda req: httpx.Response(400, text="bad request"))
    with pytest.raises(APIError, match="HTTP 400"):
        asyncio.run(c.complete([{"role": "user", "content": "u"}], None))


def test_missing_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(APIError):
        OpenRouterClient("m", "openai/gpt-6-luna")


@pytest.mark.parametrize("status", [401, 402, 403])
def test_account_errors_are_fatal(monkeypatch, status):
    from llm_group_control.models import FatalAPIError
    c = make_client(monkeypatch, lambda req: httpx.Response(status, text="API key expired."))
    with pytest.raises(FatalAPIError):
        asyncio.run(c.complete([{"role": "user", "content": "u"}], None))


def test_check_key_never_returns_key(monkeypatch):
    from llm_group_control import models
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setattr(models.httpx, "get", lambda *a, **k: httpx.Response(401, text=f"expired {KEY}"))
    ok, msg = models.check_key()
    assert not ok and KEY not in msg and "401" in msg
