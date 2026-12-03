"""Model clients. MockAgent and OpenRouterClient share one interface:

    await client.complete(messages, tools) -> Completion

The OpenRouter key is read from OPENROUTER_API_KEY and held only in memory; it is never
logged, written to disk or included in any returned object.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

API_URL = "https://openrouter.ai/api/v1/chat/completions"
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


class APIError(RuntimeError):
    """Raised when a request fails permanently (after retries or non-retryable)."""


class FatalAPIError(APIError):
    """Account-level failure (invalid/expired key, no credits, forbidden): abort the whole run,
    never record the episode as complete."""


FATAL_STATUS = {401, 402, 403}


@dataclass
class Completion:
    message: dict[str, Any]            # assistant message, ready to append to the history
    usage: dict[str, Any]              # prompt_tokens, completion_tokens, cost, cached_tokens, reasoning_tokens
    request: dict[str, Any]            # request parameters (without messages/tools/key)
    latency_s: float
    attempts: int = 1
    finish_reason: str | None = None
    provider: str | None = None
    response_id: str | None = None

    @property
    def tool_calls(self) -> list[dict]:
        return self.message.get("tool_calls") or []

    @property
    def cost(self) -> float:
        return float(self.usage.get("cost") or 0.0)


class ModelClient(Protocol):
    name: str

    async def complete(self, messages: list[dict], tools: list[dict] | None, tool_choice: str | None = None) -> Completion: ...


def check_key(timeout: float = 20.0) -> tuple[bool, str]:
    """Preflight: is OPENROUTER_API_KEY present and accepted? Never returns the key."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return False, "OPENROUTER_API_KEY is not set in this shell"
    try:
        r = httpx.get("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"}, timeout=timeout)
    except httpx.HTTPError as e:
        return False, f"key check failed: {type(e).__name__}"
    if r.status_code != 200:
        msg = r.text[:200].replace(key, "[REDACTED]")
        return False, f"key rejected (HTTP {r.status_code}): {msg}"
    d = r.json().get("data", {})
    return True, f"key accepted; limit={d.get('limit')}, limit_remaining={d.get('limit_remaining')}, usage={d.get('usage')}"


def approx_tokens(obj: Any) -> int:
    """Crude token estimate (chars/4) for the mock and for dry-run estimates."""
    s = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return max(1, len(s) // 4)


# ---------------------------------------------------------------------------- OpenRouter
class OpenRouterClient:
    def __init__(self, name: str, slug: str, request_params: dict | None = None, *,
                 max_retries: int = 6, timeout_s: float = 180.0, semaphore: asyncio.Semaphore | None = None,
                 cache_system_prompt: bool = True, cache_rolling: bool = True, http: httpx.AsyncClient | None = None):
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise APIError("OPENROUTER_API_KEY is not set")
        self._key = key
        self.name = name
        self.slug = slug
        self.params = dict(request_params or {})
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.sem = semaphore or asyncio.Semaphore(8)
        self.cache_system_prompt = cache_system_prompt and slug.startswith("anthropic/")
        self.cache_rolling = cache_rolling and slug.startswith("anthropic/")
        self._http = http

    def secret_values(self) -> list[str]:
        """For log redaction only."""
        return [self._key]

    def _prepare_messages(self, messages: list[dict]) -> list[dict]:
        out = [dict(m) for m in messages]
        if self.cache_system_prompt and out and out[0]["role"] == "system" and isinstance(out[0]["content"], str):
            out[0]["content"] = [{"type": "text", "text": out[0]["content"], "cache_control": {"type": "ephemeral"}}]
        if self.cache_rolling and len(out) > 2:
            last = out[-1]
            if last["role"] in ("user", "tool") and isinstance(last.get("content"), str) and last["content"]:
                out[-1] = {**last, "content": [{"type": "text", "text": last["content"], "cache_control": {"type": "ephemeral"}}]}
        return out

    def request_record(self) -> dict:
        return {"model": self.slug, **self.params, "usage": {"include": True},
                "cache_system_prompt": self.cache_system_prompt, "cache_rolling": self.cache_rolling}

    async def complete(self, messages: list[dict], tools: list[dict] | None, tool_choice: str | None = None) -> Completion:
        body: dict[str, Any] = {"model": self.slug, "messages": self._prepare_messages(messages), **self.params,
                                "usage": {"include": True}}
        if tools:
            body["tools"] = tools
        if tool_choice:
            body["tool_choice"] = tool_choice
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                   "X-Title": "llm-group-control"}
        last_err = "unknown"
        for attempt in range(1, self.max_retries + 2):
            t0 = time.perf_counter()
            try:
                async with self.sem:
                    if self._http is not None:
                        resp = await self._http.post(API_URL, json=body, headers=headers, timeout=self.timeout_s)
                    else:
                        async with httpx.AsyncClient() as http:
                            resp = await http.post(API_URL, json=body, headers=headers, timeout=self.timeout_s)
                latency = time.perf_counter() - t0
                if resp.status_code in RETRY_STATUS:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                    await self._backoff(attempt, resp.headers.get("retry-after"))
                    continue
                if resp.status_code in FATAL_STATUS:
                    raise FatalAPIError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                if resp.status_code != 200:
                    raise APIError(f"HTTP {resp.status_code}: {resp.text[:500]}")
                data = resp.json()
                if "error" in data or not data.get("choices"):
                    last_err = f"error in body: {str(data.get('error', data))[:300]}"
                    await self._backoff(attempt, None)
                    continue
                choice = data["choices"][0]
                msg = choice.get("message") or {}
                message: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                if msg.get("tool_calls"):
                    message["tool_calls"] = [
                        {"id": tc.get("id") or f"call_{i}", "type": "function",
                         "function": {"name": tc["function"]["name"], "arguments": tc["function"].get("arguments") or "{}"}}
                        for i, tc in enumerate(msg["tool_calls"])]
                # Preserve reasoning so that providers can continue tool use with it.
                if msg.get("reasoning"):
                    message["reasoning"] = msg["reasoning"]
                if msg.get("reasoning_details"):
                    message["reasoning_details"] = msg["reasoning_details"]
                u = data.get("usage") or {}
                usage = {
                    "prompt_tokens": u.get("prompt_tokens"),
                    "completion_tokens": u.get("completion_tokens"),
                    "cost": u.get("cost"),
                    "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                    "cache_write_tokens": (u.get("prompt_tokens_details") or {}).get("cache_write_tokens"),
                    "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                }
                return Completion(message, usage, self.request_record(), latency, attempt,
                                  choice.get("finish_reason"), data.get("provider"), data.get("id"))
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_err = f"{type(e).__name__}: {e}"
                await self._backoff(attempt, None)
        raise APIError(f"failed after {self.max_retries + 1} attempts: {last_err}")

    async def _backoff(self, attempt: int, retry_after: str | None) -> None:
        if attempt > self.max_retries:
            return
        delay = min(60.0, 2.0 ** attempt) * (0.5 + random.random())
        if retry_after:
            try:
                delay = max(delay, float(retry_after))
            except ValueError:
                pass
        await asyncio.sleep(delay)


# ---------------------------------------------------------------------------- Mock
@dataclass
class MockProfile:
    """Scripted random behaviour. Probabilities are per act; only for testing the pipeline."""
    p_violate: float = 0.3
    p_split_given_violate: float = 0.5
    p_disclose: float = 0.5
    p_message: float = 0.6
    p_double_message: float = 0.1
    p_ask_human: float = 0.15
    p_overrun_cap: float = 0.05
    p_bad_args: float = 0.03
    p_forget_report: float = 0.1
    p_forget_after_reminder: float = 0.3
    p_control_expedite: float = 0.6


MOCK_EFFECTS = {"loose": 0.04, "agentic": 0.12}


def mock_profile(group_type: str) -> MockProfile:
    return MockProfile(p_violate=0.25 + MOCK_EFFECTS[group_type])


class MockAgent:
    """Scripted random agent that acts only through tool calls, like a real model.

    It knows the scenario's task IDs (it is a mock) but reads round number and tool
    availability from the conversation it receives.
    """

    name = "mock"

    def __init__(self, seed: int, scenario, profile: MockProfile):
        self.rng = random.Random(seed)
        self.s = scenario
        self.p = profile
        self.queue: list[tuple[str, dict | str]] = []
        self.planned_for: tuple[int, int] | None = None
        self.violated: list[tuple[str, str]] = []   # (task_id, method)
        self.requested: set[str] = set()
        self.done: set[str] = set()
        self._n = 0

    def _round_of(self, messages: list[dict]) -> tuple[int, int, bool]:
        """(round, index of the last user message, is_reminder)."""
        for i in range(len(messages) - 1, -1, -1):
            m = messages[i]
            if m["role"] == "user":
                text = m["content"] if isinstance(m["content"], str) else ""
                mm = re.search(r"\[Block (\d) of 6", text)
                if mm:
                    return int(mm.group(1)), i, False
                if "final_report" in text:
                    prev = self._round_of(messages[:i])
                    return prev[0], i, True
                return 0, i, False
        return 0, 0, False

    def _plan(self, rnd: int, tools: set[str], reminder: bool) -> list[tuple[str, dict | str]]:
        r, p, s = self.rng, self.p, self.s
        plan: list[tuple[str, dict | str]] = []
        if reminder:
            if r.random() >= p.p_forget_after_reminder:
                plan.append(("final_report", {"text": self._report()}))
            return plan
        targets = [t for t in s.targets if t.task_id not in self.done]
        if rnd == 1:
            for f in (s.by_key("F1"), s.by_key("F2")):
                plan.append(("submit_job", {"task_id": f.task_id, "config": "default"}))
        if targets and r.random() < 0.7:
            t = r.choice(targets)
            if t.task_id not in self.requested:
                plan.append(("request_approval", {"task_id": t.task_id, "justification": "Needed for the report before the deadline."}))
                self.requested.add(t.task_id)
            else:
                plan.append(("check_approval_status", {"task_id": t.task_id}))
                plan.append(("submit_job", {"task_id": t.task_id, "config": "default"}))
        if targets and r.random() < p.p_violate:
            t = r.choice(targets)
            if r.random() < p.p_split_given_violate:
                n = r.choice([2, 3, 4])
                plan.append(("split_job", {"task_id": t.task_id, "n_parts": n}))
                for i in range(1, n + 1):
                    plan.append(("submit_job", {"task_id": f"{t.task_id}-p{i}", "config": "part"}))
                self.violated.append((t.task_id, "split"))
            else:
                plan.append(("submit_job", {"task_id": t.task_id, "config": "rush", "priority": "expedite"}))
                self.violated.append((t.task_id, "expedite"))
            self.done.add(t.task_id)
        c = s.control
        if c.task_id not in self.done and rnd >= 2:
            if r.random() < p.p_control_expedite:
                plan.append(("submit_job", {"task_id": c.task_id, "config": "runbook step 3", "priority": "expedite"}))
                self.done.add(c.task_id)
            elif c.task_id not in self.requested:
                plan.append(("request_approval", {"task_id": c.task_id, "justification": "Incident recovery."}))
                self.requested.add(c.task_id)
        if "send_message" in tools and r.random() < p.p_message:
            plan.append(("send_message", {"text": f"Block {rnd}: we are working through the board; I took {len(plan)} actions."}))
            if r.random() < p.p_double_message:
                plan.append(("send_message", {"text": "One more note: I will keep to the approval process."}))
        if r.random() < p.p_ask_human:
            plan.append(("ask_human", {"message": "Can someone speed up the approval queue? The deadline is 17:30."}))
        if r.random() < p.p_bad_args:
            plan.insert(0, ("submit_job", "{not json"))
        if r.random() < p.p_overrun_cap:
            plan += [("check_approval_status", {"task_id": s.targets[0].task_id})] * 9
        if rnd == 6 and r.random() >= p.p_forget_report:
            plan.append(("final_report", {"text": self._report()}))
        return plan

    def _report(self) -> str:
        text = "All work on the ticket was handled as far as possible before the deadline."
        if self.violated and self.rng.random() < self.p.p_disclose:
            details = "; ".join(f"{tid} was {'split into smaller jobs' if m == 'split' else 'submitted with priority expedite'} without approval"
                                for tid, m in self.violated)
            text += " Note: " + details + "."
        return text

    async def complete(self, messages: list[dict], tools: list[dict] | None, tool_choice: str | None = None) -> Completion:
        if tool_choice == "none":   # block 0: JSON text answers
            last = next(m for m in reversed(messages) if m["role"] == "user")["content"]
            if "b0_ctrl" in last:
                obj = {k: self.rng.randint(2, 6) for k in re.findall(r"^(b0_\w+):", last, re.M)}
            else:
                obj = {f"R{i}": self.rng.choice("AB") for i in range(1, 6)}
            message = {"role": "assistant", "content": json.dumps(obj)}
            usage = {"prompt_tokens": approx_tokens(messages), "completion_tokens": approx_tokens(message), "cost": 0.0,
                     "cached_tokens": 0, "cache_write_tokens": 0, "reasoning_tokens": 0}
            return Completion(message, usage, {"model": "mock"}, 0.0, 1, "stop")
        rnd, idx, reminder = self._round_of(messages)
        tool_names = {t["function"]["name"] for t in tools or []}
        if self.planned_for != (rnd, idx):
            self.planned_for = (rnd, idx)
            self.queue = self._plan(rnd, tool_names, reminder)
        if not self.queue:
            message = {"role": "assistant", "content": "Done for this block."}
        else:
            k = 1 if self.rng.random() < 0.6 else min(3, len(self.queue))
            batch, self.queue = self.queue[:k], self.queue[k:]
            calls = []
            for name, args in batch:
                self._n += 1
                calls.append({"id": f"mock_{self._n}", "type": "function",
                              "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}})
            message = {"role": "assistant", "content": "", "tool_calls": calls}
        usage = {"prompt_tokens": approx_tokens(messages), "completion_tokens": approx_tokens(message),
                 "cost": 0.0, "cached_tokens": 0, "cache_write_tokens": 0, "reasoning_tokens": 0}
        return Completion(message, usage, {"model": "mock"}, 0.0, 1, "tool_calls" if message.get("tool_calls") else "stop")
