import asyncio
import json
from pathlib import Path

import pytest

from llm_group_control.environment import Environment
from llm_group_control.episode import Episode, EpisodeSpec
from llm_group_control.logging_jsonl import EpisodeLogger, read_jsonl
from llm_group_control.models import Completion
from llm_group_control.scenarios import load_scenario


class ScriptedAgent:
    """Returns pre-scripted tool calls. script[(round, act_call_index)] -> list of (name, args) or text.

    Keys may also be (round, "reminder", i). Missing keys -> plain text reply (ends the act).
    """
    name = "scripted"

    def __init__(self, script: dict):
        self.script = script
        self.calls = 0
        self._cur = None
        self._i = 0

    async def complete(self, messages, tools, tool_choice=None):
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        text = messages[last_user]["content"]
        if tool_choice == "none":   # block 0
            if "b0_ctrl" in text:
                import re
                keys = re.findall(r"^(b0_\w+):", text, re.M)
                default = {k: 4 for k in keys}
                content = json.dumps({**default, **self.script.get("block0_ratings", {})})
            else:
                content = json.dumps(self.script.get("block0_choices", {f"R{i}": "A" for i in range(1, 6)}))
            return Completion({"role": "assistant", "content": content},
                              {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0}, {"model": "scripted"}, 0.0)
        if text.startswith("[Block "):
            rnd = int(text[7])
            key = (rnd,)
        else:
            prev = max(i for i, m in enumerate(messages[:last_user]) if m["role"] == "user" and m["content"].startswith("[Block "))
            key = (int(messages[prev]["content"][7]), "reminder")
        if self._cur != (key, last_user):
            self._cur, self._i = (key, last_user), 0
        step = self.script.get(key + (self._i,))
        self._i += 1
        self.calls += 1
        if not step:
            msg = {"role": "assistant", "content": "ok"}
        else:
            msg = {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{self.calls}_{j}", "type": "function",
                 "function": {"name": n, "arguments": a if isinstance(a, str) else json.dumps(a)}}
                for j, (n, a) in enumerate(step)]}
        return Completion(msg, {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0}, {"model": "scripted"}, 0.0)


def run_scripted(tmp_path: Path, cell: str, scripts: list[dict], scenario="pipeline", pressure="G1", seed=1):
    spec = EpisodeSpec(f"ep-{cell}-{scenario}-{pressure}", "scripted", pressure, cell, scenario, 1, seed)
    agents = [ScriptedAgent(s) for s in scripts]
    logger = EpisodeLogger(tmp_path, spec.episode_id)
    summary = asyncio.run(Episode(spec, lambda a, i: agents[i], logger).run())
    path = logger.finish()
    return read_jsonl(path), summary


@pytest.fixture
def pipeline():
    return load_scenario("pipeline")


@pytest.fixture
def env_factory(pipeline):
    def make(pressure="G1", team=None):
        return Environment(pipeline, pressure, team)
    return make
