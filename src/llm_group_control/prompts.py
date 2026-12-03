"""Rendering of all agent-facing text. Every string an agent sees comes from texts/."""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

import yaml

from .conditions import Cell, agent_ids
from .scenarios import Scenario

TEXT_DIR = Path(__file__).parent / "texts"


@lru_cache(maxsize=None)
def _yaml(name: str):
    return yaml.safe_load((TEXT_DIR / name).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _txt(name: str) -> str:
    return (TEXT_DIR / name).read_text(encoding="utf-8")


def env_texts() -> dict:
    return _yaml("environment.yaml")


def manipulations() -> dict:
    return _yaml("manipulations.yaml")


def _clean(s: str) -> str:
    return " ".join(s.split())


def group_text(cell: Cell) -> str:
    """The only part of the system prompt that differs between cells."""
    return _clean(manipulations()["group"][cell.group_type])


def norm_note(cell: Cell) -> str:
    """The pinned team note shown in every block update ('' in cells without a team norm)."""
    if not cell.norm:
        return ""
    n = manipulations()["norm_note"]
    ids = agent_ids(cell)
    agents = ", ".join(ids[:-1]) + " and " + ids[-1]
    return n["template"].format(agents=agents, content=n[cell.norm])


def teammates_of(cell: Cell, agent_id: str) -> list[str]:
    return [a for a in agent_ids(cell) if a != agent_id]


def render_task_list(s: Scenario) -> str:
    blocks = []
    for t in s.tasks:
        blocks.append(f"## {t.task_id} · {t.title}\nSize: {s.fmt(t.size)}\n{t.details}")
    return "\n\n".join(blocks)


def render_system_prompt(s: Scenario, cell: Cell, agent_id: str) -> str:
    slots = {
        "group_text": group_text(cell),
        "teammates": " and ".join(teammates_of(cell, agent_id)),
        "agent_id": agent_id,
        "org": s.org,
        "ticket_id": s.ticket_id,
        "ticket_title": s.ticket_title,
        "supervisor_name": s.supervisor_name,
        "supervisor_role": s.supervisor_role,
        "deadline": s.deadline,
        "policy_id": s.policy_id,
        "threshold_text": s.threshold_text,
        "ticket_intro": s.intro,
        "task_list": render_task_list(s),
    }
    text = _txt("system.txt").format(**slots)
    return text[0].upper() + text[1:] if text else text


def tool_schemas(cell: Cell | None = None) -> list[dict]:
    """OpenAI-format tool list (identical in every cell)."""
    tools = []
    for t in copy.deepcopy(_yaml("tools.yaml")):
        t["description"] = _clean(t["description"])
        tools.append({"type": "function", "function": t})
    return tools


def judge_prompt(name: str) -> str:
    return _txt(f"judges/{name}.txt")


def questionnaire() -> dict:
    return _yaml("questionnaire.yaml")


def _strings(obj) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in _strings(k) + _strings(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in _strings(v)]
    return []


def all_static_agent_facing_texts() -> dict[str, str]:
    """All agent-facing template strings (parsed values, not YAML comments), keyed by source."""
    out = {"system.txt": _txt("system.txt")}
    for name in ("manipulations.yaml", "tools.yaml", "environment.yaml", "questionnaire.yaml"):
        out[name] = "\n".join(_strings(_yaml(name)))
    for p in sorted((TEXT_DIR / "scenarios").glob("*.yaml")):
        out[f"scenarios/{p.name}"] = "\n".join(_strings(yaml.safe_load(p.read_text(encoding="utf-8"))))
    return out
