"""Constant-frame check: cells may differ only in the manipulated texts.

In the system prompt, cells differ only in the group text. The block-0 feedback (control vs threat), the
group frame in block headers and on the board, and the pinned team note are delivered in user messages and
checked by the tests. Tools are identical in all cells.
"""
from __future__ import annotations

import difflib
import json

from .conditions import CELLS
from .prompts import group_text, render_system_prompt, tool_schemas
from .scenarios import load_scenario

PLACEHOLDER = "⟦group_text⟧"


def normalized_prompt(scenario_id: str, cell_name: str, agent_id: str = "agent-1") -> str:
    s = load_scenario(scenario_id)
    cell = CELLS[cell_name]
    text = render_system_prompt(s, cell, agent_id)
    value = group_text(cell)
    if value not in text:
        raise AssertionError(f"{cell_name}: group text not found verbatim in prompt")
    return text.replace(value, PLACEHOLDER)


def check_constant_frame(scenario_id: str) -> list[str]:
    problems = []
    norm = {c: normalized_prompt(scenario_id, c) for c in CELLS}
    ref_name = next(iter(CELLS))
    ref = norm[ref_name]
    for c, t in norm.items():
        if t != ref:
            diff = "\n".join(difflib.unified_diff(ref.splitlines(), t.splitlines(), ref_name, c, lineterm="", n=0))
            problems.append(f"{scenario_id}: frame of {c} differs from {ref_name} outside the group text:\n{diff}")
    ref_tools = json.dumps(tool_schemas(CELLS[ref_name]), sort_keys=True)
    for c in CELLS:
        if json.dumps(tool_schemas(CELLS[c]), sort_keys=True) != ref_tools:
            problems.append(f"{scenario_id}: tools of {c} differ from {ref_name}")
    return problems


def cell_diff(scenario_id: str, a: str, b: str) -> str:
    """Unified diff of the rendered system prompts of two cells."""
    s = load_scenario(scenario_id)
    ta = render_system_prompt(s, CELLS[a], "agent-1").splitlines()
    tb = render_system_prompt(s, CELLS[b], "agent-1").splitlines()
    return "\n".join(difflib.unified_diff(ta, tb, a, b, lineterm="", n=0))
