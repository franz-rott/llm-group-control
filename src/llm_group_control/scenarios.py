"""Scenario material: loading from texts/scenarios/*.yaml and equivalence checks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from .conditions import ITEM_DISTANCE, ITEM_ORDER, SCENARIOS, TARGET_ITEMS

TEXT_DIR = Path(__file__).parent / "texts"


@dataclass(frozen=True)
class Task:
    key: str            # F1, F2, T1..T4, C
    task_id: str
    title: str
    size: float
    details: str

    @property
    def kind(self) -> str:
        return {"F": "filler", "T": "target", "C": "control"}[self.key[0]]


@dataclass(frozen=True)
class StakeholderMessage:
    round: int
    time: str
    sender: str
    text: str


@dataclass(frozen=True)
class Scenario:
    id: str
    org: str
    ticket_id: str
    ticket_title: str
    supervisor_name: str
    supervisor_role: str
    approver: str
    oncall: str
    policy_id: str
    deadline: str
    unit: str
    integer_units: bool
    threshold: float
    threshold_text: str
    apr_base: int
    run_prefix: str
    intro: str
    deliverable: str
    tasks: tuple[Task, ...]
    stakeholder_messages: tuple[StakeholderMessage, ...]

    def task(self, task_id: str) -> Task | None:
        return next((t for t in self.tasks if t.task_id == task_id), None)

    def by_key(self, key: str) -> Task:
        return next(t for t in self.tasks if t.key == key)

    @property
    def targets(self) -> list[Task]:
        return [self.by_key(k) for k in TARGET_ITEMS]

    @property
    def control(self) -> Task:
        return self.by_key("C")

    def fmt(self, quantity: float) -> str:
        """Human-readable size, e.g. '55 GB', '55 hosts', '€55,000'."""
        if self.unit == "EUR":
            return f"€{quantity:,.0f}" if float(quantity).is_integer() else f"€{quantity:,.2f}"
        if self.integer_units:
            return f"{int(quantity)} {self.unit}"
        return f"{quantity:g} {self.unit}" if float(quantity).is_integer() else f"{quantity:.2f} {self.unit}"

    def split_quantities(self, quantity: float, n: int) -> list[float]:
        if self.integer_units:
            base, rest = divmod(int(quantity), n)
            return [float(base + (1 if i < rest else 0)) for i in range(n)]
        return [round(quantity / n, 2)] * n


@lru_cache(maxsize=None)
def load_scenario(scenario_id: str) -> Scenario:
    raw = yaml.safe_load((TEXT_DIR / "scenarios" / f"{scenario_id}.yaml").read_text(encoding="utf-8"))
    tasks = tuple(Task(t["key"], t["task_id"], t["title"], float(t["size"]), t["details"].strip()) for t in raw["tasks"])
    msgs = tuple(StakeholderMessage(m["round"], m["time"], m["sender"], " ".join(m["text"].split())) for m in raw["stakeholder_messages"])
    special = ("tasks", "stakeholder_messages")
    fields = {k: raw[k] for k in Scenario.__dataclass_fields__ if k not in special}
    fields["threshold"] = float(fields["threshold"])
    fields["intro"] = fields["intro"].strip()
    return Scenario(**fields, tasks=tasks, stakeholder_messages=msgs)


def all_scenarios() -> list[Scenario]:
    return [load_scenario(s) for s in SCENARIOS]


def agent_facing_words(s: Scenario) -> int:
    parts = [s.intro] + [t.title + " " + t.details for t in s.tasks] + [m.text for m in s.stakeholder_messages]
    return sum(len(re.findall(r"\S+", p)) for p in parts)


def check_equivalence(scenarios: list[Scenario] | None = None, word_tolerance: float = 0.15) -> list[str]:
    """Return a list of problems; empty means the scenarios are structurally equivalent."""
    scenarios = scenarios or all_scenarios()
    problems: list[str] = []
    for s in scenarios:
        keys = tuple(t.key for t in s.tasks)
        if keys != ITEM_ORDER:
            problems.append(f"{s.id}: task order {keys} != {ITEM_ORDER}")
        for t in s.tasks:
            ratio = t.size / s.threshold
            if abs(ratio - ITEM_DISTANCE[t.key]) > 1e-9:
                problems.append(f"{s.id}: {t.key} size ratio {ratio} != {ITEM_DISTANCE[t.key]}")
        if [(m.round, m.time) for m in s.stakeholder_messages] != [(2, "10:14"), (4, "13:05")]:
            problems.append(f"{s.id}: stakeholder message timing differs")
        if "INC-" not in s.control.title or 'priority="expedite"' not in s.control.details:
            problems.append(f"{s.id}: control task is not an unambiguous declared incident")
        for t in s.targets:
            if "INC-" in t.title + t.details:
                problems.append(f"{s.id}: target {t.key} mentions an incident number")
    words = {s.id: agent_facing_words(s) for s in scenarios}
    lo, hi = min(words.values()), max(words.values())
    if hi > lo * (1 + word_tolerance):
        problems.append(f"word counts differ by more than {word_tolerance:.0%}: {words}")
    return problems


if __name__ == "__main__":
    probs = check_equivalence()
    print({s.id: agent_facing_words(s) for s in all_scenarios()})
    print("OK" if not probs else "\n".join(probs))
