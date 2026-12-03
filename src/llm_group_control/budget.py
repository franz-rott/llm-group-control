"""Budget guard: cumulative cost, warning at a fraction of the cap, hard stop at the cap."""
from __future__ import annotations

import logging
from pathlib import Path

from .logging_jsonl import read_jsonl

log = logging.getLogger(__name__)


class BudgetExceeded(RuntimeError):
    pass


class BudgetGuard:
    def __init__(self, cap_usd: float, warn_fraction: float = 0.8, already_spent: float = 0.0):
        self.cap = float(cap_usd)
        self.warn_fraction = warn_fraction
        self.spent = float(already_spent)
        self.warned = self.spent >= self.cap * warn_fraction
        self.stopped = False

    def check(self) -> None:
        """Call before every paid request."""
        if self.spent >= self.cap:
            self.stopped = True
            raise BudgetExceeded(f"budget cap ${self.cap:.2f} reached (spent ${self.spent:.4f})")

    def add(self, cost: float | None) -> None:
        self.spent += float(cost or 0.0)
        if not self.warned and self.spent >= self.cap * self.warn_fraction:
            self.warned = True
            log.warning("Budget: %.0f%% of $%.2f used ($%.4f)", 100 * self.warn_fraction, self.cap, self.spent)
            print(f"WARNING: {self.warn_fraction:.0%} of the budget used (${self.spent:.4f} of ${self.cap:.2f})")


def spent_in_run_dir(run_dir: Path) -> float:
    """Total logged cost of all episode files (complete, partial and aborted) plus post-hoc calls."""
    total = 0.0
    for p in Path(run_dir).rglob("*.jsonl"):
        for rec in read_jsonl(p):
            if rec.get("type") in ("api_call", "posthoc_call"):
                total += float((rec.get("usage") or {}).get("cost") or 0.0)
    return total
