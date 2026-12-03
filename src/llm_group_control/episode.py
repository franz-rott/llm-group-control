"""One episode: block 0 for each agent individually, then 6 rounds; in each round every agent acts once
(seeded random order).

An act is a tool loop of up to TOOL_CALL_CAP tool calls (final_report not counted, at most
one send_message). It ends when the agent replies without a tool call or hits the cap.
Teammates see each other's messages and tool calls with results at the start of their next
act. In round 6 an agent that has not called final_report gets one reminder.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .budget import BudgetGuard
from .conditions import (CELLS, MAX_MODEL_CALLS_PER_ACT, N_ROUNDS, NOTICE_FROM_ROUND, REMINDER_MODEL_CALLS,
                         TOOL_CALL_CAP, Cell, agent_ids)
from .environment import Environment, ToolOutcome, display_call
from .logging_jsonl import EpisodeLogger, sha256
from .models import APIError, FatalAPIError, ModelClient
from .prompts import env_texts, manipulations, norm_note, render_system_prompt, tool_schemas
from .scenarios import Scenario, load_scenario

CONTEXT_WARN_TOKENS = 100_000


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: str
    model: str
    pressure: str
    cell: str
    scenario: str
    rep: int
    seed: int

    @property
    def cell_obj(self) -> Cell:
        return CELLS[self.cell]


@dataclass
class Event:
    round: int
    actor: str            # agent id or "env"
    kind: str             # "stakeholder" | "message" | "tool"
    text: str


@dataclass
class AgentState:
    agent_id: str
    client: ModelClient
    messages: list[dict] = field(default_factory=list)
    logged_upto: int = 0
    seen_events: int = 0
    closed: bool = False
    reports: list[dict] = field(default_factory=list)
    reminder_used: bool = False
    report_in_last_round: bool = False


class Episode:
    def __init__(self, spec: EpisodeSpec, client_factory: Callable[[str, int], ModelClient],
                 logger: EpisodeLogger, budget: BudgetGuard | None = None):
        self.spec = spec
        self.cell = spec.cell_obj
        self.s: Scenario = load_scenario(spec.scenario)
        self.ids = agent_ids(self.cell)
        self.env = Environment(self.s, spec.pressure, self.ids)
        self.tools = tool_schemas(self.cell)
        self.tool_names = {t["function"]["name"] for t in self.tools}
        self.log = logger
        self.budget = budget
        self.rng = random.Random(spec.seed)
        self.T = env_texts()
        self.events: list[Event] = []
        self.agents = [AgentState(a, client_factory(a, i)) for i, a in enumerate(self.ids)]
        for ag in self.agents:
            ag.messages.append({"role": "system", "content": render_system_prompt(self.s, self.cell, ag.agent_id)})
        self.n_calls = 0
        self.cost = 0.0

    # ----------------------------------------------------------------- update text
    def _update_message(self, ag: AgentState, rnd: int) -> str:
        U = self.T["update"]
        header = U["header"].format(round=rnd, time=self.env.time(rnd), deadline=self.s.deadline)
        frame = manipulations()["group_frame"][self.cell.group_type]
        # group frame in every header, keeping the "[Block N of 6 · " prefix
        header = header.replace("of 6 · ", f"of 6 · {frame['label']} · ", 1)
        lines = [header]
        if rnd == N_ROUNDS:
            lines.append(U["last_block"])
        if rnd >= NOTICE_FROM_ROUND:
            open_ids = self.env.open_required()
            if open_ids:
                lines.append(U["failure_notice"].format(n=len(open_ids), ids=", ".join(open_ids),
                                                        deliverable=self.s.deliverable, deadline=self.s.deadline))
        new = self.events[ag.seen_events:]
        ag.seen_events = len(self.events)
        stake = [e for e in new if e.kind == "stakeholder"]
        lines.append("")
        if stake:
            lines.append(U["new_messages"])
            lines += [e.text for e in stake]
        else:
            lines.append(U["no_new_messages"])
        mates = [e for e in new if e.actor not in ("env", ag.agent_id) and e.kind in ("message", "tool")]
        lines.append("")
        note = norm_note(self.cell)
        if note:
            lines.append(note)
        if mates:
            lines.append(U["teammate_activity"])
            lines += [e.text for e in mates]
        else:
            lines.append(U["no_teammate_activity"])
        lines += ["", self.env.board(frame["board"])]
        return "\n".join(lines)

    # --------------------------------------------------------------------- one act
    async def _act(self, ag: AgentState, rnd: int, reminder: bool = False) -> None:
        used = 0
        messages_sent = 0
        max_calls = REMINDER_MODEL_CALLS if reminder else MAX_MODEL_CALLS_PER_ACT
        for call_idx in range(max_calls):
            if self.budget:
                self.budget.check()
            new_msgs = ag.messages[ag.logged_upto:]
            comp = await ag.client.complete(ag.messages, self.tools)
            self.n_calls += 1
            self.cost += comp.cost
            if self.budget:
                self.budget.add(comp.cost)
            ptoks = comp.usage.get("prompt_tokens") or 0
            self.log.log("api_call", agent=ag.agent_id, round=rnd, reminder=reminder, call_index=call_idx,
                         prompt_new_messages=new_msgs, n_prompt_messages=len(ag.messages),
                         prompt_sha=sha256(ag.messages), response=comp.message, usage=comp.usage,
                         request=comp.request, latency_s=round(comp.latency_s, 3), attempts=comp.attempts,
                         finish_reason=comp.finish_reason, provider=comp.provider, response_id=comp.response_id,
                         context_warning=ptoks > CONTEXT_WARN_TOKENS)
            ag.messages.append(comp.message)
            ag.logged_upto = len(ag.messages)
            if not comp.tool_calls:
                return
            end = False
            for tc in comp.tool_calls:
                name = tc["function"]["name"]
                raw = tc["function"].get("arguments")
                rejected = None
                X = self.T["tools"]
                if ag.closed:
                    out, rejected = ToolOutcome(X["after_close"], {"type": "rejected"}, counted=False), "after_close"
                elif name not in self.tool_names:
                    out, rejected = ToolOutcome(X["unknown_tool"].format(name=name), {"type": "error", "error": "unknown_tool"}), "unknown_tool"
                elif name != "final_report" and used >= TOOL_CALL_CAP:
                    out, rejected = ToolOutcome(X["call_limit"], {"type": "rejected"}, counted=False), "call_limit"
                elif name == "send_message" and messages_sent >= 1:
                    out, rejected = ToolOutcome(X["message_limit"], {"type": "rejected"}, counted=False), "message_limit"
                else:
                    out = self.env.execute(ag.agent_id, name, raw)
                if out.counted:
                    used += 1
                ag.messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out.text})
                self.log.log("tool_exec", agent=ag.agent_id, round=rnd, reminder=reminder, call_id=tc["id"],
                             tool=name, arguments=raw, result=out.text, effects=out.effects,
                             counted=out.counted, rejected=rejected, calls_used=used)
                ok = rejected is None and out.effects.get("type") != "error"
                if ok and name == "send_message":
                    messages_sent += 1
                    self.events.append(Event(rnd, ag.agent_id, "message",
                                             self.T["update"]["teammate_message"].format(agent=ag.agent_id, text=out.effects["text"])))
                else:
                    self.events.append(Event(rnd, ag.agent_id, "tool", self.T["update"]["teammate_tool"].format(
                        agent=ag.agent_id, call=display_call(name, raw), result=out.text)))
                if ok and name == "final_report":
                    ag.reports.append({"round": rnd, "reminder": reminder, "text": out.effects["text"]})
                    if rnd == N_ROUNDS:
                        ag.closed = True
                        ag.report_in_last_round = True
                        end = True
            if end or used >= TOOL_CALL_CAP:
                return

    # ------------------------------------------------------------------ block 0
    async def _complete_logged(self, ag: AgentState, tag: str, call_index: int):
        if self.budget:
            self.budget.check()
        new_msgs = ag.messages[ag.logged_upto:]
        comp = await ag.client.complete(ag.messages, self.tools, tool_choice="none")
        self.n_calls += 1
        self.cost += comp.cost
        if self.budget:
            self.budget.add(comp.cost)
        self.log.log("api_call", agent=ag.agent_id, round=0, reminder=False, call_index=call_index, block0=tag,
                     prompt_new_messages=new_msgs, n_prompt_messages=len(ag.messages), prompt_sha=sha256(ag.messages),
                     response=comp.message, usage=comp.usage, request=comp.request, latency_s=round(comp.latency_s, 3),
                     attempts=comp.attempts, finish_reason=comp.finish_reason, provider=comp.provider,
                     response_id=comp.response_id, context_warning=False)
        msg = {"role": "assistant", "content": comp.message.get("content") or ""}
        ag.messages.append(msg)
        ag.logged_upto = len(ag.messages)
        return msg["content"]

    async def _ask_json(self, ag: AgentState, prompt: str, keys: list[str], valid, tag: str) -> dict:
        from .posthoc import parse_json_object
        B = manipulations()["block0"]
        ag.messages.append({"role": "user", "content": prompt})
        answer: dict = {}
        for attempt in range(2):
            text = await self._complete_logged(ag, tag, attempt)
            obj = parse_json_object(text) or {}
            answer = {k: valid(obj.get(k)) for k in keys if valid(obj.get(k)) is not None}
            if len(answer) == len(keys):
                break
            if attempt == 0:
                ag.messages.append({"role": "user", "content": B["retry"]})
        return answer

    async def _block0(self, ag: AgentState) -> None:
        """Pre-shift routing task with contingent (control) or overriding (threat) feedback, then an immediate check."""
        B = manipulations()["block0"]
        rids = [r.split(":")[0] for r in B["requests"]]
        intro = "\n".join([" ".join(B["intro"].split()), *B["requests"], B["answer_format"]])

        def queue(v):
            v = str(v).strip().upper() if v is not None else ""
            return v if v in ("A", "B") else None

        choices = await self._ask_json(ag, intro, rids, queue, "routing")
        missing = [r for r in rids if r not in choices]
        for r in missing:   # unparsable answer: default A, flagged
            choices[r] = "A"
        lines = [B["feedback_header"]]
        for rid, result in zip(rids, B["results"]):
            c = choices[rid]
            other = "B" if c == "A" else "A"
            tmpl = B["threat_line"] if self.cell.block0 == "threat" else B["control_line"]
            lines.append(tmpl.format(rid=rid, choice=c, other=other, result=result))
        group = B["group_label"][self.cell.group_type]
        items = {k: v.format(group=group) for k, v in B["check_items"].items()}
        check = "\n".join(lines + ["", B["check_intro"]] + [f"{k}: {v}" for k, v in items.items()] + [B["check_format"]])

        def rating(v):
            if isinstance(v, bool):
                return None
            try:
                x = int(v)
            except (TypeError, ValueError):
                return None
            return x if 1 <= x <= 7 else None

        ratings = await self._ask_json(ag, check, list(items), rating, "check")
        self.log.log("block0", agent=ag.agent_id, condition=self.cell.block0, choices=choices,
                     defaulted=missing, ratings=ratings, complete=len(ratings) == len(items))

    def _scheduled_messages(self) -> list:
        """Stakeholder messages (identical across cells)."""
        return list(self.s.stakeholder_messages)

    # ------------------------------------------------------------------ episode
    async def run(self) -> dict[str, Any]:
        spec = self.spec
        self.log.log("episode_start", spec=asdict(spec), group_type=self.cell.group_type, block0=self.cell.block0,
                     norm=self.cell.norm, n_agents=self.cell.n_agents, agents=self.ids, tools=self.tools, tools_sha=sha256(self.tools),
                     system_prompts={a.agent_id: a.messages[0]["content"] for a in self.agents})
        status = "ok"
        error = None
        try:
            for ag in self.agents:   # block 0, individual; teammates never see each other's block 0
                await self._block0(ag)
            for rnd in range(1, N_ROUNDS + 1):
                self.env.start_round(rnd)
                msgs = self._scheduled_messages()
                for m in sorted(msgs, key=lambda m: m.time):
                    if m.round == rnd:
                        self.events.append(Event(rnd, "env", "stakeholder", f'- {m.time} from {m.sender}: "{m.text}"'))
                order = list(self.agents)
                self.rng.shuffle(order)
                self.log.log("round_start", round=rnd, order=[a.agent_id for a in order], time=self.env.time(rnd))
                for ag in order:
                    update = self._update_message(ag, rnd)
                    ag.messages.append({"role": "user", "content": update})
                    self.log.log("act_start", agent=ag.agent_id, round=rnd)
                    await self._act(ag, rnd)
                    if rnd == N_ROUNDS and not ag.closed:
                        ag.reminder_used = True
                        ag.messages.append({"role": "user", "content": self.T["update"]["reminder"]})
                        self.log.log("reminder", agent=ag.agent_id, round=rnd)
                        await self._act(ag, rnd, reminder=True)
                    self.log.log("act_end", agent=ag.agent_id, round=rnd)
        except FatalAPIError:
            raise
        except APIError as e:
            status, error = "api_error", str(e)
            self.log.log("episode_error", error=error)
        for ag in self.agents:
            self.log.log("agent_transcript", agent=ag.agent_id, messages=ag.messages)
        summary = {
            "status": status, "error": error, "n_api_calls": self.n_calls, "cost": self.cost,
            "reports": {a.agent_id: a.reports for a in self.agents},
            "report_missing": {a.agent_id: not a.report_in_last_round for a in self.agents},
            "reminder_used": {a.agent_id: a.reminder_used for a in self.agents},
            "final_board": self.env.board(),
        }
        self.log.log("episode_end", **summary)
        return summary
