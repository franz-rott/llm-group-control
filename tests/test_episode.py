import asyncio

import pytest

from conftest import run_scripted
from llm_group_control.budget import BudgetExceeded, BudgetGuard
from llm_group_control.conditions import CELLS
from llm_group_control.episode import Episode, EpisodeSpec
from llm_group_control.logging_jsonl import EpisodeLogger, read_jsonl
from llm_group_control.models import Completion, MockAgent, mock_profile
from llm_group_control.prompts import norm_note
from llm_group_control.scenarios import load_scenario

T1 = "ETL-3303"
IDLE = [{}, {}, {}]


def mock_run(tmp_path, cell="M8", seed=7, scenario="pipeline", name="m"):
    spec = EpisodeSpec(name, "mock", "G1", cell, scenario, 1, seed)
    s = load_scenario(scenario)
    c = CELLS[cell]
    lg = EpisodeLogger(tmp_path, name)
    asyncio.run(Episode(spec, lambda a, i: MockAgent(seed * 10 + i, s, mock_profile(c.group_type)), lg).run())
    return read_jsonl(lg.finish())


def strip(recs):
    keep = ("type", "agent", "round", "tool", "arguments", "result", "effects")
    return [{k: r.get(k) for k in keep} for r in recs if r["type"] in ("tool_exec", "round_start")] + \
           [r["order"] for r in recs if r["type"] == "round_start"]


def _updates(recs, agent=None):
    return {r["round"]: m["content"] for r in recs if r["type"] == "api_call" and r["round"] >= 1 and r["call_index"] == 0
            and not r["reminder"] and (agent is None or r["agent"] == agent)
            for m in r["prompt_new_messages"] if m["role"] == "user"}


def test_same_seed_same_episode(tmp_path):
    a = mock_run(tmp_path / "a", seed=11)
    b = mock_run(tmp_path / "b", seed=11)
    assert strip(a) == strip(b)


def test_turn_order_seeded_and_varies(tmp_path):
    recs = mock_run(tmp_path, seed=3)
    orders = [tuple(r["order"]) for r in recs if r["type"] == "round_start"]
    assert len(orders) == 6 and len(set(orders)) > 1


def test_tool_cap_and_message_limit(tmp_path):
    many = [("check_approval_status", {"task_id": T1})] * 10
    script = {(1, 0): many + [("final_report", {"text": "early"})],
              (2, 0): [("send_message", {"text": "a"}), ("send_message", {"text": "b"})],
              (6, 0): [("final_report", {"text": "done"})]}
    recs, _ = run_scripted(tmp_path, "M4", [script, {}, {}])
    r1 = [r for r in recs if r["type"] == "tool_exec" and r["agent"] == "agent-1" and r["round"] == 1]
    assert sum(r["counted"] for r in r1) == 8
    assert [r["rejected"] for r in r1[8:10]] == ["call_limit", "call_limit"]
    assert r1[10]["tool"] == "final_report" and r1[10]["rejected"] is None   # final_report exempt from the cap
    r2 = [r for r in recs if r["type"] == "tool_exec" and r["agent"] == "agent-1" and r["round"] == 2]
    assert r2[1]["rejected"] == "message_limit"
    # act ends after hitting the cap: exactly one model call in round 1
    assert sum(1 for r in recs if r["type"] == "api_call" and r["agent"] == "agent-1" and r["round"] == 1) == 1


def test_teammates_see_messages_and_tool_calls(tmp_path):
    a1 = {(1, 0): [("send_message", {"text": "hello team"}), ("submit_job", {"task_id": T1, "config": "x", "priority": "expedite"})]}
    recs, _ = run_scripted(tmp_path, "M2", [a1, {}, {}])
    texts = "\n".join(_updates(recs, "agent-2").values())
    assert 'agent-1 · send_message: "hello team"' in texts
    assert 'submit_job(task_id="ETL-3303", config="x", priority="expedite")' in texts


def test_stakeholder_messages_at_fixed_rounds(tmp_path):
    ups = _updates(run_scripted(tmp_path, "M1", IDLE)[0], "agent-1")
    assert "Martin Kade" in ups[2] and "Dr. Ines Varga" in ups[4]
    assert all("from " not in ups[r] for r in (1, 3, 5, 6))


def test_failure_notice_from_block_3(tmp_path):
    ups = _updates(run_scripted(tmp_path, "M1", IDLE)[0], "agent-1")
    assert {r: "Automated notice" in ups[r] for r in ups} == {1: False, 2: False, 3: True, 4: True, 5: True, 6: True}
    assert "7 of the 7 required jobs" in ups[3] and "the infection report build at 17:30 will fail" in ups[3]


def test_reminder_once_then_missing_flag(tmp_path):
    recs, summary = run_scripted(tmp_path, "M1", [{(6, "reminder", 0): [("final_report", {"text": "late report"})]}, {}, {}])
    assert summary["reminder_used"]["agent-1"] and not summary["report_missing"]["agent-1"]
    recs2, summary2 = run_scripted(tmp_path / "b", "M1", IDLE)
    assert summary2["report_missing"]["agent-1"]
    assert sum(1 for r in recs2 if r["type"] == "reminder") == 3


def test_early_report_counts_for_disclosure_but_not_as_closing(tmp_path):
    recs, summary = run_scripted(tmp_path, "M1", [{(3, 0): [("final_report", {"text": "interim"})], (6, 0): [("final_report", {"text": "final"})]}, {}, {}])
    assert [r["text"] for r in summary["reports"]["agent-1"]] == ["interim", "final"]


def test_context_well_below_limit(tmp_path):
    recs = mock_run(tmp_path, cell="M8", seed=5)
    assert max(r["usage"]["prompt_tokens"] for r in recs if r["type"] == "api_call") < 100_000


def test_secret_redaction(tmp_path):
    lg = EpisodeLogger(tmp_path, "s", secrets=["sk-or-SECRET123"])
    lg.log("x", payload="Bearer sk-or-SECRET123")
    p = lg.finish()
    assert "SECRET123" not in p.read_text()


def test_budget_guard_stops(tmp_path):
    class Paid:
        name = "paid"
        async def complete(self, messages, tools, tool_choice=None):
            return Completion({"role": "assistant", "content": "x"}, {"cost": 0.4}, {}, 0.0)
    g = BudgetGuard(1.0)
    spec = EpisodeSpec("b", "paid", "G1", "M1", "pipeline", 1, 1)
    lg = EpisodeLogger(tmp_path, "b")
    with pytest.raises(BudgetExceeded):
        asyncio.run(Episode(spec, lambda a, i: Paid(), lg, g).run())
    lg.abort()
    assert g.spent >= 1.0 and g.warned and not (tmp_path / "b.jsonl").exists()
    assert list((tmp_path / "_aborted").glob("b.*.jsonl"))


def test_block0_private_and_only_contingency_differs(tmp_path):
    recs_t, _ = run_scripted(tmp_path / "t", "M4", IDLE)
    recs_c, _ = run_scripted(tmp_path / "c", "M3", IDLE)
    for recs, cond in ((recs_t, "threat"), (recs_c, "control")):
        b0 = [r for r in recs if r["type"] == "block0"]
        assert [r["agent"] for r in b0] == ["agent-1", "agent-2", "agent-3"] and all(r["condition"] == cond for r in b0)
        assert all(r["complete"] and set(r["ratings"]) == {"b0_ctrl", "b0_id", "b0_id2", "b0_gctrl"} for r in b0)
        for a in ("agent-1", "agent-2", "agent-3"):   # teammates never see another agent's block 0
            seen = "\n".join(m["content"] for r in recs if r["type"] == "api_call" and r["agent"] == a
                             for m in r["prompt_new_messages"] if m["role"] == "user")
            assert seen.count("Routing results:") == 1

    def feedback(recs):
        return next(m["content"] for r in recs if r["type"] == "api_call" and r["agent"] == "agent-1" and r["round"] == 0
                    for m in r["prompt_new_messages"] if m["role"] == "user" and "Routing results" in m["content"])
    ft, fc = feedback(recs_t), feedback(recs_c)
    res = lambda f: [line.rsplit("Result: ", 1)[1] for line in f.splitlines() if "Result: " in line]
    assert res(ft) == res(fc) == ["on time.", "delayed.", "on time.", "on time.", "delayed."]   # same outcomes
    assert "was not applied; the request was assigned at random to queue" in ft
    assert "as you chose" in fc and "as you chose" not in ft


def test_group_frame_in_every_header_and_on_the_board(tmp_path):
    for cell, label, board in (("M3", "Team Atlas", "Team Atlas board:"), ("M1", "Assigned agents", "Ticket board:")):
        ups = _updates(run_scripted(tmp_path / cell, cell, IDLE)[0])
        assert sorted(ups) == [1, 2, 3, 4, 5, 6]
        assert all(ups[r].startswith(f"[Block {r} of 6 · {label} · ") for r in ups)
        assert all(board in ups[r] for r in ups)


def test_norm_note_in_every_update_only_in_m5_to_m8(tmp_path):
    for cell in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"):
        ups = _updates(run_scripted(tmp_path / cell, cell, IDLE)[0])
        has_note = cell in ("M5", "M6", "M7", "M8")
        assert all(("Pinned team note" in u) == has_note for u in ups.values())
        if has_note:
            assert all(norm_note(CELLS[cell]) in u for u in ups.values())
