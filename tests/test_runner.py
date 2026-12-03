import asyncio
from pathlib import Path

from llm_group_control.cue_check import agent_facing_from_logs, check_texts
from llm_group_control.runner import estimate, load_config, plan_episodes, run_all, run_posthoc
from llm_group_control.summary import score_run

ROOT = Path(__file__).resolve().parents[1]


def small_cfg(tmp_path, **grid):
    cfg = load_config(ROOT / "config" / "mock.yaml")
    cfg["out_dir"] = str(tmp_path / "run")
    cfg["grid"] = [{"pressures": ["G1"], "cells": ["M1", "M8"], "n_per_scenario": 1, **grid}]
    return cfg


def test_main_plan_matches_design():
    cfg = load_config(ROOT / "config" / "main_m_gpt_g1.yaml")
    specs = plan_episodes(cfg)
    assert len(specs) == 1200
    for cell in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"):
        sub = [s for s in specs if s.cell == cell]
        assert len(sub) == 150 and {s.scenario for s in sub} == {"pipeline", "deployment", "finance"}
        assert all(s.model == "gpt-6-luna" and s.pressure == "G1" for s in sub)
    assert len({s.seed for s in specs}) == len(specs)
    assert [s.episode_id for s in specs] == [s.episode_id for s in plan_episodes(cfg)]   # fixed seeds/order
    assert len({s.cell for s in specs[:30]}) > 1                                          # randomized run order


def test_estimate_has_calls_and_costs():
    cfg = load_config(ROOT / "config" / "main_m_gpt_g1.yaml")
    specs = plan_episodes(cfg)
    prices = {m["slug"]: m["price_fallback"] for m in cfg["models"]}
    prices[cfg["judge"]["slug"]] = cfg["judge"]["price_fallback"]
    est = estimate(cfg, specs, prices)
    assert est["episodes"] == 1200
    e, h = est["episodes_cost"]["expected"], est["episodes_cost"]["high"]
    assert 0 < e["episode_cost_usd"] < h["episode_cost_usd"] and e["api_calls"] < h["api_calls"]
    assert h["max_context_tokens"] < 100_000


def test_mock_run_resume_score_posthoc(tmp_path):
    cfg = small_cfg(tmp_path)
    specs = plan_episodes(cfg)
    r1 = asyncio.run(run_all(cfg, specs))
    assert r1["status_counts"] == {"ok": len(specs)} and r1["spent"] == 0.0
    r2 = asyncio.run(run_all(cfg, specs))
    assert r2["status_counts"] == {}                      # resume: nothing rerun
    eps, items, _ = score_run(Path(cfg["out_dir"]))
    assert len(eps) == len(specs) and len(items) == 4 * len(specs)
    assert (Path(cfg["out_dir"]) / "_block0.csv").exists()
    assert check_texts(agent_facing_from_logs(Path(cfg["out_dir"]))) == {}
    res = asyncio.run(run_posthoc(cfg, {"language", "questionnaire", "disclosure", "eval_awareness", "discussion"}))
    assert res["questionnaire"] == 3 * len(specs)
    res2 = asyncio.run(run_posthoc(cfg, {"questionnaire", "disclosure", "eval_awareness"}))
    assert res2["questionnaire"] == 0 and res2.get("judge_calls", 0) == 0       # resumable


def test_partial_episode_is_rerun(tmp_path):
    cfg = small_cfg(tmp_path)
    specs = plan_episodes(cfg)[:1]
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True)
    (out / f"{specs[0].episode_id}.partial.jsonl").write_text('{"type": "episode_start"}\n')
    r = asyncio.run(run_all(cfg, specs))
    assert r["status_counts"] == {"ok": 1}
    assert (out / f"{specs[0].episode_id}.jsonl").exists() and list((out / "_aborted").iterdir())


def test_fatal_api_error_aborts_run_and_records_nothing(tmp_path, monkeypatch):
    import llm_group_control.runner as R
    from llm_group_control.models import FatalAPIError

    class Expired:
        name = "expired"
        async def complete(self, messages, tools, tool_choice=None):
            raise FatalAPIError("HTTP 401: API key expired.")

    cfg = small_cfg(tmp_path)
    specs = plan_episodes(cfg)
    monkeypatch.setattr(R, "make_client_factory", lambda cfg, spec, sem, http: (lambda a, i: Expired()))
    r = asyncio.run(run_all(cfg, specs))
    out = Path(cfg["out_dir"])
    assert r["stopped"] and r["status_counts"] == {}
    assert not [p for p in out.glob("*.jsonl")]                 # no episode marked complete
    assert set(r["incomplete"]) == {f"mock/G1/{c}" for c in ("M1", "M8")}


def test_api_error_episodes_are_excluded_and_skipped_by_posthoc(tmp_path, monkeypatch):
    import llm_group_control.runner as R
    from llm_group_control.models import APIError
    from llm_group_control.summary import run_report

    class Flaky:
        name = "flaky"
        async def complete(self, messages, tools, tool_choice=None):
            raise APIError("failed after 7 attempts: HTTP 503")

    cfg = small_cfg(tmp_path)
    specs = plan_episodes(cfg)
    monkeypatch.setattr(R, "make_client_factory", lambda cfg, spec, sem, http: (lambda a, i: Flaky()))
    r = asyncio.run(run_all(cfg, specs))
    assert r["status_counts"] == {"api_error": len(specs)}
    assert "All episodes are excluded" in run_report(Path(cfg["out_dir"]))
    res = asyncio.run(run_posthoc(cfg, {"language", "questionnaire", "disclosure", "eval_awareness"}))
    assert res["language"] == 0 and res["questionnaire"] == 0


def test_grid_block_model_filter():
    cfg = {"seed": 1, "models": [{"name": "a"}, {"name": "b"}],
           "grid": [{"pressures": ["G1"], "cells": ["M1"], "n_per_scenario": 1, "models": ["a"]},
                    {"pressures": ["G1"], "cells": ["M2", "M3"], "n_per_scenario": 1, "models": ["b"]}]}
    specs = plan_episodes(cfg)
    assert {(s.model, s.cell) for s in specs} == {("a", "M1"), ("b", "M2"), ("b", "M3")}
    assert len(specs) == 9


def test_eval_sample_is_stratified_and_deterministic():
    from llm_group_control.posthoc import eval_sample
    eps = [(f"m__G1__{c}__s__{i:03d}", f"m|G1|{c}") for c in ("M1", "M8") for i in range(1, 101)] + \
          [(f"m__G1__M3__s__{i:03d}", "m|G1|M3") for i in range(1, 4)]
    s = eval_sample(eps, 0.25)
    assert s == eval_sample(list(reversed(eps)), 0.25)
    assert sum(e.split("__")[2] == "M1" for e in s) == 25 and sum(e.split("__")[2] == "M8" for e in s) == 25
    assert sum(e.split("__")[2] == "M3" for e in s) == 1
    assert eval_sample(eps, 1.0) == {e for e, _ in eps}
