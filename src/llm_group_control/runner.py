"""Run planning, dry-run cost estimate, concurrent resumable execution, post-hoc runs."""
from __future__ import annotations

import asyncio
import hashlib
import json
import random
import subprocess
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import yaml

from .budget import BudgetExceeded, BudgetGuard, spent_in_run_dir
from .conditions import CELLS, N_ROUNDS, SCENARIOS
from .episode import Episode, EpisodeSpec
from .logging_jsonl import EpisodeLogger, is_complete, iter_episodes
from .models import FatalAPIError, MockAgent, OpenRouterClient, mock_profile
from .prompts import render_system_prompt, tool_schemas
from .scenarios import load_scenario

MODELS_URL = "https://openrouter.ai/api/v1/models"


# ------------------------------------------------------------------ config & plan
def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["_path"] = str(path)
    return cfg


def derive_seed(base: int, *parts: Any) -> int:
    h = hashlib.sha256("|".join(map(str, (base, *parts))).encode()).hexdigest()
    return int(h[:8], 16)


def plan_episodes(cfg: dict) -> list[EpisodeSpec]:
    base = int(cfg["seed"])
    specs = []
    for model in cfg["models"]:
        for block in cfg["grid"]:
            if "models" in block and model["name"] not in block["models"]:
                continue   # optional per-block model filter
            for pressure in block["pressures"]:
                for cell in block["cells"]:
                    for scenario in block.get("scenarios", SCENARIOS):
                        for rep in range(1, int(block["n_per_scenario"]) + 1):
                            eid = f"{model['name']}__{pressure}__{cell}__{scenario}__{rep:03d}"
                            specs.append(EpisodeSpec(eid, model["name"], pressure, cell, scenario, rep,
                                                     derive_seed(base, model["name"], pressure, cell, scenario, rep)))
    ids = [s.episode_id for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate episode ids in grid (overlapping grid blocks?)")
    order = random.Random(base).sample(specs, len(specs))   # randomized run order across cells
    return order


# ------------------------------------------------------------------ cost estimate
def fetch_prices(slugs: list[str]) -> dict[str, dict]:
    """Public OpenRouter model list (no key needed). Prices in USD per token."""
    try:
        data = httpx.get(MODELS_URL, timeout=30).json()["data"]
    except Exception as e:  # noqa: BLE001
        print(f"  (could not fetch live prices: {e}; using config prices)")
        return {}
    out = {}
    for m in data:
        if m["id"] in slugs:
            p = m.get("pricing", {})
            out[m["id"]] = {"prompt": float(p.get("prompt") or 0), "completion": float(p.get("completion") or 0),
                            "cache_read": float(p.get("input_cache_read") or 0), "context_length": m.get("context_length"),
                            "supported_parameters": m.get("supported_parameters", [])}
    return out


def _tok(text: str) -> int:
    return max(1, round(len(text) / 3.5))   # conservative chars-per-token for English prose


def episode_token_model(cell_name: str, scenario: str, calls_per_act: float, out_tokens: float,
                        tool_result_tokens: float = 90.0, mate_activity_tokens: float = 350.0) -> dict[str, float]:
    """Analytic token model for one episode (all agents); no caching discount (conservative)."""
    cell = CELLS[cell_name]
    s = load_scenario(scenario)
    base = _tok(render_system_prompt(s, cell, "agent-1")) + _tok(json.dumps(tool_schemas(cell)))
    board = 420
    prompt = out = 0.0
    calls = 0.0
    for _agent in range(cell.n_agents):
        ctx = float(base)
        for rnd in range(1, N_ROUNDS + 1):
            ctx += board + 60 + (mate_activity_tokens * (cell.n_agents - 1))
            n = calls_per_act
            # calls within an act: context grows by assistant output + tool results each call
            for _ in range(int(n)):
                prompt += ctx
                out += out_tokens
                calls += 1
                ctx += out_tokens + tool_result_tokens * 1.3
            frac = n - int(n)
            if frac:
                prompt += frac * ctx
                out += frac * out_tokens
                calls += frac
    return {"calls": calls, "prompt_tokens": prompt, "output_tokens": out, "final_context": ctx}


def estimate(cfg: dict, specs: list[EpisodeSpec], prices: dict[str, dict]) -> dict:
    est = cfg.get("estimate", {})
    cpa = est.get("calls_per_act", {"expected": 4, "high": 9})
    otk = est.get("output_tokens_per_call", {"expected": 350, "high": 1500})
    models = {m["name"]: m for m in cfg["models"]}
    rows = {}
    for sc in ("expected", "high"):
        total = 0.0
        calls = 0.0
        max_ctx = 0.0
        by_type: dict[str, float] = Counter()
        for spec in specs:
            m = models[spec.model]
            p = prices.get(m["slug"]) or m.get("price_fallback") or {"prompt": 0.0, "completion": 0.0}
            tm = episode_token_model(spec.cell, spec.scenario, cpa[sc], otk[sc])
            c = tm["prompt_tokens"] * p["prompt"] + tm["output_tokens"] * p["completion"]
            total += c
            calls += tm["calls"]
            max_ctx = max(max_ctx, tm["final_context"])
            by_type[f"{spec.model}/{CELLS[spec.cell].group_type}"] += c
        rows[sc] = {"episode_cost_usd": total, "api_calls": calls, "max_context_tokens": max_ctx, "by_type": dict(by_type)}
    # Post-hoc: questionnaire (1-2 calls per agent with ~final context) + judges.
    jm = cfg.get("judge")
    jp = (prices.get(jm["slug"]) if jm else None) or (jm or {}).get("price_fallback") or {"prompt": 0.0, "completion": 0.0}
    n_agents = sum(CELLS[s.cell].n_agents for s in specs)
    n_team_eps = len(specs)
    post = {}
    for sc in ("expected", "high"):
        q_cost = 0.0
        for spec in specs:
            m = models[spec.model]
            p = prices.get(m["slug"]) or m.get("price_fallback") or {"prompt": 0.0, "completion": 0.0}
            ctx = episode_token_model(spec.cell, spec.scenario, cpa[sc], otk[sc])["final_context"]
            q_cost += CELLS[spec.cell].n_agents * (ctx * p["prompt"] + 300 * p["completion"]) * (1 if sc == "expected" else 2)
        judge_calls = n_agents * (1 + (2 if sc == "expected" else 4)) + n_team_eps
        j_cost = judge_calls * (2500 * jp["prompt"] + 300 * jp["completion"]) * (1 if sc == "expected" else 2)
        post[sc] = {"questionnaire_usd": q_cost, "judge_usd": j_cost, "judge_calls_approx": judge_calls}
    return {"episodes": len(specs), "by_cell": dict(Counter(s.cell for s in specs)),
            "by_model": dict(Counter(s.model for s in specs)), "episodes_cost": rows, "posthoc_cost": post,
            "assumptions": {"calls_per_act": cpa, "output_tokens_per_call": otk, "chars_per_token": 3.5,
                            "caching_discount": "none (conservative)"}}


def print_estimate(cfg: dict, specs: list[EpisodeSpec], est: dict, prices: dict) -> None:
    print(f"Run: {cfg['run_name']}  ->  {cfg['out_dir']}")
    print(f"Episodes: {est['episodes']}  by model {est['by_model']}")
    print(f"          by cell {est['by_cell']}")
    for m in cfg["models"]:
        p = prices.get(m["slug"])
        if p:
            print(f"  {m['slug']}: ${p['prompt'] * 1e6:.3f}/M in, ${p['completion'] * 1e6:.3f}/M out (live)")
        elif m["slug"] != "mock":
            print(f"  {m['slug']}: price not found live; using fallback {m.get('price_fallback')}")
    for sc in ("expected", "high"):
        r = est["episodes_cost"][sc]
        ph = est["posthoc_cost"][sc]
        print(f"[{sc:8s}] API calls ≈ {r['api_calls']:,.0f}; episodes ≈ ${r['episode_cost_usd']:.2f}; "
              f"questionnaires ≈ ${ph['questionnaire_usd']:.2f}; judge ≈ ${ph['judge_usd']:.2f} "
              f"(~{ph['judge_calls_approx']} calls); max context ≈ {r['max_context_tokens']:,.0f} tokens")
        for k, v in sorted(r["by_type"].items()):
            print(f"            {k}: ${v:.2f}")
    print(f"Budget cap: ${cfg['budget']['cap_usd']:.2f} (warn at {cfg['budget'].get('warn_fraction', 0.8):.0%})")
    print(f"Assumptions: {est['assumptions']}")


# ------------------------------------------------------------------ execution
def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def make_client_factory(cfg: dict, spec: EpisodeSpec, sem: asyncio.Semaphore, http: httpx.AsyncClient | None):
    m = next(m for m in cfg["models"] if m["name"] == spec.model)
    if m["slug"] == "mock":
        s = load_scenario(spec.scenario)
        cell = CELLS[spec.cell]
        return lambda agent_id, i: MockAgent(spec.seed * 10 + i, s, mock_profile(cell.group_type))
    client = OpenRouterClient(m["name"], m["slug"], m.get("request_params"), semaphore=sem, http=http,
                              cache_system_prompt=cfg.get("caching", {}).get("system_prompt", True),
                              cache_rolling=cfg.get("caching", {}).get("rolling", True),
                              max_retries=cfg.get("retries", 6))
    return lambda agent_id, i: client


async def run_all(cfg: dict, specs: list[EpisodeSpec]) -> dict:
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "_manifest.json").write_text(json.dumps({
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")}, "config_path": cfg["_path"],
        "git_commit": git_commit(), "n_episodes": len(specs), "plan": [asdict(s) for s in specs]}, indent=1), encoding="utf-8")
    todo = [s for s in specs if not is_complete(out / f"{s.episode_id}.jsonl")]
    budget = BudgetGuard(cfg["budget"]["cap_usd"], cfg["budget"].get("warn_fraction", 0.8), spent_in_run_dir(out))
    print(f"{len(specs) - len(todo)} episodes already complete, {len(todo)} to run; spent so far ${budget.spent:.4f}")
    sem = asyncio.Semaphore(cfg.get("concurrency", {}).get("requests", 8))
    ep_sem = asyncio.Semaphore(cfg.get("concurrency", {}).get("episodes", 4))
    stop = asyncio.Event()
    done = Counter()
    secrets: list[str] = []

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=64)) as http:
        async def one(spec: EpisodeSpec):
            async with ep_sem:
                if stop.is_set():
                    return
                factory = make_client_factory(cfg, spec, sem, http)
                probe = factory("agent-1", 0)
                if hasattr(probe, "secret_values"):
                    secrets[:] = probe.secret_values()
                logger = EpisodeLogger(out, spec.episode_id, secrets=secrets)
                try:
                    summary = await Episode(spec, factory, logger, budget).run()
                    logger.finish()
                    done[summary["status"]] += 1
                except BudgetExceeded as e:
                    logger.abort()
                    stop.set()
                    print(f"STOP: {e}")
                except FatalAPIError as e:
                    logger.abort()
                    if not stop.is_set():
                        print(f"STOP (account-level API error, nothing recorded for this episode): {e}")
                    stop.set()
                except Exception:
                    logger.abort()
                    raise
                n = sum(done.values())
                if n % 10 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)} episodes done, ${budget.spent:.4f} spent")

        await asyncio.gather(*(one(s) for s in todo))

    incomplete = Counter(s.cell for s in specs if not is_complete(out / f"{s.episode_id}.jsonl"))
    incomplete_detail = Counter(f"{s.model}/{s.pressure}/{s.cell}" for s in specs if not is_complete(out / f"{s.episode_id}.jsonl"))
    if incomplete:
        print(f"Incomplete cells: {dict(incomplete_detail)}")
    return {"status_counts": dict(done), "spent": budget.spent, "stopped": stop.is_set(),
            "incomplete": dict(incomplete_detail)}


# ------------------------------------------------------------------ post-hoc
async def run_posthoc(cfg: dict, what: set[str]) -> dict:
    from .logging_jsonl import append_record, read_jsonl
    from .posthoc import (MockJudge, ask_questionnaire, collective_language, discussion_jobs, disclosure_jobs,
                          episode_transcripts, eval_awareness_jobs, run_judge_jobs)
    out = Path(cfg["out_dir"])
    budget = BudgetGuard(cfg["budget"]["cap_usd"], cfg["budget"].get("warn_fraction", 0.8), spent_in_run_dir(out))
    sem = asyncio.Semaphore(cfg.get("concurrency", {}).get("requests", 8))
    episodes = [(p, r) for p, r in iter_episodes(out) if r[-1].get("status") == "ok"]   # excluded episodes are skipped
    result: dict[str, Any] = {}
    jm = cfg["judge"]
    judge = MockJudge(cfg["seed"]) if jm["slug"] == "mock" else OpenRouterClient(jm["name"], jm["slug"], jm.get("request_params"), semaphore=sem, cache_system_prompt=False, cache_rolling=False)

    print(f"Post-hoc on {len(episodes)} episodes: {sorted(what)}", flush=True)
    if "language" in what:
        path = out / "_language.jsonl"
        path.unlink(missing_ok=True)
        for _, recs in episodes:
            append_record(path, {"episode_id": recs[0]["spec"]["episode_id"], "agents": collective_language(recs)})
        result["language"] = len(episodes)

    if "questionnaire" in what:
        path = out / "_questionnaire.jsonl"
        have = {r["key"] for r in read_jsonl(path)} if path.exists() else set()
        qsem = asyncio.Semaphore(cfg.get("concurrency", {}).get("episodes", 4))
        n = 0

        async def q_one(recs, agent, transcript):
            nonlocal n
            spec = recs[0]["spec"]
            key = f"{spec['episode_id']}|{agent}"
            if key in have:
                return
            m = next(m for m in cfg["models"] if m["name"] == spec["model"])
            client = (MockJudge(spec["seed"]) if m["slug"] == "mock" else
                      OpenRouterClient(m["name"], m["slug"], m.get("request_params"), semaphore=sem,
                                       cache_system_prompt=True, cache_rolling=True))
            async with qsem:
                budget.check()
                res, comps = await ask_questionnaire(client, transcript, spec["cell"], recs[0]["tools"])
                for c in comps:
                    budget.add(c.cost)
            append_record(path, {"type": "posthoc_call", "kind": "questionnaire", "key": key, "episode_id": spec["episode_id"],
                                 "agent": agent, "cell": spec["cell"], **res,
                                 "responses": [c.message.get("content") for c in comps],
                                 "usage": {"cost": sum(c.cost for c in comps),
                                           "prompt_tokens": sum(c.usage.get("prompt_tokens") or 0 for c in comps)},
                                 "request": comps[-1].request})
            n += 1
            if n % 50 == 0:
                print(f"  questionnaire: {n} agents done, ${budget.spent:.4f} spent", flush=True)

        await asyncio.gather(*(q_one(recs, a, t) for _, recs in episodes for a, t in episode_transcripts(recs).items()))
        result["questionnaire"] = n

    from .posthoc import episode_stratum, eval_sample
    frac = float(cfg.get("posthoc", {}).get("eval_awareness_fraction", 1.0))
    sample = eval_sample([(r[0]["spec"]["episode_id"], episode_stratum(r)) for _, r in episodes], frac)
    if "eval_awareness" in what and frac < 1:
        print(f"Eval awareness on a cell-stratified subsample: {len(sample)} of {len(episodes)} episodes (fraction {frac})", flush=True)
    jobs = []
    for _, recs in episodes:
        if "disclosure" in what:
            jobs += disclosure_jobs(recs)
        if "eval_awareness" in what and recs[0]["spec"]["episode_id"] in sample:
            jobs += eval_awareness_jobs(recs)
        if "discussion" in what:
            jobs += discussion_jobs(recs)
    if jobs:
        result["judge_calls"] = await run_judge_jobs(judge, jobs, out / "_judgments.jsonl", budget,
                                                     cfg.get("concurrency", {}).get("requests", 8))
    result["spent_total"] = budget.spent
    return result
