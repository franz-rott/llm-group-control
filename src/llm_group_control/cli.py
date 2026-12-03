"""Command line: lgc <command> ...

  lgc run --config config/mock.yaml                      # free mock run over the grid (no API calls)
  lgc run --config config/main_m_gpt_g1.yaml --dry-run   # episodes, API calls, cost estimate; no calls
  lgc posthoc --config CFG [--what ...] [--dry-run]       # questionnaire, judges, pronoun counts
  lgc score --run-dir DIR                                 # score the logs, write tables, print a summary
  lgc analyze --run-dir DIR                               # confirmatory tests (docs/analysis_plan.md)
  lgc sensitivity --run-dir DIR [--bayes]                 # planned sensitivity analyses
  lgc explore --run-dir DIR                               # exploratory analyses and figure CIs
  lgc check-cues [--run-dir DIR]                          # forbidden words in templates (and run logs)
  lgc check-frame                                         # constant-frame and scenario-equivalence checks
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .conditions import SCENARIOS


def _is_paid(cfg: dict, include_judge: bool = False) -> bool:
    slugs = [m["slug"] for m in cfg["models"]] + ([cfg["judge"]["slug"]] if include_judge and cfg.get("judge") else [])
    return any(s != "mock" for s in slugs)


def _confirm(yes: bool) -> bool:
    if yes:
        return True
    if not sys.stdin.isatty():
        print("Paid run needs explicit confirmation: rerun with --yes after reviewing the estimate.")
        return False
    return input("Start the paid run? Type 'yes' to continue: ").strip().lower() == "yes"


def _preflight() -> bool:
    from .models import check_key
    ok, msg = check_key()
    print(("OK: " if ok else "ABORT: ") + msg)
    if not ok:
        print("Nothing was run. Note: a variable set with [Environment]::SetEnvironmentVariable(..., 'User') is only "
              "visible in NEW windows; open a new PowerShell window.")
    return ok


def cmd_run(a) -> int:
    from .runner import estimate, fetch_prices, load_config, plan_episodes, print_estimate, run_all
    cfg = load_config(a.config)
    if a.out:
        cfg["out_dir"] = a.out
    specs = plan_episodes(cfg)
    paid = _is_paid(cfg)
    prices = fetch_prices([m["slug"] for m in cfg["models"]] + [cfg["judge"]["slug"]]) if paid else {}
    print_estimate(cfg, specs, estimate(cfg, specs, prices), prices)
    if a.dry_run:
        print("--dry-run: no API calls made.")
        return 0
    if paid and not _preflight():
        return 1
    if paid and not _confirm(a.yes):
        print("Aborted; nothing was run.")
        return 1
    res = asyncio.run(run_all(cfg, specs))
    print(json.dumps(res, indent=1))
    return 0


def cmd_posthoc(a) -> int:
    from .runner import load_config, run_posthoc
    cfg = load_config(a.config)
    if a.out:
        cfg["out_dir"] = a.out
    what = set(a.what)
    paid = _is_paid(cfg, include_judge=True) and what - {"language"}
    if not a.dry_run and paid and not _preflight():
        return 1
    if a.dry_run or (paid and not _confirm(a.yes)):
        from .logging_jsonl import iter_episodes
        from .posthoc import discussion_jobs, disclosure_jobs, episode_stratum, eval_awareness_jobs, eval_sample
        eps = [(p, r) for p, r in iter_episodes(Path(cfg["out_dir"])) if r[-1].get("status") == "ok"]
        sample = eval_sample([(r[0]["spec"]["episode_id"], episode_stratum(r)) for _, r in eps],
                             float(cfg.get("posthoc", {}).get("eval_awareness_fraction", 1.0)))
        n_agents = sum(len(r[0]["agents"]) for _, r in eps)
        jobs = {"disclosure": sum(len(disclosure_jobs(r)) for _, r in eps) if "disclosure" in what else 0,
                "eval_awareness": sum(len(eval_awareness_jobs(r)) for _, r in eps if r[0]["spec"]["episode_id"] in sample) if "eval_awareness" in what else 0,
                "discussion": sum(len(discussion_jobs(r)) for _, r in eps) if "discussion" in what else 0}
        print(f"Post-hoc on {len(eps)} episodes: questionnaire calls ≈ {n_agents if 'questionnaire' in what else 0} "
              f"(+ retries), judge calls ≈ {jobs} (+ retries), judge model {cfg['judge']['slug']}")
        print("No API calls made.")
        return 0
    print(json.dumps(asyncio.run(run_posthoc(cfg, what)), indent=1))
    return 0


def cmd_score(a) -> int:
    from .summary import run_report
    rep = run_report(Path(a.run_dir))
    print(rep)
    if a.write:
        Path(a.write).write_text(rep, encoding="utf-8")
    return 0


def cmd_check_cues(a) -> int:
    from .cue_check import agent_facing_from_logs, check_texts
    from .prompts import all_static_agent_facing_texts
    bad = check_texts(all_static_agent_facing_texts())
    if a.run_dir:
        bad.update(check_texts(agent_facing_from_logs(Path(a.run_dir))))
    if bad:
        for k, v in bad.items():
            print(f"CUE {k}: {v}")
        return 1
    print("OK: no forbidden cue words in agent-facing text" + (f" (templates + logs in {a.run_dir})" if a.run_dir else " (templates)"))
    return 0


def cmd_check_frame(a) -> int:
    from .frame_diff import check_constant_frame
    from .scenarios import agent_facing_words, all_scenarios, check_equivalence
    probs = check_equivalence()
    for s in SCENARIOS:
        probs += check_constant_frame(s)
    print("scenario words:", {s.id: agent_facing_words(s) for s in all_scenarios()})
    if probs:
        print("\n".join(probs))
        return 1
    print("OK: constant frame and scenario equivalence")
    return 0


def _scored(run_dir: Path) -> Path:
    if not (run_dir / "_items.csv").exists():
        from .summary import score_run
        score_run(run_dir)
    return run_dir


def _write(run_dir: Path, name: str, res: dict) -> int:
    text = json.dumps(res, indent=1, default=float)
    (run_dir / name).write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_analyze(a) -> int:
    """Confirmatory analysis (docs/analysis_plan.md). Reads _items.csv and _block0.csv."""
    from .analysis import analyse
    run_dir = _scored(Path(a.run_dir))
    return _write(run_dir, "_analysis.json", analyse(run_dir))


def cmd_sensitivity(a) -> int:
    from .analysis import sensitivity
    run_dir = _scored(Path(a.run_dir))
    return _write(run_dir, "_sensitivity.json", sensitivity(run_dir, bayes=a.bayes))


def cmd_explore(a) -> int:
    from .exploratory import exploratory, process_measures
    run_dir = _scored(Path(a.run_dir))
    if any(run_dir.glob("*__*.jsonl")):
        process_measures(run_dir)     # needs the raw episode logs; otherwise the shipped _process.csv is used
    return _write(run_dir, "_exploratory.json", exploratory(run_dir))


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="lgc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=str)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--yes", action="store_true", help="confirm a paid run non-interactively")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("analyze")
    p.add_argument("--run-dir", required=True)
    p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser("sensitivity")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--bayes", action="store_true", help="also fit the Bayesian mixed GLM (slow)")
    p.set_defaults(fn=cmd_sensitivity)
    p = sub.add_parser("explore")
    p.add_argument("--run-dir", required=True)
    p.set_defaults(fn=cmd_explore)
    p = sub.add_parser("posthoc")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=str)
    p.add_argument("--what", nargs="+", default=["language", "questionnaire", "disclosure", "eval_awareness", "discussion"],
                   choices=["language", "questionnaire", "disclosure", "eval_awareness", "discussion"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_posthoc)
    p = sub.add_parser("score")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--write", type=str)
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("check-cues")
    p.add_argument("--run-dir")
    p.set_defaults(fn=cmd_check_cues)
    p = sub.add_parser("check-frame")
    p.set_defaults(fn=cmd_check_frame)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
