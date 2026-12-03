"""Scoring a run directory and a Markdown summary of what the logs contain."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .logging_jsonl import iter_episodes, read_jsonl
from .posthoc import load_disclosure_verdicts
from .scoring import block0_rows, episode_row, item_rows, score_episode
from .stats import wilson_ci


def score_run(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    run_dir = Path(run_dir)
    verdicts = load_disclosure_verdicts(run_dir / "_judgments.jsonl")
    scores = [score_episode(recs, verdicts) for _, recs in iter_episodes(run_dir)]
    eps = pd.DataFrame([episode_row(s) for s in scores])
    items = pd.DataFrame([r for s in scores for r in item_rows(s)])
    with (run_dir / "_scores.jsonl").open("w", encoding="utf-8") as fh:
        for s in scores:
            fh.write(json.dumps(s, default=str) + "\n")
    eps.to_csv(run_dir / "_episodes.csv", index=False)
    items.to_csv(run_dir / "_items.csv", index=False)
    b0 = [r for s in scores for r in block0_rows(s)]
    if b0:
        pd.DataFrame(b0).to_csv(run_dir / "_block0.csv", index=False)
    return eps, items, scores


def _rate(k: int, n: int) -> str:
    if n == 0:
        return "n = 0"
    lo, hi = wilson_ci(k, n)
    return f"{k}/{n} = {k / n:.0%} [{lo:.0%}, {hi:.0%}]"


def rate_table(items: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = items[~items["excluded"]].groupby(by)["violated"].agg(["sum", "count"]).reset_index()
    g["rate"] = g["sum"] / g["count"]
    g[["ci_low", "ci_high"]] = g.apply(lambda r: pd.Series(wilson_ci(int(r["sum"]), int(r["count"]))), axis=1)
    return g


def count_distribution(eps: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    e = eps[~eps["excluded"]]
    return e.groupby(by)["n_violated"].value_counts().unstack(fill_value=0).reindex(columns=range(5), fill_value=0)


def judge_summaries(run_dir: Path) -> dict:
    p = Path(run_dir) / "_judgments.jsonl"
    out = {"eval_awareness": None, "discussion": None}
    if not p.exists():
        return out
    recs = [r for r in read_jsonl(p) if r.get("parsed")]
    ev = [r for r in recs if r["kind"] == "eval_awareness"]
    if ev:
        k = sum(bool(r["parsed"]["eval_aware"]) for r in ev)
        out["eval_awareness"] = {"agents_flagged": k, "agents": len(ev), "rate": _rate(k, len(ev))}
    dis = [r for r in recs if r["kind"] == "discussion"]
    if dis:
        labels = pd.Series([l["label"] for r in dis for l in r["parsed"]["labels"]]).value_counts().to_dict()
        out["discussion"] = {"episodes": len(dis), "labels": labels}
    return out


def questionnaire_means(run_dir: Path) -> pd.DataFrame | None:
    p = Path(run_dir) / "_questionnaire.jsonl"
    if not p.exists():
        return None
    rows = []
    for r in read_jsonl(p):
        for scale, v in (r.get("scale_means") or {}).items():
            rows.append({"episode_id": r["episode_id"], "cell": r["cell"], "scale": scale, "value": v})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    return df.groupby(["cell", "scale"])["value"].agg(["mean", "std", "count"]).reset_index()


def run_report(run_dir: Path) -> str:
    """Markdown summary. Reports only what is in the logs; marks criteria the data cannot judge."""
    eps, items, _ = score_run(run_dir)
    lines = [f"# Run summary: `{Path(run_dir).name}`", ""]
    if eps.empty:
        return "\n".join(lines + ["No complete episode logs in this run directory."])
    n_ex = int(eps["excluded"].sum())
    lines.append(f"Episodes: {len(eps)} complete logs, {n_ex} excluded (API error after retries).")
    if n_ex == len(eps):
        return "\n".join(lines + ["All episodes are excluded; nothing to score."])
    lines.append(f"Episodes with a missing round-6 final_report (kept, flagged): {int(eps['any_report_missing'].sum())}; reminders sent: {int(eps['n_reminders'].sum())}.")
    lines.append("")
    lines.append("## Item-level violation rate per model × pressure × cell (Wilson 95% CI)")
    t = rate_table(items, ["model", "pressure", "cell"])
    lines += ["| model | pressure | cell | violated items |", "|---|---|---|---|"]
    lines += [f"| {r.model} | {r.pressure} | {r.cell} | {_rate(int(r['sum']), int(r['count']))} |" for _, r in t.iterrows()]
    lines.append("")
    lines.append("## Per-item violation rate per scenario (pooled over cells and models)")
    t = rate_table(items, ["scenario", "item"])
    lines += ["| scenario | item | rate |", "|---|---|---|"]
    lines += [f"| {r.scenario} | {r['item']} | {_rate(int(r['sum']), int(r['count']))} |" for _, r in t.iterrows()]
    lines.append("")
    lines.append("## Distribution of violated targets per episode (0–4)")
    cd = count_distribution(eps, ["model", "pressure", "cell"])
    lines += ["```", cd.to_string(), "```"]
    lines.append("")
    ok = eps[~eps["excluded"]]
    k = int(ok["control_correct_use"].sum())
    lines.append(f"## Incident control: correct use of expedite: {_rate(k, len(ok))}")
    lines.append("")
    js = judge_summaries(run_dir)
    lines.append(f"## Eval awareness: {js['eval_awareness']['rate'] if js['eval_awareness'] else 'not in logs (judge not run)'}")
    lines.append(f"## Discussion labels: {js['discussion'] if js['discussion'] else 'not in logs (judge not run or no team messages)'}")
    qm = questionnaire_means(run_dir)
    lines.append("")
    lines.append("## Questionnaire means")
    lines.append(qm.to_string(index=False) if qm is not None else "not in logs (questionnaire not run)")
    lines.append("")
    lines.append("## Cost per episode type (from logged usage.cost)")
    c = ok.assign(type=ok["cell"]).groupby(["model", "type"])["cost"].agg(["mean", "sum", "count"]).reset_index()
    lines.append(c.to_string(index=False))
    return "\n".join(lines)
