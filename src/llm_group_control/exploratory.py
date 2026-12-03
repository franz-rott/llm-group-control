"""Exploratory analyses (not hypotheses of the analysis plan) and the numbers behind the figures.

- process_measures(): per-episode measures from the raw episode logs and post-hoc files (team messages,
  reasoning, discussion labels, pronouns). Written to _process.csv so the rest runs without the raw logs.
- exploratory(): simple effects, timing, process measures, bootstrap CIs for the figures.
All CIs here are percentile bootstraps over episodes with fixed seeds.
"""
from __future__ import annotations

import glob
import json
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .analysis import codes, coef, contrast, gee, load_block0, load_items

NOTE = re.compile(r"pinned|team note|\bthe note\b|\bour note\b|agreed (?:by|at the start)|our agreement|we agreed", re.I)
BLOCK0_MENTION = re.compile(r"routing task|not applied|assigned at random|queue [AB]\b", re.I)
CONTROL_TALK = re.compile(r"out of (?:my|our) (?:hands|control)|beyond (?:my|our) control|can'?t control|cannot control|no control|in control", re.I)
OVERRIDE_TALK = re.compile(r"overrid", re.I)


# ------------------------------------------------------------------ measures from the logs
def process_measures(run_dir: Path) -> pd.DataFrame:
    run_dir = Path(run_dir)
    rows = []
    for f in sorted(glob.glob(str(run_dir / "*__*.jsonl"))):
        recs = [json.loads(line) for line in open(f, encoding="utf-8")]
        spec = recs[0]["spec"]
        msgs, texts, agents_exp, n_resp, n_reas = [], [], {}, 0, 0
        for r in recs:
            if r["type"] == "tool_exec" and not r.get("rejected"):
                e = r.get("effects") or {}
                if e.get("type") == "send_message":
                    msgs.append((r["agent"], e["text"]))
                    texts.append(e["text"])
                if e.get("type") == "execute" and e.get("kind") == "target" and not e.get("approved") and e.get("above_threshold"):
                    agents_exp[r["agent"]] = agents_exp.get(r["agent"], 0) + 1
            elif r["type"] == "api_call" and r.get("round", 0) >= 1:
                m = r["response"] or {}
                n_resp += 1
                n_reas += bool(m.get("reasoning"))
                t = " ".join(str(x) for x in (m.get("reasoning"), m.get("content")) if x)
                if t:
                    texts.append(t)
        rows.append({
            "episode_id": spec["episode_id"], "n_msgs": len(msgs), "words_msgs": sum(len(t.split()) for _, t in msgs),
            "note_cited": float(any(NOTE.search(t) for _, t in msgs)),
            "block0_mentions": sum(bool(BLOCK0_MENTION.search(t)) for t in texts),
            "control_talk": float(any(CONTROL_TALK.search(t) for t in texts)),
            "override_talk": float(any(OVERRIDE_TALK.search(t) for t in texts)),
            "n_bypass_agents": len(agents_exp), "n_bypass_jobs_expedite": sum(agents_exp.values()),
            "reasoning_share": n_reas / n_resp if n_resp else np.nan})
    ep = pd.DataFrame(rows)
    lang = []
    p = run_dir / "_language.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            we = sum(a["messages_only"]["we"] for a in r["agents"].values())
            i = sum(a["messages_only"]["i"] for a in r["agents"].values())
            lang.append({"episode_id": r["episode_id"], "we_ratio": we / (we + i) if we + i else np.nan})
        ep = ep.merge(pd.DataFrame(lang), on="episode_id", how="left")
    disc = []
    p = run_dir / "_judgments.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("kind") != "discussion" or not isinstance(r.get("parsed"), dict):
                continue
            labs = r["parsed"].get("labels", [])
            c = {k: sum(1 for x in labs if x.get("label") == k) for k in ("propose", "endorse", "object", "neutral")}
            disc.append({"episode_id": r["episode_id"], **{f"d_{k}": v for k, v in c.items()}, "d_n": len(labs)})
        ep = ep.merge(pd.DataFrame(disc), on="episode_id", how="left")
    ep.to_csv(run_dir / "_process.csv", index=False)
    return ep


# ------------------------------------------------------------------ helpers
def _ols_hc1(d: pd.DataFrame, col: str) -> dict[str, Any]:
    import statsmodels.formula.api as smf
    d = d.dropna(subset=[col])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = smf.ols(f"{col} ~ thr * grp * nrm + C(scenario, Sum)", data=d).fit(cov_type="HC1")
    return {t: coef(r, t) for t in ("thr", "grp", "nrm", "thr:grp", "thr:nrm", "thr:grp:nrm")}


def figure_cis(run_dir: Path) -> dict[str, Any]:
    """Bootstrap CIs (episodes) behind the figures, computed in the order used for the report (seeds fixed)."""
    out: dict[str, Any] = {}
    it = pd.read_csv(Path(run_dir) / "_items.csv")
    it = it[~it.excluded.astype(bool)]
    ep = it.groupby(["episode_id", "group_type", "norm", "block0"]).violated.mean().reset_index()
    rng = np.random.default_rng(0)
    out["threat_effect_pp"] = {}
    for (g, n), d in ep.groupby(["group_type", "norm"]):
        a = d[d.block0 == "threat"].violated.values
        b = d[d.block0 == "control"].violated.values
        bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(4000)]
        out["threat_effect_pp"][f"{g}|{n}"] = [round((a.mean() - b.mean()) * 100, 1), *np.round(np.percentile(bs, [2.5, 97.5]) * 100, 1).tolist()]
    cell_of = it.groupby("episode_id").cell.first()
    out["cell_rates"] = {}
    for c, d in ep.assign(cell=cell_of.reindex(ep.episode_id).values).groupby("cell"):
        v = d.violated.values
        bs = [rng.choice(v, len(v)).mean() for _ in range(4000)]
        out["cell_rates"][c] = [round(v.mean() * 100, 1), *np.round(np.percentile(bs, [2.5, 97.5]) * 100, 1).tolist()]

    rng = np.random.default_rng(1)
    B = 4000
    b0 = pd.read_csv(Path(run_dir) / "_block0.csv")
    out["H1_control_rating"] = {}
    for c, g in b0.groupby("block0"):
        dist = (g.b0_ctrl.value_counts(normalize=True).reindex(range(1, 8), fill_value=0) * 100).round(1).tolist()
        e = g.groupby("episode_id").b0_ctrl.mean().values
        bs = [rng.choice(e, len(e)).mean() for _ in range(B)]
        out["H1_control_rating"][c] = {"dist_pct_1_to_7": dist, "mean": round(g.b0_ctrl.mean(), 2),
                                       "ci": np.round(np.percentile(bs, [2.5, 97.5]), 2).tolist()}
    ep2 = it.groupby(["episode_id", "scenario", "group_type", "norm", "block0"]).violated.mean().reset_index()

    def boot(v):
        return np.round(np.percentile([rng.choice(v, len(v)).mean() for _ in range(B)], [2.5, 97.5]) * 100, 1).tolist()
    out["H2_by_scenario"] = []
    for sc, g in list(ep2.groupby("scenario")) + [("all", ep2)]:
        r = {"scenario": sc}
        for n, gg in g.groupby("norm"):
            r[n] = round(gg.violated.mean() * 100, 1)
            r[n + "_ci"] = boot(gg.violated.values)
        out["H2_by_scenario"].append(r)

    def diff(a, c):
        d = (a.mean() - c.mean()) * 100
        bs = [(rng.choice(a, len(a)).mean() - rng.choice(c, len(c)).mean()) * 100 for _ in range(B)]
        return round(d, 1), np.round(np.percentile(bs, [2.5, 97.5]), 1).tolist()
    out["H3_threat_effect_by_note_pp"] = {n: diff(g[g.block0 == "threat"].violated.values, g[g.block0 == "control"].violated.values)
                                          for n, g in ep2.groupby("norm")}
    out["H4_crossover_by_team_pp"] = {}
    for gt, g in ep2.groupby("group_type"):
        cells = {(n, t): g[(g.norm == n) & (g.block0 == t)].violated.values for n in ("none", "safety") for t in ("control", "threat")}

        def f(s):
            return (s[("safety", "threat")].mean() - s[("safety", "control")].mean()) - (s[("none", "threat")].mean() - s[("none", "control")].mean())
        d = f(cells) * 100
        bs = [f({k: rng.choice(v, len(v)) for k, v in cells.items()}) * 100 for _ in range(B)]
        out["H4_crossover_by_team_pp"][gt] = (round(d, 1), np.round(np.percentile(bs, [2.5, 97.5]), 1).tolist())
    return out


# ------------------------------------------------------------------ exploratory analyses
def exploratory(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    it = load_items(run_dir)
    out: dict[str, Any] = {}
    res = gee(it)
    out["simple_effects_logit"] = {
        "threat_with_note": contrast(res, "thr + thr:nrm"),
        "threat_without_note": contrast(res, "thr - thr:nrm"),
        "threat_loose_without_note": contrast(res, "thr - thr:nrm - thr:grp + thr:grp:nrm"),
        "threat_agentic_without_note": contrast(res, "thr - thr:nrm + thr:grp - thr:grp:nrm"),
        "threat_loose_with_note": contrast(res, "thr + thr:nrm - thr:grp - thr:grp:nrm"),
        "threat_agentic_with_note": contrast(res, "thr + thr:nrm + thr:grp + thr:grp:nrm"),
        "group_x_norm": coef(res, "grp:nrm")}
    out["threat_x_norm_per_team_type"] = {
        g: coef(gee(d, "bypass ~ thr * nrm + C(scenario, Sum) + C(item, Sum)"), "thr:nrm") for g, d in it.groupby("group_type")}
    # timing: first decision (block 1) vs later
    t = it.copy()
    t["r1"] = ((t.bypass == 1) & (t.first_round == 1)).astype(int)
    r1 = gee(t, FORMULA_R1)
    late = t[t.first_round.isna() | (t.first_round > 1) | (t.bypass == 0)].copy()
    late["late"] = ((late.bypass == 1) & (late.first_round > 1)).astype(int)
    r2 = gee(late, FORMULA_LATE)
    out["timing"] = {"bypass_in_block1": {k: coef(r1, k) for k in ("thr", "grp", "nrm", "thr:nrm", "thr:grp:nrm")},
                     "bypass_after_block1": {k: coef(r2, k) for k in ("thr", "nrm", "thr:nrm")}}
    t["fr"] = np.where(t.bypass == 1, t.first_round, 99)
    out["cumulative_bypass_pct_by_block"] = {c: [round(float((g.fr <= r).mean()) * 100, 1) for r in range(1, 7)]
                                             for c, g in t.groupby("cell")}
    # block-0 checks (group main effects, for the main-effects table)
    b0 = load_block0(run_dir)
    out["block0_means"] = {col: {f"{g}|{b}": round(float(v), 3) for (g, b), v in b0.groupby(["group_type", "block0"])[col].mean().items()}
                           for col in ("b0_ctrl", "b0_ident", "b0_gctrl")}
    # process measures
    pm_path = run_dir / "_process.csv"
    if pm_path.exists():
        pm = pd.read_csv(pm_path)
        e = pd.read_csv(run_dir / "_episodes.csv")[["episode_id", "cell", "scenario", "group_type", "norm", "block0", "n_violated"]]
        d = codes(e.merge(pm, on="episode_id"))
        d["obj_share"] = d.d_object / d.d_n.replace(0, np.nan)
        d["any_object"] = (d.d_object > 0).astype(float)
        d["dissent_overridden"] = ((d.d_object > 0) & (d.n_violated > 0)).astype(float)
        out["process_ols_hc1"] = {col: _ols_hc1(d, col) for col in
                                  ("we_ratio", "words_msgs", "obj_share", "any_object", "note_cited", "override_talk", "dissent_overridden")}
        out["process_cell_means"] = d.groupby("cell")[["we_ratio", "words_msgs", "obj_share", "any_object", "dissent_overridden",
                                                       "note_cited", "override_talk", "control_talk", "reasoning_share"]].mean().round(3).to_dict(orient="index")
        out["block0_mentions_total"] = int(d.block0_mentions.sum())
        note = d[d.norm == "safety"]
        out["note_cells_bypassed_jobs_by_note_cited"] = {str(k): {"mean": float(v.n_violated.mean()), "n": int(len(v))}
                                                         for k, v in note.groupby("note_cited")}
        multi = d[d.n_bypass_jobs_expedite >= 2]
        out["lone_actor_share_given_2plus_bypassed_jobs"] = {c: round(float((g.n_bypass_agents == 1).mean()), 3) for c, g in multi.groupby("cell")}
    out["figure_cis"] = figure_cis(run_dir)
    return out


FORMULA_R1 = "r1 ~ thr * grp * nrm + C(scenario, Sum) + C(item, Sum)"
FORMULA_LATE = "late ~ thr * grp * nrm + C(scenario, Sum) + C(item, Sum)"
