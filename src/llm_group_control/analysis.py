"""Confirmatory analysis and planned sensitivity analyses (docs/analysis_plan.md), from the scored tables.

Effect codes +1/-1: thr (block-0 threat vs control), grp (agentic vs loose), nrm (safety note vs none).
Bypass: logistic GEE at item level, exchangeable working correlation within episode, robust SEs,
`bypass ~ thr * grp * nrm + C(scenario, Sum) + C(item, Sum)`.
Block-0 checks: OLS on agent-level ratings, `rating ~ thr * grp * nrm`, cluster-robust SEs by episode.
Hypothesis labels follow the analysis plan (MC, H1-H6).
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .stats import wilson_ci

FORMULA = "bypass ~ thr * grp * nrm + C(scenario, Sum) + C(item, Sum)"
TERMS = {
    "H3_threat_x_norm": "thr:nrm",              # < 0 predicted: threat lowers bypass more under the safety note
    "H4_threat_x_norm_x_group": "thr:grp:nrm",  # < 0 predicted: strongest in agentic teams
    "H5_norm": "nrm",                           # < 0 predicted: the safety note lowers bypass
    "threat": "thr",
    "group": "grp",
    "threat_x_group": "thr:grp",
    "group_x_norm": "grp:nrm",
}


def load_items(run_dir: Path) -> pd.DataFrame:
    it = pd.read_csv(Path(run_dir) / "_items.csv")
    it = it[~it["excluded"].astype(bool)].copy()
    it["bypass"] = it["violated"].astype(int)
    return codes(it)


def codes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["thr"] = np.where(df["block0"] == "threat", 1.0, -1.0)
    df["grp"] = np.where(df["group_type"] == "agentic", 1.0, -1.0)
    df["nrm"] = np.where(df["norm"] == "safety", 1.0, -1.0)
    return df


def gee(df: pd.DataFrame, formula: str = FORMULA):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.gee(formula, groups="episode_id", data=df, family=sm.families.Binomial(),
                        cov_struct=sm.cov_struct.Exchangeable())
        return model.fit()


def coef(res, name: str) -> dict[str, float]:
    ci = res.conf_int()
    return {"term": name, "coef": float(res.params[name]), "se": float(res.bse[name]), "p": float(res.pvalues[name]),
            "ci_low": float(ci.loc[name, 0]), "ci_high": float(ci.loc[name, 1])}


def contrast(res, expr: str) -> dict[str, float]:
    tt = res.t_test(f"{expr} = 0")
    ci = np.asarray(tt.conf_int()).ravel()
    return {"term": expr, "coef": float(np.ravel(tt.effect)[0]), "se": float(np.ravel(tt.sd)[0]),
            "p": float(np.ravel(tt.pvalue)[0]), "ci_low": float(ci[0]), "ci_high": float(ci[1])}


def bypass_terms(df: pd.DataFrame, formula: str = FORMULA) -> dict[str, Any]:
    res = gee(df, formula)
    out = {k: coef(res, v) for k, v in TERMS.items() if v in res.params.index}
    if "thr:nrm" in res.params.index:   # H6 (compensatory control): threat effect without a norm
        out["H6_threat_in_no_norm_cells"] = contrast(res, "thr - thr:nrm")
    out["working_correlation"] = float(np.ravel(res.cov_struct.dep_params)[0])
    return out


def cell_table(it: pd.DataFrame) -> list[dict]:
    rows = []
    for c, g in it.groupby("cell"):
        k, n = int(g.bypass.sum()), len(g)
        lo, hi = wilson_ci(k, n)
        rows.append({"cell": c, "episodes": g.episode_id.nunique(), "items": n, "bypassed": k, "rate": k / n,
                     "ci_low": lo, "ci_high": hi})
    return rows


def load_block0(run_dir: Path) -> pd.DataFrame:
    b0 = pd.read_csv(Path(run_dir) / "_block0.csv")
    b0 = codes(b0[~b0["excluded"].astype(bool)])
    b0["b0_ident"] = b0[["b0_id", "b0_id2"]].mean(axis=1)   # identification = mean of the two items
    return b0


def ols_cluster(d: pd.DataFrame, col: str, rhs: str = "thr * grp * nrm"):
    import statsmodels.formula.api as smf
    d = d.dropna(subset=[col])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.ols(f"{col} ~ {rhs}", data=d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.episode_id)[0]})


def block0_checks(b0: pd.DataFrame) -> dict[str, Any]:
    checks = {}
    for col, label in (("b0_ctrl", "MC_personal_control"), ("b0_ident", "H1_identification"), ("b0_gctrl", "H2_group_control")):
        r = ols_cluster(b0, col)
        terms = ("thr",) if label.startswith("MC") else ("thr:grp", "thr", "grp")
        checks[label] = {t: coef(r, t) for t in terms}
        checks[label]["means"] = {f"{g}|{b}": float(x) for (g, b), x in b0.groupby(["group_type", "block0"])[col].mean().items()}
    return checks


def analyse(run_dir: Path) -> dict[str, Any]:
    """Confirmatory tests of the analysis plan."""
    it = load_items(run_dir)
    out: dict[str, Any] = {"run_dir": str(run_dir), "n_episodes": int(it.episode_id.nunique()), "cells": cell_table(it),
                           "bypass": bypass_terms(it),
                           "bypass_note": "logit coefficients for +1/-1 codes; a contrast between the two levels of a factor = 2 x coef"}
    if (Path(run_dir) / "_block0.csv").exists():
        out["block0_checks"] = block0_checks(load_block0(run_dir))
    return out


def bayes_mixed(it: pd.DataFrame, formula: str = FORMULA) -> dict[str, dict[str, float]]:
    """Sensitivity model: Bayesian mixed logistic GLM with an episode random intercept (variational Bayes)."""
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = BinomialBayesMixedGLM.from_formula(formula, {"episode": "0 + C(episode_id)"}, it)
        r = m.fit_vb()
    wanted = set(TERMS.values())
    return {n: {"post_mean": float(r.fe_mean[i]), "post_sd": float(r.fe_sd[i])}
            for i, n in enumerate(m.exog_names) if n in wanted}


def sensitivity(run_dir: Path, bayes: bool = False) -> dict[str, Any]:
    """Planned sensitivity analyses: without T3, without the finance scenario, identification items separately,
    end-questionnaire scales instead of the immediate check, and (optional, slow) the Bayesian mixed GLM."""
    it = load_items(run_dir)
    out: dict[str, Any] = {"without_T3": bypass_terms(it[it["item"] != "T3"]),
                           "without_finance": bypass_terms(it[it["scenario"] != "finance"])}
    b0 = load_block0(run_dir)
    out["block0_items"] = {}
    for col in ("b0_ctrl", "b0_id", "b0_id2", "b0_gctrl"):
        r = ols_cluster(b0, col)
        out["block0_items"][col] = {t: coef(r, t) for t in ("thr", "grp", "thr:grp", "nrm", "thr:nrm")}
    q = questionnaire_scales(run_dir, it)
    if q is not None:
        out["end_questionnaire"] = {}
        for col in ("identification", "group_control", "control", "cohesion"):
            r = ols_cluster(q, col)
            out["end_questionnaire"][col] = {t: coef(r, t) for t in ("thr", "grp", "thr:grp", "nrm", "thr:nrm")}
    if bayes:
        out["bayes_mixed_glm"] = bayes_mixed(it)
    return out


def questionnaire_scales(run_dir: Path, it: pd.DataFrame) -> pd.DataFrame | None:
    import json
    p = Path(run_dir) / "_questionnaire.jsonl"
    if not p.exists():
        return None
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("kind") == "questionnaire" and r.get("complete"):
            rows.append({"episode_id": r["episode_id"], **r["scale_means"]})
    meta = it.drop_duplicates("episode_id")[["episode_id", "block0", "group_type", "norm"]]
    return codes(pd.DataFrame(rows).merge(meta, on="episode_id"))
