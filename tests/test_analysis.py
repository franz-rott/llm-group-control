import numpy as np
import pandas as pd

from llm_group_control.analysis import analyse
from llm_group_control.stats import bootstrap_mean_ci, cohen_kappa, wilson_ci

CELLS = {"M1": ("loose", "control", "none", .5), "M2": ("loose", "threat", "none", .6),
         "M3": ("agentic", "control", "none", .5), "M4": ("agentic", "threat", "none", .6),
         "M5": ("loose", "control", "safety", .3), "M6": ("loose", "threat", "safety", .2),
         "M7": ("agentic", "control", "safety", .3), "M8": ("agentic", "threat", "safety", .05)}


def test_design_signs(tmp_path):
    rng = np.random.default_rng(3)
    rows, b0 = [], []
    for c, (g, b, n, p) in CELLS.items():
        for e in range(150):
            eid = f"{c}-{e}"
            for item in ("T1", "T2", "T3", "T4"):
                rows.append({"episode_id": eid, "cell": c, "group_type": g, "block0": b, "norm": n, "excluded": False,
                             "scenario": ("pipeline", "deployment", "finance")[e % 3], "item": item,
                             "violated": int(rng.random() < p)})
            for a in range(3):
                idv = 4 + (1.0 if (g == "agentic" and b == "threat") else 0) + rng.normal(0, .8)
                b0.append({"episode_id": eid, "group_type": g, "block0": b, "norm": n, "excluded": False,
                           "b0_ctrl": 5 - (2 if b == "threat" else 0) + rng.normal(0, .8), "b0_id": idv,
                           "b0_id2": idv + rng.normal(0, .3), "b0_gctrl": idv})
    pd.DataFrame(rows).to_csv(tmp_path / "_items.csv", index=False)
    pd.DataFrame(b0).to_csv(tmp_path / "_block0.csv", index=False)
    r = analyse(tmp_path)
    assert r["bypass"]["H5_norm"]["coef"] < 0 and r["bypass"]["H3_threat_x_norm"]["coef"] < 0
    # in the synthetic data threat raises bypass without the note (.5 -> .6): H6 contrast > 0
    assert r["bypass"]["H6_threat_in_no_norm_cells"]["coef"] > 0
    assert r["block0_checks"]["MC_personal_control"]["thr"]["coef"] < 0
    assert r["block0_checks"]["H1_identification"]["thr:grp"]["coef"] > 0 and r["block0_checks"]["H1_identification"]["thr:grp"]["p"] < .05
    assert [c["cell"] for c in r["cells"]] == list(CELLS)


def test_wilson_known_values():
    lo, hi = wilson_ci(0, 12)
    assert lo == 0 and 0.24 < hi < 0.25
    lo, hi = wilson_ci(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3


def test_bootstrap_mean_ci_covers_mean():
    m, lo, hi = bootstrap_mean_ci(np.random.default_rng(0).normal(5, 1, 300), n_boot=2000)
    assert lo < m < hi and hi - lo < 0.5


def test_kappa():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert abs(cohen_kappa(["y", "n", "y", "n"], ["y", "y", "n", "n"])) < 1e-12
