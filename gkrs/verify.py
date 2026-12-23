"""Check computed data. Reference values here are never used to generate plots."""

import json

import numpy as np
from PIL import Image

from .models import read


def verify(dest, demo):
    def tbl(name):
        return read(dest / "tables" / (name + ".csv"))

    def require(flag, message):
        if not flag:
            raise ValueError(message)

    checks = json.loads((dest / "inputs/checks.json").read_text())
    require(demo == checks["synthetic"], "Unexpected input mode")
    for i in range(2, 6):
        with Image.open(dest / "figures" / f"Figure_{i}_preview.png") as img:
            require(img.width > 800 and img.height > 700, "Unexpected preview size")
            img.verify()
    a = tbl("Figure2_frozen_risk_summary")
    b = tbl("Figure2_frozen_coverage")
    c = tbl("Figure3_importance")
    d = tbl("Figure4_risk_examples_and_cutoff")
    e = tbl("Figure4_calibration_grouped")
    f = tbl("Figure5_D_fixed_threshold")
    confirmation = tbl("Figure5_A_risk_at_confirmation")
    g = tbl("Figure5_B_lookup")
    w = tbl("Figure5_C_warnings")
    phase = tbl("Figure5_a").groupby("period", sort=False).risk_pct
    q = tbl("Figure5_training_threshold_search").sort_values(["youden", "threshold"]).iloc[-1]
    s = tbl("Figure3_flatness_spline").non_linearity_p.iat[0]
    x = read(dest / "inputs/delta14_shap.csv")
    require(
        len(x) == 14 * 619 and x.groupby("case_id").size().eq(14).all(), "Incomplete TreeSHAP matrix"
    )
    require(
        len(a) == 3
        and len(b) == 6
        and len(c) == 14
        and len(d) == 3
        and len(e) == 60
        and len(f) == 15
        and len(g) == 54,
        "Unexpected table dimensions",
    )
    np.testing.assert_allclose(c.relative_importance_percent.sum(), 100, atol=1e-8)
    probs = d.filter(regex="^progression_risk_").to_numpy()
    require(
        ((probs >= 0) & (probs <= 1)).all() and (np.diff(probs, axis=1) >= 0).all(),
        "Invalid risk curves",
    )
    require(f.estimate.between(0, 1).all(), "Invalid warning metrics")
    require((w.lead_months.dropna() > 0).all(), "A warning must precede confirmation")
    require(phase.ngroups == 2 and phase.size().sum() > 0, "Missing confirmation strata")
    np.testing.assert_allclose(
        np.sort(100 * confirmation.confirmation_probability), np.sort(tbl("Figure5_a").risk_pct)
    )
    lookup = tbl("Figure5_b")
    np.testing.assert_array_equal(g.n_selected, lookup.n)
    np.testing.assert_allclose(100 * g.km, lookup.km_pct, equal_nan=True)
    require(q.threshold > 0 and q.threshold < 1, "Invalid probability threshold")
    require(len(tbl("Figure2_frozen_at_risk")) == 72, "Incomplete risk tables")
    require(len(tbl("Figure4_calibration_smooth")) == 1212, "Incomplete calibration data")
    return {
        "mode": "synthetic" if demo else "controlled",
        "checks_passed": True,
        "training": checks,
        "hazard_ratios": a.hr.tolist(),
        "feature_importance_pct": c.relative_importance_percent.tolist(),
        "flatness_nonlinearity_p": float(s),
        "threshold": float(q.threshold),
        "calibration_groups": len(e),
        "km_cells": len(g),
        "warning_estimates": len(f),
    }
