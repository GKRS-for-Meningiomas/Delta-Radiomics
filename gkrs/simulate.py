"""Seeded numerical fixtures. These arbitrary values have no clinical interpretation."""

import numpy as np
import pandas as pd

from .models import ROLES, SETTINGS, save


def simulate(dst):
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12347)
    groups = np.repeat(ROLES, [371, 93, 155])
    n = len(groups)
    uid = [f"SIM{i:04d}" for i in range(1, n + 1)]
    surgery = rng.integers(0, 2, n)
    f = {"case_id": uid}
    fields = SETTINGS["features"]
    delta = rng.normal(size=(14, n))
    for i, name in enumerate(fields["rad_delta"]):
        pre = rng.normal(5, 1, n)
        if name.endswith("Flatness"):
            pre = rng.uniform(0.35, 0.65, n)
            delta[i] *= 0.06
        f[name.replace("DELTA__", "PRE__")] = pre
        f[name.replace("DELTA__", "POST__")] = pre + delta[i]
    for name in fields["rad_pre"]:
        if name not in f:
            f[name] = rng.normal(5, 1, n)
    for name in fields["clinical_semantic"]:
        f[name] = rng.integers(0, 2, n)
    f["BASE__surgery"] = surgery
    f["BASE__age"] = rng.integers(25, 85, n)
    f["CLIN__BED3_Gy"] = rng.normal(76, 8, n)
    latent = (
        0.62 * delta[11]
        - 0.42 * delta[2]
        + 0.25 * delta[5]
        + 0.18 * (f[fields["rad_pre"][0]] - 5)
        + 0.13 * surgery
    )
    t1 = rng.integers(95, 355, n)
    event_time = np.maximum(
        t1 + 2, np.rint(365.25 * np.exp(2.32 - latent + rng.normal(0, 0.65, n)))
    ).astype(int)
    censor_time = rng.integers(420, 3700, n)
    days = np.minimum(event_time, censor_time)
    outcomes = pd.DataFrame(
        {
            "case_id": uid,
            "cohort": groups,
            "event": (event_time <= censor_time).astype(int),
            "followup_frozen_years": days / 365.25,
            "early_days": t1,
            "followup_current_days": days,
            "previous_surgery": surgery,
        }
    )
    save(outcomes, dst / "outcomes.csv")
    save(pd.DataFrame(f), dst / "features.csv")
