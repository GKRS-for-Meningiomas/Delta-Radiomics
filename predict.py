"""Score new numerical examples using a locally generated full-training Delta model."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from gkrs.models import probability, read, transform


def score(folder, examples):
    meta = json.loads((folder / "delta.json").read_text())
    model = xgb.Booster(params={"nthread": 4})
    model.load_model(folder / "delta.ubj")
    df = read(examples)
    names = meta["features"]
    if not df.case_id.is_unique or df.case_id.isna().any():
        raise ValueError("Example keys must be present and unique.")
    raw = df[names].to_numpy(float)
    if not np.isfinite(raw).all():
        raise ValueError("Supply 14 finite T1 minus T0 features per row.")
    z = transform(raw, meta["state"])
    mu = model.predict(xgb.DMatrix(z, nthread=4), output_margin=True).astype(float)
    p = probability(mu[:, None], meta["scale"], meta["gamma"])
    out = pd.DataFrame({"case_id": df.case_id, "aft_score": np.exp(-mu)})
    for j in range(2, 6):
        out[f"probability_{j}y"] = p[:, j - 1]
    return out, meta["synthetic"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path("results/demo/inputs"))
    ap.add_argument("--examples", type=Path, default=Path("examples/delta.csv"))
    args = ap.parse_args()
    out, demo = score(args.model, args.examples)
    print("SYNTHETIC MODEL" if demo else "RESEARCH MODEL", "| Not for clinical use")
    print(out.to_string(index=False))
