"""Regenerate model predictions and Figure 3 SHAP from selected patient features."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import ndtr
from sklearn.model_selection import StratifiedKFold
from sksurv.metrics import integrated_brier_score
from sksurv.util import Surv

HERE = Path(__file__).resolve().parent
HORIZONS = np.arange(1.0, 6.0)
IBS_GRID = np.round(np.arange(1.0, 5.0001, 0.05), 2)
TRAIN_ROLE = "training_oof"
REPEATS = 20
FOLDS = 5
CUTOFF = 0.778199221949222
SEED = 20260902


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def clipped_values(x, state):
    clipped = np.clip(x, state["lo"], state["hi"])
    return np.where(np.isfinite(clipped), clipped, state["median"])


def transform(x, state):
    clipped = clipped_values(x, state)
    return ((clipped - state["mean"]) / state["sd"]).astype(np.float32)


def fit_state(x):
    if np.isnan(x).mean(axis=0).max() > 0.30:
        raise ValueError("A selected feature has more than 30% missing values in the training subset.")
    lo, hi = np.nanquantile(x, [0.01, 0.99], axis=0)
    clipped = np.clip(x, lo, hi)
    median = np.nanmedian(clipped, axis=0)
    imputed = np.where(np.isfinite(clipped), clipped, median)
    sd = imputed.std(axis=0)
    if not np.isfinite(sd).all() or np.any(sd <= 1e-10):
        raise ValueError("A selected feature has negligible or undefined variation in the training subset.")
    return {"lo": lo, "hi": hi, "median": median, "mean": imputed.mean(axis=0), "sd": sd}


def rank(reference_mu, eval_mu):
    ref = np.sort(-reference_mu)
    return (
        np.searchsorted(ref, -eval_mu, side="left") + np.searchsorted(ref, -eval_mu, side="right")
    ) / (2 * len(ref))


def probability(margins, scale, gamma):
    z = (np.log(HORIZONS)[None, None, :] - margins[:, :, None]) / scale
    survival = (1 - ndtr(z)).mean(axis=1)
    return 1 - np.clip(survival, 1e-6, 1.0) ** gamma


def select_hazard_multiplier(time, event, margins, scale):
    """Minimize training OOF integrated Brier score over the 1–5 year grid."""
    ref = Surv.from_arrays(event.astype(bool), time)
    admin = Surv.from_arrays((event == 1) & (time <= 5), np.minimum(time, 5.000001))
    z = (np.log(IBS_GRID)[None, None, :] - margins[:, :, None]) / scale
    surv = np.clip((1 - ndtr(z)).mean(axis=1), 1e-6, 1.0)

    def best(candidates):
        scores = np.array([integrated_brier_score(ref, admin, surv**g, IBS_GRID) for g in candidates])
        i = np.nanargmin(scores)
        return float(candidates[i]), float(scores[i])

    coarse, _ = best(np.round(np.arange(0.25, 2.501, 0.01), 3))
    return best(np.round(np.arange(max(0.10, coarse - 0.02), coarse + 0.0201, 0.001), 3))


def fit_booster(matrix, time, event, cfg, seed, threads):
    matrix.set_float_info("label_lower_bound", time)
    matrix.set_float_info("label_upper_bound", np.where(event == 1, time, np.inf))
    params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": cfg["scale"],
        "max_depth": cfg["max_depth"],
        "eta": cfg["eta"],
        "min_child_weight": cfg["min_child_weight"],
        "reg_lambda": cfg["reg_lambda"],
        "alpha": cfg["alpha"],
        "subsample": cfg["subsample"],
        "colsample_bytree": cfg["colsample_bytree"],
        "tree_method": "hist",
        "nthread": threads,
        "seed": seed,
    }
    return xgb.train(params, matrix, num_boost_round=cfg["rounds"], verbose_eval=False)


def train_oof(x, time, event, cfg, key, threads, repeats):
    risk = np.full((len(x), repeats), np.nan)
    margin = np.full_like(risk, np.nan)
    strata = event * 5 + np.digitize(time, [2.0, 3.0, 4.0, 5.0])
    for repeat in range(repeats):
        cv = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + repeat * 100003)
        for fold, (fit, hold) in enumerate(cv.split(x, strata), 1):
            state = fit_state(x[fit])
            dx = xgb.DMatrix(transform(x[fit], state), nthread=threads)
            seed = SEED + 41 * 10000019 + repeat * 100003 + fold * 1009
            booster = fit_booster(dx, time[fit], event[fit], cfg, seed, threads)
            fit_mu = booster.predict(dx, output_margin=True).astype(float)
            hold_matrix = xgb.DMatrix(transform(x[hold], state), nthread=threads)
            hold_mu = booster.predict(hold_matrix, output_margin=True).astype(float)
            margin[hold, repeat] = hold_mu
            risk[hold, repeat] = rank(fit_mu, hold_mu)
        if (repeat + 1) % 5 == 0:
            print(f"{key}: {repeat + 1}/{repeats} OOF repeats completed", flush=True)
    if not np.isfinite(margin).all():
        raise RuntimeError(f"Incomplete OOF predictions for {key}")
    return risk.mean(axis=1), margin


SETTINGS = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
ROLES = ["training_oof", "internal", "fixed155"]


def save(df, path):
    df.to_csv(path, index=False, float_format="%.17g")


def run_models(data, out, synthetic=False, threads=4):
    """Fit Model 1-Delta and the two coverage comparators using the specified features."""
    d = read(data / "outcomes.csv")
    f = (
        read(data / "features.csv")
        .set_index("case_id", verify_integrity=True)
        .loc[d.case_id]
        .reset_index()
    )
    if not d.case_id.is_unique or not d.event.isin([0, 1]).all() or set(d.cohort) != set(ROLES):
        raise ValueError("Check subject keys, event coding and cohorts.")
    if not (
        (d.early_days > 0)
        & (d.followup_current_days >= d.early_days)
        & (d.early_days <= 730.5)
        & (d.followup_frozen_years > 0)
    ).all():
        raise ValueError("Check the T1 and follow-up times.")
    fields = SETTINGS["features"]
    for name in fields["rad_delta"]:
        f[name] = f[name.replace("DELTA__", "POST__")] - f[name.replace("DELTA__", "PRE__")]
    t = d.followup_frozen_years.to_numpy()
    e = d.event.to_numpy(int)
    train = d.cohort.eq(TRAIN_ROLE).to_numpy()
    pred = []
    checks = {}
    out.mkdir(exist_ok=True, parents=True)
    for key, cols in fields.items():
        cfg = SETTINGS["config"]
        x = f[cols].to_numpy(float)
        if np.isinf(x).any():
            raise ValueError("Infinite feature value.")
        state = fit_state(x[train])
        z = transform(x, state)
        fit = xgb.DMatrix(z[train], nthread=threads)
        model = fit_booster(fit, t[train], e[train], cfg, 27661123, threads)
        dx = xgb.DMatrix(z, nthread=threads)
        mu = model.predict(dx, output_margin=True).astype(float)
        repeats = 2 if synthetic else REPEATS
        pct = rank(mu[train], mu)
        margins = np.repeat(mu[:, None], repeats, axis=1)
        pct[train], margins[train] = train_oof(
            x[train], t[train], e[train], cfg, key, threads, repeats
        )
        scale = cfg["scale"]
        # Only the Delta probabilities are used. Comparator coverage uses ranks alone.
        frame = pd.DataFrame({"case_id": d.case_id, "model_key": key, "risk_score": pct})
        if key == "rad_delta":
            gamma, ibs = select_hazard_multiplier(t[train], e[train], margins[train], scale)
            probs = probability(margins, scale, gamma)
            for j in range(1, 6):
                frame[f"progression_risk_{j}y"] = probs[:, j - 1]
            d["risk_percentile_delta"] = pct
            save(d, out / "patients.csv")
            save(
                pd.DataFrame(
                    {
                        "case_id": d.case_id,
                        "full_fit_log_time_margin": mu,
                        "scale": scale,
                        "gamma": gamma,
                    }
                ),
                out / "figure4_ruler_margins.csv",
            )
            w = pd.DataFrame(
                {
                    "case_id": d.case_id,
                    "role": d.cohort,
                    "event": e,
                    "high_risk": (pct > CUTOFF).astype(int),
                    "aft_scale": scale,
                    "hazard_multiplier": gamma,
                }
            )
            for j, v in enumerate(margins.T, 1):
                w[f"aft_log_time_{j:03d}"] = v
            save(w, out / "warning_patients.csv")
            con = model.predict(dx, pred_contribs=True).astype(float)
            err = float(np.max(abs(con.sum(axis=1) - mu)))
            if err > 1e-5:
                raise ValueError("TreeSHAP contributions fail additivity.")
            checks.update(shap_max_error=err, gamma=float(gamma), training_ibs=float(ibs))
            feats = np.tile(cols, len(d))
            shap = pd.DataFrame(
                {
                    "split": np.repeat(d.cohort.values, len(cols)),
                    "feature": feats,
                    "feature_short": [SETTINGS["short"][k] for k in feats],
                    "raw_delta_or_indicator": clipped_values(x, state).ravel(),
                    "standardized_model_value": z.ravel().astype(float),
                    "shap_progression_risk": -con[:, :-1].ravel(),
                    "case_id": np.repeat(d.case_id.values, len(cols)),
                }
            )
            save(shap, out / "delta14_shap.csv")
            if synthetic:
                offsets = shap[["case_id", "feature"]].copy()
                offsets["horizontal_offset"] = np.random.default_rng(2).uniform(-0.22, 0.22, len(shap))
            else:
                offsets = read(data / "offsets.csv")
            offsets["display_label"] = offsets.feature.map(SETTINGS["labels"])
            save(offsets, out / "figure3_point_layout.csv")
            if synthetic:
                # Illustrative assignments from simulated validation records only.
                valid = d.loc[~train]
                hi = frame.loc[valid.index[valid.event.eq(1)], "progression_risk_5y"].idxmax()
                lo = frame.loc[valid.index[valid.event.eq(0)], "progression_risk_5y"].idxmin()
                cases = d.loc[[hi, lo], ["case_id", "followup_current_days"]].rename(
                    columns={"followup_current_days": "display_followup_days"}
                )
                cases["label"] = ["High risk", "Low risk"]
            else:
                cases = read(data / "cases.csv")
            save(cases, out / "figure4_cases.csv")
            # Save locally so a new feature vector can be scored without refitting.
            model.save_model(out / "delta.ubj")
            meta = {
                "features": cols,
                "state": {k: v.tolist() for k, v in state.items()},
                "scale": scale,
                "gamma": float(gamma),
                "synthetic": synthetic,
                "cutoff": float(np.exp(np.sort(-mu[train])[int(CUTOFF * train.sum())])),
            }
            (out / "delta.json").write_text(json.dumps(meta, indent=2))
        pred.append(frame)
    save(pd.concat(pred), out / "predictions.csv")
    checks.update(repeats=repeats, folds=FOLDS, models=list(fields), synthetic=synthetic)
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    print(checks, flush=True)
