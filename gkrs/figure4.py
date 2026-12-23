"""Regenerate the Figure 4 risk ruler, MRI examples, and survival calibration."""

import json
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.exceptions import ConvergenceError
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
from PIL import Image
from scipy.special import ndtr, ndtri

from .common import COHORTS, CUT, cohort, export, read

YRS = [2, 3, 4, 5]
COLS = [f"progression_risk_{year}y" for year in YRS]
H_COLORS = ["#285D80", "#AC7846", "#887296", "#487F75"]
G_COLORS = ["#285D80", "#887296", "#487F75"]


def progression(score, year, scale, gamma):
    return 1 - (1 - ndtr((np.log(year) + np.log(score)) / scale)) ** gamma


def calibration_ipcw(time, event, year):
    s, censor = np.unique(time[~event], return_counts=True)
    at_risk = len(time) - np.searchsorted(np.sort(time), s)
    survival = np.r_[1, np.cumprod(1 - censor / at_risk)]
    y = event & (time <= year)
    case = y.astype(float) / np.clip(survival[np.searchsorted(s, time, side="left")], 1e-6, None)
    control = (time > year).astype(float) / max(survival[np.searchsorted(s, year, side="right")], 1e-6)
    return y.astype(float), case + control


def smoothing(time, event, probability, year, training, grid):
    def transform(p):
        return np.log(-np.log1p(-np.clip(p, 1e-6, 1 - 1e-6)))

    train = transform(training)
    center = np.median(train)
    scale = np.subtract(*np.percentile(train, [75, 25]))
    if scale < 0.10:
        scale = max(np.std(train), 0.10)
    a, b, c = np.quantile((train - center) / scale, [0.1, 0.5, 0.9])

    def basis(p):
        x = (transform(p) - center) / scale
        h = (
            np.maximum(x - a, 0) ** 3
            - (c - a) / max(c - b, 1e-8) * np.maximum(x - b, 0) ** 3
            + (b - a) / max(c - b, 1e-8) * np.maximum(x - c, 0) ** 3
        )
        return pd.DataFrame({"linear": x, "nonlinear": h / max((c - a) ** 2, 1e-8)})

    event_by_horizon = event & (time <= year)
    if event_by_horizon.sum() >= 5:
        try:
            d = basis(probability).assign(
                time=np.minimum(time, year), event=event_by_horizon.astype(int)
            )
            fit = CoxPHFitter(penalizer=0.01)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit.fit(d, duration_col="time", event_col="event")
            p = 1 - fit.predict_survival_function(basis(grid), times=[year]).to_numpy().ravel()
            if np.isfinite(p).all():
                return p.clip(0, 1), "rcs_cox_3knot"
        except (ConvergenceError, ValueError, np.linalg.LinAlgError):
            pass
    y, w = calibration_ipcw(time, event, year)
    spread = min(np.std(training, ddof=1), np.subtract(*np.percentile(training, [75, 25])) / 1.34)
    if not np.isfinite(spread) or spread <= 0:
        spread = np.std(training, ddof=1)
    bandwidth = np.clip(0.9 * spread * len(training) ** (-1 / 5), 0.02, 0.15)
    output = []
    for value in grid:
        dx = probability - value
        weight = np.exp(-0.5 * (dx / bandwidth) ** 2) * w
        s0, s1, s2 = weight.sum(), np.dot(weight, dx), np.dot(weight, dx**2)
        t0, t1 = np.dot(weight, y), np.dot(weight, y * dx)
        determinant = s0 * s2 - s1 * s1
        loc = (
            np.nan
            if s0 <= 1e-10
            else t0 / s0
            if abs(determinant) <= 1e-12
            else (s2 * t0 - s1 * t1) / determinant
        )
        output.append(loc)
    return np.clip(output, 0, 1), "ipcw_kernel_fallback"


def calibrate(d):
    train = d.loc[d.cohort.eq("training_oof")]
    points, smooth = [], []
    for year, col in zip(YRS, COLS):
        for role in COHORTS:
            g = d.loc[d.cohort.eq(role)]
            probability = g[col].to_numpy()
            grid = np.linspace(
                max(0.001, np.quantile(probability, 0.01)),
                min(0.65, max(0.1, np.quantile(probability, 0.99))),
                101,
            )
            curve, method = smoothing(
                g.time.to_numpy(),
                g.event.to_numpy(bool),
                probability,
                year,
                train[col].to_numpy(),
                grid,
            )
            smooth.extend(
                {
                    "role": role,
                    "horizon_years": year,
                    "predicted": x,
                    "smoothed_observed": y,
                    "method": method,
                }
                for x, y in zip(grid, curve)
            )
            bins = pd.qcut(g[col], q=5, labels=False, duplicates="drop")
            for _, part in g.groupby(bins):
                km = KaplanMeierFitter().fit(part.time, part.event)
                conf = km.confidence_interval_survival_function_
                pos = conf.index.searchsorted(year, side="right") - 1
                lower, upper = 1 - conf.iloc[pos].to_numpy()[::-1] if pos >= 0 else [0, 0]
                points.append(
                    {
                        "role": role,
                        "horizon_years": year,
                        "predicted": part[col].mean(),
                        "observed": 1 - km.predict(year),
                        "ci_low": lower,
                        "ci_high": upper,
                        "n": len(part),
                    }
                )
    return pd.DataFrame(points), pd.DataFrame(smooth)


def risk_ruler(d, cases):
    scale = d.scale.unique().item()
    gamma = d.gamma.unique().item()
    log_risks = -d.full_fit_log_time_margin.to_numpy()
    train = np.sort(log_risks[d.cohort.eq("training_oof")])
    low, high = train[0], train[-1]
    cutoff = train[int(np.floor(CUT * len(train)))]
    markers = []
    for row in cases.itertuples():
        # For the illustrative cases, recover the score from their saved four probabilities.
        progress = np.asarray([getattr(row, col) for col in COLS])
        ln_score = scale * ndtri(1 - (1 - progress) ** (1 / gamma)) - np.log(YRS)
        if np.ptp(ln_score) > 1e-8:
            raise ValueError("Case probabilities do not map to a single AFT margin.")
        markers.append((row.label, ln_score.mean()))
    markers.append(("Training cutoff", cutoff))
    table = pd.DataFrame(
        [
            dict(
                label=label,
                risk_score=np.exp(val),
                points=100 * (val - low) / (high - low),
                **dict(zip(COLS, progression(np.exp(val), np.asarray(YRS), scale, gamma))),
            )
            for label, val in markers
        ]
    )
    scores = np.exp(np.linspace(low, high, 700))
    curves = pd.concat(
        [
            pd.DataFrame(
                {
                    "horizon_years": y,
                    "risk_score": scores,
                    "progression_probability": progression(scores, y, scale, gamma),
                }
            )
            for y in YRS
        ],
        ignore_index=True,
    )
    return table, curves, np.exp(log_risks), (low, high)


def draw_layout(d, cases, tab, curves, rug, bounds, points, smooth, asset_dir):
    """Draw the 180 × 158 mm layout used in the manuscript."""
    width, height = 180, 158
    ink, grid = "#263238", "#E9ECEF"
    fig = plt.figure(figsize=(width / 25.4, height / 25.4), facecolor="white")

    def axes(x, y, w, h):
        return fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])

    def text(x, y, value, **kwargs):
        if len(value) == 1:
            kwargs.setdefault("color", "black")
        return fig.text(x / width, 1 - y / height, value, va="top", **kwargs)

    def rule(y, x0=4.5, x1=177.5, *, lw=0.65, color="#6F8CA6"):
        fig.add_artist(
            Line2D(
                [x0 / width, x1 / width],
                [1 - y / height] * 2,
                transform=fig.transFigure,
                linewidth=lw,
                color=color,
            )
        )

    def axis_style(ax):
        ax.tick_params(axis="both", colors=ink, length=2.5, pad=2, labelsize=7)
        ax.grid(axis="y", color=grid, linewidth=0.55)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(ink)
            ax.spines[spine].set_linewidth(0.79)
        ax.set_axisbelow(True)

    text(
        4.5, 1.5, "Individualized risk mapping and calibration", fontsize=11, weight="bold", color=ink
    )
    rule(6.8, lw=0.8)
    text(5, 8.0, "A", fontsize=11, weight="bold")
    text(10.5, 8.2, "Risk-score mapping", fontsize=8.8, weight="bold")
    ax = axes(25, 16.5, 151, 27.5)
    axis_style(ax)
    ax.set_xscale("log")
    for year, color, ls in zip(YRS, H_COLORS, ["-", "--", "-.", ":"]):
        f = curves.loc[curves.horizon_years.eq(year)]
        ax.plot(
            f.risk_score, f.progression_probability, color=color, label=f"{year} years", lw=1.5, ls=ls
        )
    markers = tab.set_index("label")
    annotations = (
        ("Low risk", "Low-risk example", (0.078, 0.40), G_COLORS[0], "#DCE7EF"),
        ("Training cutoff", "Training cutoff", (0.140, 0.58), "#737C82", grid),
        ("High risk", "High-risk example", (0.190, 0.80), "#BC5946", "#F1DFDA"),
    )
    for key, label, location, color, fill in annotations:
        if asset_dir is None:
            location = {
                "Low risk": (0.060, 0.40),
                "Training cutoff": (0.104, 0.58),
                "High risk": (0.190, 0.80),
            }[key]
        row = markers.loc[key]
        score = format(row.risk_score, ".3g" if key == "Training cutoff" else ".3f")
        ax.axvline(row.risk_score, color=color, lw=0.85, ls="--")
        for col in COLS:
            ax.plot(row.risk_score, row[col], "o", color=color, ms=2.7, mec="white", mew=0.3)
        ax.annotate(
            f"{label}\nscore: {score}\npoints: {row.points:.1f}",
            xy=(row.risk_score, row.progression_risk_5y),
            xytext=location,
            ha="center",
            va="center",
            fontsize=7,
            bbox={"boxstyle": "round,pad=.25", "facecolor": fill, "edgecolor": "none"},
            arrowprops={"arrowstyle": "->", "color": color, "lw": 0.6},
        )
    # Marginal marks end at the training ruler limits. Preserve the original model predictions.
    rug = np.clip(rug, *np.exp(bounds))
    ax.plot(
        rug, np.full(len(rug), 1.015), "|", color="#8D9F9C", ms=3.5, alpha=0.4, mew=0.45, clip_on=False
    )
    ax.set(xlim=(min(0.05, rug.min()), max(0.50, rug.max())), ylim=(0, 1), yticks=np.linspace(0, 1, 6))
    ax.set_xlabel("Predicted risk score (log scale)", fontsize=7, weight="bold", labelpad=1.5)
    ax.set_ylabel("Predicted cumulative\nprogression probability", fontsize=7, weight="bold")
    ax.yaxis.set_label_coords((12 - 25) / 151, 0.5)
    ticks = [
        0.05,
        markers.loc["Low risk", "risk_score"],
        0.10,
        markers.loc["Training cutoff", "risk_score"],
        0.20,
        0.30,
        markers.loc["High risk", "risk_score"],
    ]
    if asset_dir is None:
        ticks = np.geomspace(*ax.get_xlim(), 7)
    tick_labels = [f"{value:.2f}" for value in ticks]
    if asset_dir is not None:
        tick_labels[1] = f"{ticks[1]:.3f}"
        tick_labels[3] = f"{markers.loc['Training cutoff', 'risk_score']:.3g}"
        tick_labels[6] = f"{ticks[6]:.3f}"
    ax.set_xticks(ticks, tick_labels)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.legend(
        loc="upper left",
        fontsize=7,
        handlelength=1.8,
        labelspacing=0.15,
        borderpad=0.15,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
    )
    upper = ax.twiny()
    upper.set_xscale("log")
    points_ticks = np.linspace(0, 100, 6)
    upper.set_xticks(
        np.exp(bounds[0] + points_ticks / 100 * (bounds[1] - bounds[0])),
        [str(int(t)) for t in points_ticks],
    )
    upper.set_xlim(ax.get_xlim())
    upper.set_xlabel("Points", fontsize=7, weight="bold", labelpad=3)
    upper.xaxis.set_minor_locator(NullLocator())
    upper.tick_params(labelsize=7, length=2, pad=2, labelcolor=ink)
    for spine in upper.spines.values():
        spine.set_visible(False)

    rule(51.5)
    text(5, 52.8, "B", fontsize=11, weight="bold")
    text(10.5, 53.0, "Representative cases", fontsize=8.8, weight="bold")
    fig.add_artist(
        Line2D(
            [91 / width] * 2,
            [1 - 57 / height, 1 - 103 / height],
            transform=fig.transFigure,
            color="#C1CFDA",
            lw=0.5,
        )
    )
    if asset_dir:
        asset_meta = json.loads((asset_dir / "provenance.json").read_text(encoding="utf-8"))
        asset_meta = {item["filename"]: item for item in asset_meta["crops"]}
    for label, left, badge, color, fill in (
        ("High risk", 24, 6, "#BC5946", "#F1DFDA"),
        ("Low risk", 113.5, 95.5, "#285D80", "#DCE7EF"),
    ):
        row = cases.loc[cases.label.eq(label)].iloc[0]
        text(
            badge,
            67,
            label,
            fontsize=7.5,
            weight="bold",
            color=color,
            bbox={"boxstyle": "round,pad=.35", "facecolor": fill, "edgecolor": "none"},
        )
        clock_months = row.display_followup_days * 12 / 365.25
        followup = "Progression" if row.event else "No progression"
        labels = ["T0\nPretreatment", "T1\nEarly follow-up", f"{followup}\n{clock_months:.1f} months"]
        for i, title in enumerate(labels):
            x = left + 21.7 * i
            text(x + 10.3, 56.7, title, ha="center", fontsize=7, linespacing=1.08)
            name = f"{label.split()[0].lower()}_T{i}.png"
            if asset_dir is None:
                ia = axes(x, 63, 20.6, 19.5)
                ia.axis("off")
                ia.add_patch(Rectangle((0, 0), 1, 1, facecolor="#E8EFF2"))
                ia.text(0.5, 0.5, "No MRI", fontsize=7, color="#4B6574", ha="center", va="center")
                continue
            with Image.open(asset_dir / name) as im:
                crop = np.asarray(im.convert("RGBA"))
            w, h, y = 20.6, 19.5, 63.0
            fig.patches.append(
                Rectangle(
                    (x / width, 1 - (y + h) / height),
                    w / width,
                    h / height,
                    facecolor="black",
                    edgecolor="#C1C8CD",
                    lw=0.3,
                    transform=fig.transFigure,
                    zorder=-5,
                )
            )
            scale = min(w / crop.shape[1], h / crop.shape[0])
            dw, dh = crop.shape[1] * scale, crop.shape[0] * scale
            ia = axes(x + (w - dw) / 2, y + (h - dh) / 2, dw, dh)
            ia.imshow(crop, interpolation="none", resample=False)
            ia.axis("off")
            meta = asset_meta[name]
            x0, y0 = meta["source_box"][:2]
            rx, ry, rw, rh = meta["roi_source_pixels"]
            ia.add_patch(
                Rectangle(
                    (rx - x0 - 0.5, ry - y0 - 0.5), rw, rh, fill=False, edgecolor="#C9AF76", lw=0.6
                )
            )
        text(
            left + 32,
            83.7,
            "Predicted cumulative progression probability",
            ha="center",
            fontsize=7,
            weight="bold",
        )
        bx = axes(left, 88, 64, 6.4)
        axis_style(bx)
        bx.plot(
            YRS,
            row[COLS].to_numpy(float),
            color=color,
            lw=1.5,
            marker="o",
            ms=2.7,
            mec="white",
            mew=0.4,
        )
        for year, val in zip(YRS, row[COLS]):
            bx.text(year, val + 0.05, f"{val:.1%}", ha="center", va="bottom", fontsize=7, color=ink)
        bx.set(xlim=(1.65, 5.25), ylim=(0, 1.08), xticks=YRS, yticks=[0, 0.5, 1])
        bx.tick_params(length=2, pad=1.8)
        bx.set_xlabel("Years", fontsize=7, weight="bold", labelpad=1.3)

    rule(104.5)
    text(5, 105.8, "C", fontsize=11, weight="bold")
    text(10.5, 106.0, "Model calibration", fontsize=8.8, weight="bold")
    marks = ["o", "s", "^"]
    dash_patterns = ["-", "--", "-."]
    for j, (year, x) in enumerate(zip(YRS, [17.5, 60, 102.5, 145])):
        text(x + 1.5, 110.4, f"{year}-year", fontsize=8, weight="bold")
        bx = axes(x, 115.2, 28, 28)
        axis_style(bx)
        bx.plot([0, 1], [0, 1], color="#87939B", lw=0.75, ls=":")
        for i, (role, color) in enumerate(zip(COHORTS, G_COLORS)):
            s = smooth.loc[smooth.role.eq(role) & smooth.horizon_years.eq(year)].sort_values(
                "predicted"
            )
            pos = points.loc[points.role.eq(role) & points.horizon_years.eq(year)]
            bx.plot(s.predicted, s.smoothed_observed, color=color, lw=1.35, ls=dash_patterns[i])
            bx.errorbar(
                pos.predicted,
                pos.observed,
                yerr=np.maximum(0, [pos.observed - pos.ci_low, pos.ci_high - pos.observed]),
                color=color,
                fmt=marks[i],
                ms=2.4,
                lw=0.67,
                capsize=1,
                alpha=0.8,
            )
            values = d.loc[d.cohort.eq(role), "progression_risk_5y"]
            bx.plot(
                values,
                np.full(len(values), 0.988 - i * 0.019),
                "|",
                color=color,
                ms=2.2,
                mew=0.3,
                alpha=0.35,
            )
        bx.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        bx.tick_params(length=2, pad=2)
        bx.set_xlabel("Predicted probability", fontsize=7, weight="bold", labelpad=3)
        if j == 0:
            bx.set_ylabel("Observed progression\nprobability", fontsize=7, weight="bold")
            bx.yaxis.set_label_coords((7.5 - x) / 28, 0.5)
    handles = []
    for i, (role, label) in enumerate(COHORTS.items()):
        part = d.loc[d.cohort.eq(role)]
        label = f"{label} (n={len(part)}, events={int(part.event.sum())})"
        handles.append(
            Line2D(
                [],
                [],
                color=G_COLORS[i],
                ls=dash_patterns[i],
                marker=marks[i],
                ms=2.8,
                lw=1.35,
                label=label,
            )
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 153 / height),
        ncol=3,
        fontsize=7,
        handlelength=1.8,
        handletextpad=0.45,
        columnspacing=1.1,
        borderaxespad=0,
    )
    for axis in fig.axes:
        axis.tick_params(color="#59646D")
    return fig


def render(inputs, table_dir, out, synthetic, full, data):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "legend.frameon": False,
            "text.color": "#263238",
            "axes.labelcolor": "#263238",
            "axes.labelsize": 7,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
        }
    )
    d, _ = cohort(inputs)
    pred = read(inputs / "predictions.csv")
    d = d.merge(
        pred.loc[pred.model_key.eq("rad_delta"), ["case_id", *COLS]], on="case_id", validate="1:1"
    )
    case_ids = read(inputs / "figure4_cases.csv")
    cases = case_ids.merge(d, on="case_id", validate="1:1")
    if (
        len(cases) != 2
        or dict(zip(cases.label, cases.event)) != {"High risk": 1, "Low risk": 0}
        or cases.cohort.eq("training_oof").any()
    ):
        raise ValueError("Check both validation examples.")
    tab, curves, rug, bounds = risk_ruler(d, cases)
    np.testing.assert_allclose(
        tab.risk_score.iloc[:2], np.exp(-cases.full_fit_log_time_margin), atol=1e-9
    )
    points, smooth = calibrate(d)
    asset_dir = None if synthetic else data / "figure4_mri"
    fig = draw_layout(d, cases, tab, curves, rug, bounds, points, smooth, asset_dir)
    export(fig, out, 4, synthetic, full)
    case_data = cases[
        ["label", "case_id", "followup_current_days", *COLS, "display_followup_days"]
    ].copy()
    case_data["displayed_months"] = case_data.display_followup_days * 12 / 365.25
    for name, frame in [
        ("risk_examples_and_cutoff", tab),
        ("ruler_curves", curves),
        ("cases", case_data),
        ("calibration_grouped", points),
        ("calibration_smooth", smooth),
    ]:
        frame.to_csv(table_dir / f"Figure4_{name}.csv", index=False)
