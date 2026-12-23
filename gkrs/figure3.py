"""Figure 3. Feature importance, external stratification, nonlinearity and TreeSHAP."""

import matplotlib as mpl
from lifelines import CoxPHFitter
from scipy.stats import chi2
from statsmodels.nonparametric.smoothers_lowess import lowess

from .common import cohort, export, read

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap as LSC
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm, to_rgb
from matplotlib.lines import Line2D

INK, GRAY, GRID = "#263238", "#58666F", "#E9ECEF"
LOW, HIGH = "#285D80", "#BC5946"
RC = [LOW, "#8B7894", "#44867D"]
ROLES = ["training_oof", "internal", "fixed155"]
RN = ["Training cohort", "Internal validation cohort", "External validation cohort"]
SC = {"T2WI": "#074A80", "ADC": "#894105", "T1C": "#793968", "Shared morphology": "#384C50"}
ZS = LSC.from_list("heatmap", [LOW, "#F6F5F1", HIGH])
# Sampled from the supplied SHAP color bar, low to high.
ZPOINT = LSC.from_list(
    "points",
    [
        "#4d98fc",
        "#4a8cfd",
        "#4483fe",
        "#4274fa",
        "#5664f0",
        "#6a55e4",
        "#7d46db",
        "#8f38cc",
        "#9c2ec0",
        "#b02cc3",
        "#bf2cb8",
        "#cf2ca7",
        "#de2b98",
        "#e92986",
        "#f22778",
        "#fc276a",
        "#fc255e",
    ],
    N=1025,
)
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.3,
        "legend.fontsize": 6.3,
        "axes.linewidth": 0.79,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.labelweight": "bold",
        "savefig.facecolor": "white",
        "legend.frameon": False,
        "svg.hashsalt": "fig3-revised",
        "path.simplify": False,
        "text.hinting": "none",
        "image.composite_image": False,
        "savefig.dpi": 600,
    }
)
FLATNESS = "DELTA__T1C__original_shape_Flatness"


def spline_cox(d):
    train = d.loc[d.cohort.eq("training_oof"), "raw_delta_or_indicator"]
    x = (d.raw_delta_or_indicator - train.mean()) / train.std(ddof=1)
    knots = np.quantile(x.loc[d.cohort.eq("training_oof")], [0.05, 0.35, 0.65, 0.95])
    a, b = knots[-2:]
    f = d[["time", "event", "cohort"]].assign(flatness_z=x)
    for j, k in enumerate(knots[:-2], 1):
        h = np.maximum(x - k, 0) ** 3 - (
            (b - k) * np.maximum(x - a, 0) ** 3 - (a - k) * np.maximum(x - b, 0) ** 3
        ) / (b - a)
        f[f"spline{j}"] = h / (b - knots[0]) ** 2
    options = {"duration_col": "time", "event_col": "event", "strata": ["cohort"]}
    linear = CoxPHFitter(penalizer=1e-8).fit(f.drop(columns=["spline1", "spline2"]), **options)
    spline = CoxPHFitter(penalizer=1e-8).fit(f, **options)
    p = chi2.sf(2 * (spline.log_likelihood_ - linear.log_likelihood_), 2)
    return p, knots


def analyse(inputs, output):
    patients, cut = cohort(inputs)
    shap = read(inputs / "delta14_shap.csv")
    layout = read(inputs / "figure3_point_layout.csv")
    shap = shap.merge(layout, on=["case_id", "feature"], validate="one_to_one")
    if len(shap) != len(layout):
        raise ValueError("The Figure 3 display offsets do not match the patient-feature pairs.")
    importance = (
        shap.groupby("feature")
        .agg(
            mean_abs_shap=("shap_progression_risk", lambda x: x.abs().mean()),
            short_label=("feature_short", "first"),
        )
        .sort_values("mean_abs_shap", ascending=False)
    )
    importance["relative_importance_percent"] = (
        100 * importance.mean_abs_shap / importance.mean_abs_shap.sum()
    )
    importance["feature_id"] = [f"F{j + 1:02d}" for j in range(len(importance))]
    order = importance.index
    importance["display_label"] = shap.groupby("feature").display_label.first()
    if len(order) != 14 or len(shap) != 14 * len(patients):
        raise ValueError("Expected 14 SHAP records for each patient.")
    m = shap.pivot(index="case_id", columns="feature", values="standardized_model_value")[order]

    training = patients.loc[patients.cohort.eq("training_oof"), "case_id"]
    external = patients.loc[patients.cohort.eq("fixed155")]
    rows = []
    for feature in order[:3]:
        median = m.loc[training, feature].median()
        high = m.loc[external.case_id, feature].to_numpy() > median
        lo, hi = external.loc[~high], external.loc[high]
        p = logrank_test(hi.time, lo.time, hi.event, lo.event).p_value
        rows.append(
            {
                "feature": feature,
                "training_standardized_median": median,
                "lower_n": len(lo),
                "higher_n": len(hi),
                "lower_events": lo.event.sum(),
                "higher_events": hi.event.sum(),
                "logrank_p": p,
            }
        )
    flat = shap.loc[shap.feature.eq(FLATNESS)].merge(
        patients[["case_id", "time", "event", "cohort"]], on="case_id", validate="1:1"
    )
    smooth = lowess(flat.shap_progression_risk, flat.raw_delta_or_indicator, frac=0.28, it=1)
    p, knots = spline_cox(flat)
    sm = pd.DataFrame(smooth, columns=["raw_flatness_delta", "smoothed_shap"])
    sm.to_csv(output / "Figure3_flatness_lowess.csv", index=False)
    pd.DataFrame(
        [
            {
                "non_linearity_p": p,
                "standardized_training_knots": "|".join(map(str, knots)),
                "winsor_lower": flat.raw_delta_or_indicator.min(),
                "winsor_upper": flat.raw_delta_or_indicator.max(),
            }
        ]
    ).to_csv(output / "Figure3_flatness_spline.csv", index=False)
    med = pd.DataFrame(rows)
    med.to_csv(output / "Figure3_median_groups.csv", index=False)
    importance.drop(columns="display_label").to_csv(output / "Figure3_importance.csv")
    imp = importance.reset_index().rename(columns={"display_label": "full"})
    imp["source"] = [
        "Shared morphology"
        if "shape_" in f
        else "ADC"
        if "__ADC__" in f
        else "T2WI"
        if "__T2__" in f
        else "T1C"
        for f in imp.feature
    ]
    return patients, cut, shap, imp, m, med, sm, p


def heading(fig, x, y, k, title, fs):
    fig.text(x, y, k, fontsize=11, color="black", weight="bold", va="top")
    fig.text(x + 0.025, y, title, fontsize=fs, weight="bold", va="top")


def axis_style(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, lw=0.55, zorder=0)
    ax.tick_params(length=2.5, pad=2)


def key(fig, x, y, color, lab, fs=6.75):
    fig.add_artist(
        Line2D(
            [x], [y], transform=fig.transFigure, marker="s", mec="none", ms=6.4, mfc=color, ls="none"
        )
    )
    fig.text(x + 0.008, y, lab, va="center", fontsize=fs)


def gradient(fig, x, y, w, cmap):
    a = fig.add_axes([x, y - 0.00308, w, 0.00616])
    a.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap, aspect="auto", interpolation="nearest")
    a.axis("off")


def atlas(fig, p, cut, imp, M):
    fig.text(
        0.055,
        0.983,
        "Delta-radiomics: patient atlas and model interpretation",
        fontsize=12,
        weight="bold",
        va="top",
    )
    heading(fig, 0.055, 0.958, "A", "Cohort-resolved patient atlas and feature importance", 9)
    scoremap = LSC.from_list("score", ["#F2F5F3", "#9CB0A7", "#597B70"])
    norm = TwoSlopeNorm(vmin=p.risk.min(), vcenter=cut, vmax=p.risk.max())
    y, h = 0.633, 0.251
    for i, (r, x) in enumerate(zip(ROLES, [0.055, 0.287, 0.519])):
        d = p.loc[p.cohort.eq(r)].sort_values("risk_percentile_delta")
        fig.text(x, 0.936, f"{RN[i]}\n(n={len(d)})", fontsize=7.6, weight="bold", va="top")
        a = fig.add_axes([x + 0.063, y, 0.154, h])
        a.imshow(
            np.clip(M.loc[d.case_id], -2.5, 2.5),
            aspect="auto",
            interpolation="nearest",
            cmap=ZS,
            vmin=-2.5,
            vmax=2.5,
        )
        a.set_xticks(range(14), [f"{j + 1:02d}" for j in range(14)], rotation=90, fontsize=5.4)
        a.set_yticks([])
        a.tick_params(length=0, pad=2)
        a.set_xlabel("Feature ID", fontsize=6.6, labelpad=2.5)
        a.spines[:].set_visible(False)
        annotations = [
            ("Time", d.time, "PuBu", Normalize(0, p.time.max())),
            ("Risk", d.risk, scoremap, norm),
            ("Event", d.event, ListedColormap(["#E6E9E8", "#BE9459"]), Normalize(0, 1)),
            ("Group", d.high.astype(int), ListedColormap([LOW, HIGH]), Normalize(0, 1)),
            ("Cohort", np.repeat(i, len(d)), ListedColormap(RC), Normalize(0, 2)),
        ]
        for j, (label, v, cmap, color_norm) in enumerate(annotations):
            aa = fig.add_axes([x + j * 0.011, y, 0.0085, h])
            aa.imshow(
                np.asarray(v)[:, None],
                aspect="auto",
                interpolation="nearest",
                cmap=cmap,
                norm=color_norm,
            )
            aa.axis("off")
            fig.text(
                x + j * 0.011 + 0.004,
                0.891,
                label,
                rotation=90,
                ha="center",
                fontsize=5.5,
                va="bottom",
            )
        ra = fig.add_axes([x + 0.063, 0.594, 0.154, 0.0195])
        ra.plot(d.risk.to_numpy(), color=RC[i], lw=0.85)
        ra.axhline(cut, color=GRAY, ls="--", lw=0.55)
        ra.set(xlim=(0, len(d) - 1), ylim=(min(0.047, p.risk.min()), max(0.52, p.risk.max())))
        ra.axis("off")
        fig.text(x + 0.063, 0.5845, f"AFT risk score  |  Cutoff {cut:.3g}", fontsize=6.1, color=INK)
    a = fig.add_axes([0.785, y, 0.184, h])
    a.set_ylim(13.7, -0.7)
    a.set_xlim(0, max(34, imp.relative_importance_percent.max() + 4))
    for j, row in enumerate(imp.itertuples()):
        v = row.relative_importance_percent
        a.plot([0, v], [j, j], color="#CDD3D5", lw=1.4)
        a.plot(v, j, "o", color=SC[row.source], ms=4.3)
        a.text(v + 0.95, j, f"{v:.1f}", fontsize=5.85, va="center")
    a.set_yticks(range(14), imp.feature_id, fontsize=6.05)
    axis_style(a, "x")
    fig.text(0.785, 0.92, "Feature importance", fontsize=8, weight="bold")
    fig.text(0.785, 0.899, "Mean |TreeSHAP| (%)", fontsize=6.5)
    cb = fig.add_axes([0.785, 0.586, 0.12, 0.008])
    fig.colorbar(
        ScalarMappable(Normalize(-2.5, 2.5), ZS),
        cax=cb,
        orientation="horizontal",
        ticks=[-2.5, 0, 2.5],
    )
    cb.tick_params(labelsize=5.65, pad=1, length=2)
    fig.text(0.785, 0.603, "Standardized Δ (clipped at ±2.5 SD)", fontsize=6)

    # Graphical keys replace sentence-length notes. The prose is in the figure legend.
    def header(x, y, s):
        fig.text(x, y, s, weight="bold", fontsize=7.0, va="center")

    y1, y2 = 0.563, 0.546
    header(0.055, y1, "Time")
    gradient(fig, 0.092, y1, 0.055, "PuBu")
    fig.text(0.154, y1, f"{p.time.min():.2f}–{p.time.max():.2f} years", fontsize=6.75, va="center")
    header(0.287, y1, "Risk")
    gradient(fig, 0.319, y1, 0.055, scoremap)
    fig.text(0.381, y1, "Lower to higher AFT score", fontsize=6.75, va="center")
    header(0.551, y1, "Event")
    key(fig, 0.6, y1, "#E6E9E8", "No progression")
    key(fig, 0.703, y1, "#BE9459", "Progression")
    header(0.055, y2, "Group")
    key(fig, 0.104, y2, LOW, "Low risk")
    key(fig, 0.17, y2, HIGH, "High risk")
    header(0.287, y2, "Cohort")
    key(fig, 0.348, y2, RC[0], "Training (OOF)")
    key(fig, 0.46, y2, RC[1], "Internal validation")
    key(fig, 0.6, y2, RC[2], "External validation")
    # High-contrast colors match the feature-importance markers and the source key.
    for j, row in enumerate(imp.itertuples()):
        x = 0.055 + (j // 7) * 0.49
        yy = 0.522 - (j % 7) * 0.012
        c = SC[row.source]
        fig.text(x, yy, row.feature_id, fontsize=7.65, color=c, weight="bold", va="center")
        fig.text(x + 0.03, yy, row.full, fontsize=7.4, color=c, weight="bold", va="center")
    header(0.055, 0.432, "Feature source")
    for x, (k, c) in zip([0.145, 0.219, 0.286, 0.352], SC.items()):
        key(fig, x, 0.432, c, k, 7)


def km(ax, d, color, ls="-", name="", key=""):
    k = KaplanMeierFitter().fit(d.time, d.event)
    t = k.survival_function_.index.to_numpy()
    p = 1 - k.survival_function_.iloc[:, 0].to_numpy()
    ci = k.confidence_interval_survival_function_.to_numpy()
    lo = 1 - ci[:, 1]
    hi = 1 - ci[:, 0]
    ax.step(t, p, where="post", color=color, lw=1.5, ls=ls, label=name, zorder=3)
    swatch, alpha = ("#DCE7EF", 0.16) if color == LOW else ("#F1DFDA", 0.18)
    rgb = (np.array(to_rgb(swatch)) - (1 - alpha)) / alpha
    ax.fill_between(t, lo, hi, step="post", color=(*rgb, alpha), lw=0)
    c = d.loc[d.event.eq(0), "time"].to_numpy()
    ax.plot(
        c, 1 - k.predict(c).to_numpy(), ls="none", marker="|", color=color, ms=3.2, mew=0.65, zorder=4
    )

    return k


def table(ax, lo, hi, times, lowlabel="Low", highlabel="High"):
    ax.set_axis_off()
    # One compact table contains exactly the original risk and event counts.
    cols = ["Year"] + [str(int(t)) for t in times]
    dur = lambda d: d.time.to_numpy()
    ar = lambda d: [int((dur(d) >= t - 1e-12).sum()) for t in times]
    ev = lambda d: [int(((dur(d) <= t + 1e-12) & d.event.eq(1).to_numpy()).sum()) for t in times]
    rows = [
        [f"{lowlabel}: at risk"] + ar(lo),
        [f"{highlabel}: at risk"] + ar(hi),
        [f"{lowlabel}: events"] + ev(lo),
        [f"{highlabel}: events"] + ev(hi),
    ]
    tab = ax.table(
        cellText=rows,
        colLabels=cols,
        cellLoc="center",
        colWidths=[0.29] + [0.71 / len(times)] * len(times),
        bbox=[0, 0.02, 1, 0.94],
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(5.8)
    for (r, c), cell in tab.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor(GRID if r == 0 else "#FFFFFF")
        if not r:
            cell.get_text().set_weight("bold")
        if c == 0:
            cell.get_text().set_ha("left")
            if r > 0:
                cell.get_text().set_color(LOW if r in [1, 3] else HIGH)
    return rows


def censor(ax, lo, hi, xmax, mode):
    for d, c, offset in [
        (lo, LOW, -0.007 if mode == "day" else -0.012),
        (hi, HIGH, 0.007 if mode == "day" else 0.012),
    ]:
        vals = d.loc[d.event.eq(0), "time"].to_numpy()
        if mode == "day":
            vals = vals[(vals >= 0) & (vals <= xmax)]
            u, n = np.unique(np.rint(vals * 365.25).astype(int), return_counts=True)
            x = u / 365.25
        else:
            bins = np.arange(0, xmax + 1 / 12, 1 / 12)
            n, _ = np.histogram(vals, bins)
            x = (bins[:-1] + bins[1:]) / 2
        ax.vlines(x + offset, 0, n, color=c, lw=0.78, alpha=0.8)
    ax.set_xlim(0, xmax)
    ax.set_ylabel("Censored", fontsize=6.6, labelpad=2)
    ax.set_xlabel("Time from pretreatment MRI (T0) (years)", labelpad=2)
    ax.tick_params(labelsize=5.8, length=2, pad=1)
    ax.yaxis.set_major_locator(plt.MaxNLocator(2, integer=True))


def curves(fig, p, imp, M, med):
    external = p.loc[p.cohort.eq("fixed155")]
    for i, (row, x) in enumerate(zip(med.itertuples(), [0.065, 0.385, 0.705])):
        median = row.training_standardized_median
        high = M.loc[external.case_id, row.feature].to_numpy() > median
        lo, hi = external[~high], external[high]
        assert [len(lo), len(hi), lo.event.sum(), hi.event.sum()] == [
            row.lower_n,
            row.higher_n,
            row.lower_events,
            row.higher_events,
        ]
        pval = logrank_test(hi.time, lo.time, hi.event, lo.event).p_value
        assert abs(pval - row.logrank_p) < 1e-10
        heading(fig, x - 0.017, 0.414, chr(66 + i), imp.full.iloc[i], 7.2)
        fig.text(
            x + 0.008,
            0.389,
            f"External validation cohort  |  Training median={median:.3f}",
            fontsize=6.1,
        )
        ax = fig.add_axes([x, 0.292, 0.255, 0.081])
        axis_style(ax)
        km(ax, lo, LOW, "--", f"Lower Δ≤median (n={len(lo)})")
        km(ax, hi, HIGH, "-", f"Higher Δ>median (n={len(hi)})")
        ax.set(
            xlim=(0, 5),
            ylim=(0, 1 if external.case_id.str.startswith("SIM").all() else 0.65),
            xticks=np.arange(0, 6),
            yticks=np.arange(0, 1.01, 0.25)
            if external.case_id.str.startswith("SIM").all()
            else [0, 0.2, 0.4, 0.6],
        )
        ax.tick_params(labelbottom=False)
        if i == 0:
            ax.set_ylabel("Cumulative progression\nprobability", fontsize=6.6)
        pstr = "P<0.001" if pval < 0.001 else f"P={pval:.3f}"
        ax.text(0.03, 0.94, pstr, transform=ax.transAxes, va="top", fontsize=6.4)
        ax.legend(loc="upper right", fontsize=5.6, handlelength=1.5)
        table(fig.add_axes([x, 0.246, 0.255, 0.043]), lo, hi, np.arange(0, 6), "Lower", "Higher")
        censor(fig.add_axes([x, 0.214, 0.255, 0.027]), lo, hi, 5, "month")


def shap_panels(fig, shap, imp, smooth, nonlin):
    flat = shap.loc[shap.feature == FLATNESS]
    heading(fig, 0.055, 0.172, "E", "Flatness dependence", 8.4)
    ax = fig.add_axes([0.07, 0.04, 0.38, 0.105])
    axis_style(ax)
    for i, r in enumerate(ROLES):
        z = flat[flat.split.eq(r)]
        ax.scatter(
            z.raw_delta_or_indicator,
            z.shap_progression_risk,
            s=3.8,
            color=RC[i],
            alpha=0.55,
            lw=0,
            label=f"{RN[i]} (n={len(z)})",
        )
    ax.plot(smooth.raw_flatness_delta, smooth.smoothed_shap, color=HIGH, lw=1.5, label="LOWESS")
    fig.text(
        0.07, 0.150, f"Frozen model  |  RCS Cox  |  P for nonlinearity={nonlin:.3f}", fontsize=6.35
    )
    ax.axhline(0, color="#737C82", lw=0.6, ls="--")
    ax.set(xlabel="Flatness Delta", ylabel="TreeSHAP value for\nprogression risk")
    ax.margins(x=0.02, y=0.10)
    ax.set_yticks([-0.1, 0, 0.1, 0.2, 0.3])
    ax.legend(loc="upper right", fontsize=4.9, ncol=1)
    heading(fig, 0.50, 0.172, "F", "Global TreeSHAP summary (n=619)", 8.4)
    ax = fig.add_axes([0.535, 0.04, 0.387, 0.105])
    axis_style(ax)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#637383", lw=0.65, ls="--", zorder=1.8)
    for j, f in enumerate(imp.feature):
        z = shap.loc[shap.feature.eq(f)]
        points = ax.scatter(
            j + 1 + z.horizontal_offset,
            z.shap_progression_risk,
            s=4.65,
            c=z.standardized_model_value,
            cmap=ZPOINT,
            vmin=-2.5,
            vmax=2.5,
            edgecolors="face",
            lw=0.145,
            alpha=1,
            zorder=2.4,
        )
        assert len(points.get_offsets()) == 619
        np.testing.assert_allclose(points.get_offsets()[:, 1], z.shap_progression_risk)
        np.testing.assert_allclose(points.get_array(), z.standardized_model_value)
    ax.set(
        xlim=(0.3, 14.7),
        xticks=range(1, 15),
        xlabel="Feature ID (F01–F14)",
        ylabel="TreeSHAP value for\nprogression risk",
        ylim=(
            min(-0.3, shap.shap_progression_risk.min() - 0.025),
            max(0.8, shap.shap_progression_risk.max() + 0.025),
        ),
    )
    ax.tick_params(labelsize=6.1)
    cb = fig.add_axes([0.948, 0.048, 0.0077, 0.089])
    bar = fig.colorbar(ScalarMappable(Normalize(-2.5, 2.5), ZPOINT), cax=cb, ticks=[-2.5, 0, 2.5])
    bar.set_label("Feature value (Z-score)", fontsize=6.1, labelpad=2)
    cb.tick_params(labelsize=5.65, length=1.6, pad=1)
    bar.outline.set_linewidth(0.48)


def render(inputs, table_dir, out, synthetic, full):
    p, cut, shap, imp, M, med, smooth, nonlin = analyse(inputs, table_dir)
    fig = plt.figure(figsize=(10.2, 12.6), dpi=144)
    atlas(fig, p, cut, imp, M)
    curves(fig, p, imp, M, med)
    shap_panels(fig, shap, imp, smooth, nonlin)
    export(fig, out, 3, synthetic, full)
