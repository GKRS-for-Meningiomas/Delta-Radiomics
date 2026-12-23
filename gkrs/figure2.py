"""Figure 2. Survival, patient-level risks, composition and coverage."""

import matplotlib as mpl
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test

from .common import cohort as load_cohort
from .common import export, read

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator

ink, sub, grid = "#26343D", "#576674", "#E5EAEE"
low, high = "#285D80", "#BC5946"
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 144,
        "savefig.dpi": 600,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "font.size": 8,
        "axes.labelsize": 8.2,
        "axes.labelweight": "bold",
        "axes.labelcolor": ink,
        "axes.edgecolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.frameon": False,
        "lines.linewidth": 1.4,
        "axes.axisbelow": True,
        "text.hinting": "none",
        "savefig.facecolor": "white",
        "svg.hashsalt": "fig2-progression",
        "path.simplify": False,
        "lines.solid_capstyle": "butt",
    }
)
PALETTES = {"bright": ("#C3543D", "#3D749D", "#99CE8E"), "sample": ("#AF614B", "#385C7D", "#99C58F")}
COHORTS = {
    "training_oof": "Training cohort",
    "internal": "Internal validation cohort",
    "fixed155": "External validation cohort",
}
MODELS = {"rad_delta": "Model 1-Delta", "rad_pre": "Model 1-Pre", "clinical_semantic": "Model 2-CS"}
W, H = 830, 913
X = [54, 321, 588]
B = 218


def coverage(d, pred, n_boot=3000):
    score = pred.loc[pred.model_key.isin(MODELS)].pivot(
        index="case_id", columns="model_key", values="risk_score"
    )
    d = d.join(score, on="case_id").sort_values("case_id")
    if d[list(MODELS)].isna().any().any():
        raise ValueError("Patient-level competing model predictions are missing.")
    rng = np.random.default_rng(20261111)
    rows = []
    for name, group in (("All patients", d), ("No prior surgery", d.loc[d.previous_surgery.eq(0)])):
        overall = name == "All patients"
        size = len(group)
        capacity = int(group.high.sum()) if overall else int(len(group) * d.high.mean() + 0.5)
        scores, events = group[list(MODELS)].to_numpy(), group.event.to_numpy()
        strata = [np.flatnonzero(group.cohort.eq(role)) for role in COHORTS]

        def rank(a, k):
            return np.argsort(-a, axis=0, kind="stable")[:k]

        chosen = events[rank(scores, capacity)].sum(axis=0)
        estimates = np.full((n_boot, len(MODELS)), np.nan)
        for i in range(n_boot):
            draw = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
            draw.sort()
            event = events[draw]
            if event.sum():
                k = int(group.high.iloc[draw].sum()) if overall else capacity
                estimates[i] = event[rank(scores[draw], k)].sum(axis=0) / event.sum()
        bounds = np.nanquantile(estimates, [0.025, 0.975], axis=0)
        for j, model in enumerate(MODELS):
            rows.append(
                {
                    "population": name,
                    "model": MODELS[model],
                    "n": size,
                    "capacity": capacity,
                    "total_events": events.sum(),
                    "captured_events": chosen[j],
                    "coverage": chosen[j] / events.sum(),
                    "ci_low": bounds[0, j],
                    "ci_high": bounds[1, j],
                }
            )
    return pd.DataFrame(rows)


def analyse(p, cut, pred, output, synthetic):
    d = p
    summary, points, ledger = [], [], []
    ticks = np.arange(0, 11, 2)
    for role in COHORTS:
        g = d.loc[d.cohort == role]
        lo, hi = (g.loc[g.high.eq(v)] for v in (0, 1))
        for subset, name in [(lo, "Low"), (hi, "High")]:
            k = KaplanMeierFitter().fit(subset.time, subset.event)
            sf = k.survival_function_.iloc[:, 0]
            ci = k.confidence_interval_survival_function_.to_numpy()
            points.extend(
                {
                    "cohort": role,
                    "group": name,
                    "time": t,
                    "cumulative_progression": 1 - s,
                    "lower": 1 - c[1],
                    "upper": 1 - c[0],
                }
                for t, s, c in zip(sf.index, sf, ci)
            )
            for metric in ("At risk", "Events"):
                counts = [
                    int(subset.time.ge(t).sum())
                    if metric == "At risk"
                    else int((subset.time.le(t) & subset.event.eq(1)).sum())
                    for t in ticks
                ]
                ledger.extend(
                    {"cohort": role, "group": name, "metric": metric, "year": t, "count": n}
                    for t, n in zip(ticks, counts)
                )
        fit = CoxPHFitter().fit(g[["time", "event", "high"]], "time", "event").summary.loc["high"]
        p = logrank_test(hi.time, lo.time, hi.event, lo.event).p_value
        summary.append(
            {
                "cohort": role,
                "n": len(g),
                "events": g.event.sum(),
                "high_n": len(hi),
                "high_events": hi.event.sum(),
                "hr": fit["exp(coef)"],
                "hr_lo": fit["exp(coef) lower 95%"],
                "hr_hi": fit["exp(coef) upper 95%"],
                "logrank_p": p,
            }
        )

    risk_rows = []
    for label, subset in [
        ("All patients", d),
        ("Progression", d[d.event.eq(1)]),
        ("No recorded progression", d[d.event.eq(0)]),
    ]:
        risk_rows.append(
            {
                "group": label,
                "n": len(subset),
                "high_n": subset.high.sum(),
                "high_percent": 100 * subset.high.mean(),
            }
        )
    df = coverage(d, pred, n_boot=200 if synthetic else 3000)
    stem = "Figure2_frozen"
    for name, frame in (
        ("coverage", df),
        ("risk_summary", pd.DataFrame(summary)),
        ("KM", pd.DataFrame(points)),
        ("at_risk", pd.DataFrame(ledger)),
        ("risk_concentration", pd.DataFrame(risk_rows)),
    ):
        frame.to_csv(output / f"{stem}_{name}.csv", index=False)

    return (
        d,
        cut,
        pd.DataFrame(summary).set_index("cohort"),
        pd.DataFrame(points),
        pd.DataFrame(ledger),
        pd.DataFrame(risk_rows),
        df,
    )


def render(inputs, table_dir, out, synthetic, full):
    data = analyse(*load_cohort(inputs), read(inputs / "predictions.csv"), table_dir, synthetic)
    palette = "bright"
    p, cut, summary, km, tab, comps, cover = data
    coral, blue, green = PALETTES[palette]
    fig = plt.figure(figsize=(9.6, 9.6 * H / W))

    def axis(x, y, w, h):
        return fig.add_axes((x / W, 1 - (y + h) / H, w / W, h / H))

    def label(x, y, s, fs=8, bold=False, color=ink, align="left", **kw):
        return fig.text(
            x / W,
            1 - y / H,
            s,
            ha=align,
            va="center",
            fontsize=fs,
            fontweight="bold" if bold else "normal",
            color=color,
            **kw,
        )

    def panel(x, y, k, title):
        label(x - 11, y, k, 11.8, True, "#101C24")
        label(x + 6, y, title, 9.05, True)

    def rect(x, y, w, h, c):
        fig.add_artist(
            Rectangle(
                (x / W, 1 - (y + h) / H),
                w / W,
                h / H,
                facecolor=c,
                edgecolor="none",
                transform=fig.transFigure,
            )
        )

    def key(x, y, c, txt, mark=None):
        if mark:
            fig.add_artist(
                Line2D(
                    [x / W],
                    [1 - y / H],
                    ls="",
                    marker=mark,
                    ms=5.4 if mark == "o" else 6.0,
                    mew=0,
                    mfc=c,
                    transform=fig.transFigure,
                )
            )
        else:
            rect(x - 4.5, y - 4.5, 9, 9, c)
        label(x + 10, y, txt, 8.0)

    label(43, 18, "Risk stratification and patient-level prediction", 12.7, True)
    xmin, xmax = (
        (min(0.047, p.risk.min() * 0.96), max(0.52, p.risk.max() * 1.04))
        if synthetic
        else (0.047, 0.52)
    )
    years = np.arange(0, 11, 2)
    for j, (x, (cohort, name)) in enumerate(zip(X, COHORTS.items())):
        g = p.loc[p.cohort == cohort]
        s = summary.loc[cohort]
        assert (len(g), g.event.sum(), g.hi.sum(), g.loc[g.hi, "event"].sum()) == (
            s.n,
            s.events,
            s.high_n,
            s.high_events,
        )
        label(x - 11, 46, name, 10.55, True)
        panel(x, 69, "ABC"[j], "Cumulative progression")
        a = axis(x, 87, B, 154)
        a.set(xlim=(0, 10.5), ylim=(0, 1.02), xticks=years, yticks=np.arange(0, 1.01, 0.25))
        a.tick_params(labelbottom=False)
        a.grid(axis="y", color=grid, lw=0.58)
        if j == 0:
            a.set_ylabel("Cumulative progression\nprobability", labelpad=2.5)
        hist = axis(x, 357, B, 32)
        rows = {}
        for i, (group, c, faint) in enumerate([("Low", low, "#DBE6EE"), ("High", high, "#F0DED9")]):
            z = g.loc[g.hi.eq(bool(i))]
            q = km.loc[(km.cohort == cohort) & (km.group == group)]
            t = q.time.to_numpy()
            y = q.cumulative_progression.to_numpy()
            # Check every step against the frozen follow-up and progression indicators.
            nn = np.array([(z.time >= v).sum() for v in t])
            ne = np.array([(z.time.eq(v) & z.event.eq(1)).sum() for v in t])
            np.testing.assert_allclose(y, 1 - np.cumprod(1 - ne / nn), atol=1e-10)
            a.fill_between(
                t, q.lower, q.upper, step="post", color=faint, lw=0, zorder=1.7 + i * 0.1, alpha=0.86
            )
            a.step(t, y, where="post", lw=1.53, color=c, label=group + " risk", zorder=3)
            u = z.loc[z.event.eq(0), "time"].to_numpy()
            a.plot(
                u,
                y[np.searchsorted(t, u, side="right") - 1],
                marker="|",
                ms=2.3 if not i else 3.2,
                mew=0.48 if not i else 0.62,
                ls="",
                color=c,
                zorder=4,
                alpha=0.81,
            )
            bins, counts = np.unique(np.rint(u * 365.25), return_counts=True)
            hist.vlines(
                bins / 365.25 + (-0.007 if i == 0 else 0.007), 0, counts, lw=0.67, color=c, alpha=0.82
            )
            for m, metric in enumerate(["At risk", "Events"]):
                v = tab[
                    (tab.cohort == cohort) & (tab.group == group) & (tab.metric == metric)
                ].sort_values("year")
                assert list(v.year) == list(years)
                assert list(v["count"]) == [
                    int((z.time >= yr).sum() if not m else (z.time.le(yr) & z.event.eq(1)).sum())
                    for yr in years
                ]
                rows[2 * m + i] = (c, group + (": events" if m else ": at risk"), list(v["count"]))
        a.legend(
            loc="upper left",
            fontsize=7.0,
            handlelength=2.1,
            handletextpad=0.6,
            borderaxespad=0.4,
            labelspacing=0.32,
        )
        ptext = "<0.001" if s.logrank_p < 0.001 else f"={s.logrank_p:.3f}"
        label(x, 251, f"HR {s.hr:.2f} (95% CI {s.hr_lo:.2f}–{s.hr_hi:.2f}), log-rank P{ptext}", 6.85)
        rect(x, 265, B, 16, "#E9ECEF")
        for row in range(5):
            yy = 273 + 16 * row
            col, head, vals = (ink, "Year", years) if not row else rows[row - 1]
            label(x + 4, yy, head, 6.88, not row, col)
            for i, v in enumerate(vals):
                label(x + 61 + (i + 0.5) * (B - 61) / 6, yy, str(v), 6.87, not row, ink, "center")
        hist.set(xlim=(0, 10.5), xticks=years)
        hist.set_ylim(bottom=0)
        hist.yaxis.set_major_locator(plt.MaxNLocator(2, integer=True))
        hist.tick_params(labelsize=6.9, pad=1.2)
        hist.set_ylabel("Censored", labelpad=2, fontsize=7.1)
        hist.set_xlabel("Time from pretreatment MRI (T0) (years)", fontsize=7.7, labelpad=2)
        panel(x, 440, "DEF"[j], "Patient-level prediction")
        aw = 171
        ax = axis(x, 483, aw, 175)
        ax.spines[["top", "right"]].set_visible(True)
        ax.set_xscale("log")
        ax.set(xlim=(xmin, xmax), ylim=(0, 10.5), yticks=years)
        ax.set_xticks([0.05, 0.1, 0.2, 0.5], ["0.05", "0.10", "0.20", "0.50"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(axis="x", color=grid, lw=0.54)
        top = axis(x, 451, aw, 31)
        top.set_xscale("log")
        top.set_xlim(xmin, xmax)
        side = axis(x + aw + 6, 483, B - aw - 6, 175)
        side.set_ylim(0, 10.5)
        for e, c, mark in [(0, low, "o"), (1, high, "^")]:
            z = g[g.event == e]
            ax.scatter(
                z.risk,
                z.time,
                c=c,
                marker=mark,
                s=16 if e else 10,
                alpha=0.85 if e else 0.60,
                edgecolors="white",
                lw=0.35,
                zorder=3 + e,
            )
            top.stairs(*np.histogram(z.risk, np.geomspace(xmin, xmax, 14)), color=c, lw=1.1)
            side.stairs(
                *np.histogram(z.time, np.linspace(0, 10.5, 18)),
                orientation="horizontal",
                color=c,
                lw=1.1,
            )
        top.axis("off")
        side.axis("off")
        ax.axvline(cut, color="#59646D", ls="--", lw=0.85, zorder=2)
        ax.annotate(
            f"{cut:.3g}",
            (cut, 10.23),
            xytext=(-2.3, 0),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=7.5,
            color=sub,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.12},
        )
        ax.set_xlabel("AFT risk score (log scale)", fontsize=8.55, labelpad=2.6)
        if j == 0:
            ax.set_ylabel("Time from pretreatment MRI (T0) (years)", labelpad=2, fontsize=7.9)
    key(324, 701, low, "No progression", "o")
    key(435, 701, high, "Progression", "^")
    for j, x in enumerate(X):
        panel(
            x,
            736,
            "GHI"[j],
            ["Risk-group composition", "Coverage: overall cohort", "Coverage: no prior surgery"][j],
        )
        if not j:
            label(x + 6, 749, "by progression status", 9.05, True)
        a = axis(x, 761, B, 116)
        a.set(xlim=(0, 100), ylim=(2.53, -0.64), yticks=[])
        a.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        a.tick_params(labelsize=7.45)
        a.spines["left"].set_visible(False)
        a.spines["bottom"].set_color("#627682")
        a.grid(axis="x", lw=0.54, color=grid)
        if not j:
            for i, r in enumerate(comps.itertuples()):
                a.text(
                    0,
                    i - 0.466,
                    ("All patients", "Progression", "No progression")[i],
                    fontsize=8.1,
                    va="center",
                )
                pct = r.high_percent
                for l, v, col, n in [
                    (0, pct, coral, r.high_n),
                    (pct, 100 - pct, blue, r.n - r.high_n),
                ]:
                    a.barh(i, v, left=l, color=col, height=0.59, lw=0)
                    a.text(
                        l + v / 2,
                        i,
                        f"{v:.1f}%\n{n}",
                        color="white",
                        ha="center",
                        va="center",
                        fontsize=6.85 if v < 14 else 7.16,
                        weight="bold",
                        linespacing=1.02,
                    )
                a.vlines(pct, i - 0.295, i + 0.295, lw=0.72, color="white")
            key(x + 26, 903, coral, "High risk")
            key(x + 122, 903, blue, "Low risk")
        else:
            group = cover.loc[
                cover.population == ["All patients", "No prior surgery"][j - 1]
            ].set_index("model")
            for i, (name, c) in enumerate(zip(MODELS.values(), [coral, blue, green])):
                r = group.loc[name]
                a.barh(i, 100 * r.coverage, color=c, height=0.59, lw=0)
                col = "#9D432F" if i == 0 else ink
                a.text(
                    0,
                    i - 0.466,
                    name,
                    fontsize=8.05,
                    va="center",
                    weight="bold" if i == 0 else "normal",
                    color=col,
                )
                a.text(
                    100 * r.coverage + 2.1,
                    i,
                    f"{r.coverage:.1%} ({int(r.captured_events)}/{int(r.total_events)})",
                    fontsize=7.65,
                    va="center",
                    weight="bold" if i == 0 else "normal",
                    color=col,
                )

    export(fig, out, 2, synthetic, full)
