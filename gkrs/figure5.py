"""Figure 5. Model probabilities, training threshold, timing and IPCW performance."""

import matplotlib as mpl
from scipy.special import ndtr

from .common import COHORTS, export, read

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import mannwhitneyu

METRICS = ("Sensitivity", "Specificity", "PPV", "NPV", "Observed warning rate")


def ipcw(duration, status):
    censored, counts = np.unique(duration[~status & (duration < 5)], return_counts=True)
    at_risk = len(duration) - np.searchsorted(np.sort(duration), censored)
    survival = np.r_[1, np.cumprod(1 - counts / at_risk)]
    case = status & (duration <= 5)
    control = (duration > 5) | ((duration == 5) & ~status)
    weights = np.zeros(len(duration))
    weights[case] = 1 / survival[np.searchsorted(censored, duration[case])]
    if control.any():
        weights[control] = 1 / survival[-1]
    return case, control, weights


def warning_metrics(duration, status, alarm):
    case, control, weights = ipcw(duration, status)
    warned = (alarm < duration) & (alarm <= 5)
    hit = case & warned
    false = control & (alarm <= 5)
    tp, fn = weights[hit].sum(), weights[case & ~hit].sum()
    fp, tn = weights[false].sum(), weights[control & ~false].sum()
    num = np.array([tp, tn, tp, tn, warned.sum()])
    den = np.array([tp + fn, tn + fp, tp + fp, tn + fn, len(duration)])
    return np.divide(num, den, out=np.full(5, np.nan), where=den > 0)


def km_probability(time, event, horizon):
    event_times, events = np.unique(time[event & (time <= horizon)], return_counts=True)
    at_risk = len(time) - np.searchsorted(np.sort(time), event_times)
    survival = np.prod(1 - events / at_risk)
    return np.nan if not np.any(time >= horizon) and survival > 0 else 1 - survival


def calculate(p, n_boot):
    time = p.followup_current_days.to_numpy() / 365.25
    t1 = p.early_days.to_numpy() / 365.25
    event = p.event.to_numpy(bool)
    roles = p.role.to_numpy()
    mu = p.filter(regex=r"^aft_log_time_\d+$").to_numpy()
    scale = p.aft_scale.unique().item()
    gamma = p.hazard_multiplier.unique().item()
    if mu.shape[0] != len(p) or mu.shape[1] not in (2, 20) or not np.isfinite(mu).all():
        raise ValueError(
            "Expected finite AFT log-time margins for each record "
            "(2 per record in the synthetic example, 20 in study mode)."
        )

    def risk(year, index=None):
        if index is None:
            log_time = np.log(np.broadcast_to(year, time.shape))[:, None]
            return 1 - ndtr((mu - log_time) / scale).mean(axis=1) ** gamma
        return (
            1 - ndtr((mu[index] - np.log(np.asarray(year))[:, None]) / scale).mean(axis=1) ** gamma
        )

    at_confirmation = risk(time)
    annual = {year: risk(year) for year in (3, 4, 5)}
    eligible = time > 2
    training = eligible & (roles == "training_oof")
    case, control, weights = ipcw(time[training], event[training])
    scores = np.where(case, at_confirmation[training], annual[5][training])
    unique = np.unique(np.r_[0, scores[case | control], 1])
    candidates = (unique[1:] + unique[:-1]) / 2
    threshold = []
    for q in candidates:
        sens = np.average(scores[case] >= q, weights=weights[case])
        spec = np.average(scores[control] < q, weights=weights[control])
        threshold.append(
            {"threshold": q, "sensitivity": sens, "specificity": spec, "youden": sens + spec - 1}
        )
    threshold = pd.DataFrame(threshold)
    best = threshold.sort_values(["youden", "threshold"]).iloc[-1]
    q = best.threshold
    lo, hi = np.full(len(p), -25.0), np.full(len(p), 25.0)
    for _ in range(52):
        mid = (lo + hi) / 2
        above = risk(np.exp(mid)) >= q
        lo, hi = np.where(above, lo, mid), np.where(above, mid, hi)
    alarm = np.maximum(2, np.exp((lo + hi) / 2))
    lookup = []
    for cutoff in (0.10, 0.20, q, 0.30, 0.40, 0.50):
        for role in COHORTS:
            for year, probability in annual.items():
                select = (roles == role) & (probability >= cutoff)
                lookup.append(
                    {
                        "cohort": role,
                        "horizon_years": year,
                        "threshold": cutoff,
                        "n_selected": select.sum(),
                        "events_by_horizon": (select & event & (time <= year)).sum(),
                        "n_at_risk": (select & (time >= year)).sum(),
                        "km": km_probability(time[select], event[select], year),
                    }
                )
    performance = []
    rng = np.random.default_rng(20261125)
    for role in COHORTS:
        ids = np.flatnonzero((roles == role) & eligible)
        value = warning_metrics(time[ids], event[ids], alarm[ids])
        runs = []
        for _ in range(n_boot):
            draw = rng.choice(ids, len(ids), replace=True)
            runs.append(warning_metrics(time[draw], event[draw], alarm[draw]))
        bounds = np.nanquantile(runs, [0.025, 0.975], axis=0)
        performance.extend(
            {
                "cohort": role,
                "metric": m,
                "n_at_year2": len(ids),
                "estimate": v,
                "lower": lo,
                "upper": hi,
            }
            for m, v, lo, hi in zip(METRICS, value, *bounds)
        )
    late = eligible & event & (time <= 5)
    warnings = p.loc[late & ~p.role.eq("training_oof"), ["case_id", "role"]].copy()
    ix = warnings.index
    warnings["confirmation_year"] = time[ix]
    warnings["warned_before_confirmation"] = alarm[ix] < time[ix]
    warnings["lead_months"] = np.where(alarm[ix] < time[ix], 12 * (time[ix] - alarm[ix]), np.nan)
    early = event & (time <= 2)
    event_risks = p.loc[early | late, ["case_id", "role", "high_risk"]].copy()
    event_risks["period"] = np.where(early[early | late], "0–2 years", ">2–5 years")
    event_risks["confirmation_probability"] = at_confirmation[early | late]
    return (
        pd.DataFrame(lookup),
        event_risks,
        warnings,
        pd.DataFrame(performance),
        threshold,
        best,
        (time, t1, alarm, risk),
    )


def panels(inputs, output, synthetic):
    p = read(inputs / "warning_patients.csv").merge(
        read(inputs / "patients.csv")[["case_id", "event", "early_days", "followup_current_days"]],
        on=["case_id", "event"],
        validate="1:1",
    )
    b, a, c, d, search, _sel, _ = calculate(p, 200 if synthetic else 2000)
    for file, frame in [
        ("A_risk_at_confirmation", a),
        ("B_lookup", b),
        ("C_warnings", c),
        ("D_fixed_threshold", d),
        ("training_threshold_search", search),
    ]:
        frame.to_csv(output / f"Figure5_{file}.csv", index=False)
    roles = list(COHORTS)
    names = dict(zip(roles, ["Training", "Internal", "External"]))
    g = [a[a.period == s] for s in ["0–2 years", ">2–5 years"]]
    v = [100 * t.confirmation_probability.values for t in g]
    pa = pd.DataFrame(
        {
            "period": np.repeat(["0–2", ">2–5"], [len(i) for i in v]),
            "risk_pct": np.concatenate([np.sort(y) for y in v]),
        }
    )
    pb = pd.DataFrame(
        {
            "cohort": b.cohort.map(names),
            "year": b.horizon_years,
            "threshold_pct": 100 * b.threshold,
            "n": b.n_selected,
            "km_pct": 100 * b.km,
        }
    )
    p = p.set_index("case_id")
    p["t"] = p.followup_current_days / 365.25
    p["t1"] = p.early_days / 365.25
    mu = p.filter(regex=r"^aft_log_time_\d+$")

    def risk(k, yrs):
        z = (mu.loc[k].values[None, :] - np.log(np.atleast_1d(yrs))[:, None]) / p.at[k, "aft_scale"]
        return 1 - ndtr(z).mean(axis=1) ** p.at[k, "hazard_multiplier"]

    leads = []
    for role in roles[1:]:
        sub = c[c.role == role]
        for i, row in enumerate(sub.sort_values("lead_months").itertuples(index=False)):
            k = row.case_id
            t = p.at[k, "t"]
            months = np.linspace(max(-36, 12 * (p.at[k, "t1"] - t)), 0, 201)
            if row.warned_before_confirmation:
                months = np.unique(np.r_[months, -row.lead_months])
            vals = risk(k, t + months / 12) * 100
            leads.append(
                pd.DataFrame(
                    {
                        "cohort": names[role],
                        "curve": i + 1,
                        "month": months,
                        "risk_pct": vals,
                        "warning": (months == -row.lead_months).astype(int),
                    }
                )
            )
    pc = pd.concat(leads)
    pd_ = pd.DataFrame(
        {
            "cohort": d.cohort.map(names),
            "metric": d.metric,
            "estimate_pct": d.estimate * 100,
            "lower_pct": d.lower * 100,
            "upper_pct": d.upper * 100,
        }
    )
    for k, frame in zip("abcd", [pa, pb, pc, pd_]):
        frame.to_csv(output / f"Figure5_{k}.csv", index=False, float_format="%.12g")


ink = "#1C2931"
blue = "#176993"
rust = "#AE482D"
slate = "#525F6A"
grid = "#DFE5E9"
cohorts = ("Training", "Internal", "External")
cols = (slate, blue, rust)
marks = ("o", "s", "D")
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.hashsalt": "fig5-progression",
        "figure.dpi": 200,
        "savefig.dpi": 600,
        "font.size": 7.2,
        "axes.labelsize": 7.6,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.72,
        "axes.labelcolor": ink,
        "axes.edgecolor": ink,
        "text.color": ink,
        "text.hinting": "none",
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.major.size": 2.45,
        "ytick.major.size": 2.45,
        "xtick.major.width": 0.68,
        "ytick.major.width": 0.68,
        "xtick.major.pad": 2.25,
        "ytick.major.pad": 2.25,
        "axes.labelpad": 2.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "path.simplify": False,
        "lines.solid_capstyle": "butt",
        "axes.unicode_minus": True,
        "grid.color": grid,
        "grid.linewidth": 0.45,
    }
)
# Physical layout in points. Panels in the same row share the same plot height.
W, H = 518.4, 417.6
MARGIN, GAP = 5.0, 15.0
PW = (W - 2 * MARGIN - GAP) / 2
LEFT, RIGHT = MARGIN, MARGIN + PW + GAP
PAD = 35.5
AW, PH = PW - PAD, 121.5
TOP, BOTTOM = 33, 213


def render(inputs, table_dir, out, synthetic, full):
    panels(inputs, table_dir, synthetic)
    fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")

    def table(panel):
        return pd.read_csv(table_dir / ("Figure5_" + panel + ".csv"))

    def axis(x, y, w, h):
        return fig.add_axes((x / W, 1 - (y + h) / H, w / W, h / H))

    def label(x, y, s, fs=7.2, weight="normal", col=ink, align="center", **kw):
        return fig.text(
            x / W,
            1 - y / H,
            s,
            fontsize=fs,
            color=col,
            weight=weight,
            ha=align,
            va="center",
            **kw,
        )

    def mark(x, y, c, m, size):
        fig.add_artist(
            Line2D(
                [x / W],
                [1 - y / H],
                transform=fig.transFigure,
                marker=m,
                ls="none",
                mec="none",
                mfc=c,
                ms=size,
                clip_on=False,
            )
        )

    # The third threshold in the unsorted lookup is estimated from training data.
    b = table("b")
    selected = b.threshold_pct.iloc[18]
    label(
        LEFT,
        11.6,
        "Progression risk and timing of model warnings after GKRS",
        11.4,
        "bold",
        "#253640",
        "left",
    )
    titles = (
        "Predicted risk at MRI confirmation",
        "Observed progression by predicted risk",
        "Warnings before MRI confirmation",
        f"Performance at the fixed {selected:.1f}% threshold",
    )
    for i, title in enumerate(titles):
        x, y = (LEFT, RIGHT)[i % 2], (TOP, BOTTOM)[i // 2]
        label(x, y, "ABCD"[i], 10.55, "bold", "#141E24", "left")
        label(x + 15, y + 0.22, title, 8.95, "bold", "#253640", "left")

    # A. Distribute points horizontally only. Keep the observed vertical coordinates.
    a = table("a")
    va = [a.loc[a.period.eq(s), "risk_pct"].values for s in ["0–2", ">2–5"]]
    assert all(len(v) > 0 for v in va)
    pv = mannwhitneyu(*va, alternative="two-sided").pvalue
    ax = axis(LEFT + PAD, TOP + 17, AW, PH)
    ax.set(xlim=(0.525, 2.625), ylim=(-2.8, 107), yticks=range(0, 101, 25))
    ax.set_ylabel("Predicted risk at confirmation (%)")
    ax.set_xlabel("Time to MRI-confirmed progression (years)")
    for val in [0, 25, 50, 75]:
        ax.axhline(val, lw=0.45, color=grid, zorder=0)
    ax.boxplot(
        va,
        positions=[1, 2],
        widths=0.43,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#E7EFF4", "edgecolor": "#314D5D", "lw": 0.85},
        whiskerprops={"color": "#314D5D", "lw": 0.85},
        capprops={"color": "#314D5D", "lw": 0.85},
        medianprops={"color": "#162D3A", "lw": 1.18, "zorder": 4},
    )
    ax.set_xticks([1, 2], [f"0–2 (n={len(va[0])})", f">2–5 (n={len(va[1])})"])

    def beeswarm(vals):
        # The available horizontal width is bounded by the box edges.
        pitch = 3.28
        span = AW / 2.1
        yp = vals * PH / 109.8
        rng = np.random.default_rng(442 + len(vals))
        coords = []
        for y in yp:
            neighbours = [(xx, yy) for xx, yy in coords if abs(yy - y) < pitch]
            target = rng.uniform(-0.145, 0.145) * span
            candidates = [target, 0.0, -0.193 * span, 0.193 * span]
            for xx, yy in neighbours:
                dd = np.sqrt(max(0, pitch**2 - (y - yy) ** 2))
                candidates.extend([xx - dd, xx + dd])
            valid = [
                x
                for x in candidates
                if abs(x) < 0.2 * span
                and all((x - xx) ** 2 + (y - yy) ** 2 >= pitch**2 - 1e-6 for xx, yy in neighbours)
            ]
            if not valid:
                xs = np.linspace(-0.195 * span, 0.195 * span, 150)
                x = xs[
                    np.argmax(
                        np.min([(xs - xx) ** 2 + (y - yy) ** 2 for xx, yy in neighbours], axis=0)
                    )
                ]
            else:
                x = min(valid, key=lambda u: abs(u - target))
            coords.append((x, y))
        return np.array([x / span for x, y in coords])

    for i, v in enumerate(va, 1):
        ax.scatter(
            i + beeswarm(v),
            v,
            s=10.35,
            c="#34799F",
            edgecolors="white",
            linewidths=0.32,
            alpha=0.88,
            zorder=3,
        )
        ax.plot(i + 0.276, v.mean(), marker="D", ms=3.85, mfc=ink, mec="none", ls="none", zorder=5)
        ax.text(
            i + 0.339,
            v.mean(),
            f"{v.mean():.1f}%",
            fontsize=7.2,
            ha="left",
            va="center",
            weight="bold",
        )
    ax.plot([1, 1, 2, 2], [95, 97.5, 97.5, 95], c=ink, lw=0.69, zorder=5)
    ax.text(
        1.5,
        102.4,
        "P<0.001" if pv < 0.001 else f"P={pv:.3f}",
        ha="center",
        va="center",
        fontsize=7.2,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7},
    )

    # B. Plot every cell as a vector rectangle and select foreground contrast by luminance.
    b = b.sort_values("threshold_pct", kind="stable").reset_index(drop=True)
    rows = b.threshold_pct.iloc[::9].to_numpy()
    selected_row = int(np.flatnonzero(rows == selected)[0])
    assert len(b) == 54
    cmap = LinearSegmentedColormap.from_list(
        "observed",
        [
            (0, "#FFFAF7"),
            (0.25, "#FBE9DE"),
            (0.45, "#F3BA9F"),
            (0.60, "#E48868"),
            (0.75, "#B9442F"),
            (1, "#74172A"),
        ],
        N=512,
    )
    bx, by, bw, bh = RIGHT + PAD, TOP + 37, AW, PH
    ax = axis(bx, by, bw, bh)
    ax.set(xlim=(0, 9), ylim=(6, 0))
    ax.set_xticks(np.arange(9) + 0.5, ["3 y", "4 y", "5 y"] * 3)
    ax.set_yticks(
        np.arange(6) + 0.5,
        [f"≥{v:.1f}%" if synthetic and v == selected else f"≥{v:.0f}%" for v in rows],
    )
    ax.set_ylabel("Predicted risk threshold", labelpad=3)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=2.65, labelsize=7.0)
    for j, t in enumerate(["Training", "Internal validation", "External validation"]):
        label(bx + bw * (j + 0.5) / 3, TOP + 17.9, t, 7.12, "bold")
    ax.get_yticklabels()[selected_row].set_color("#93371F")
    ax.get_yticklabels()[selected_row].set_weight("bold")
    contrast = []
    for i, r in enumerate(b.itertuples(index=False)):
        y, x = divmod(i, 9)
        assert r.cohort == cohorts[x // 3] and r.year == 3 + x % 3
        assert r.threshold_pct == b.threshold_pct.iloc[9 * y]
        col = (
            np.array(cmap(r.km_pct / 100)[:3])
            if np.isfinite(r.km_pct)
            else np.array([0.97, 0.97, 0.97])
        )
        lum = np.where(col < 0.04045, col / 12.92, ((col + 0.055) / 1.055) ** 2.4) @ np.array(
            [0.2126, 0.7152, 0.0722]
        )
        ratios = ((lum + 0.05) / 0.05, 1.05 / (lum + 0.05))
        fg = ["#000000", "white"][int(np.argmax(ratios))]
        contrast.append(max(ratios))
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor=col, edgecolor="none"))
        ax.text(
            x + 0.5,
            y + 0.305,
            f"{r.km_pct:.1f}%" if np.isfinite(r.km_pct) else "NA",
            fontsize=6.85,
            ha="center",
            va="center",
            color=fg,
            weight="bold",
        )
        ax.text(x + 0.5, y + 0.704, f"n={r.n}", fontsize=6.32, ha="center", va="center", color=fg)
    for i in range(1, 9):
        ax.axvline(i, color="white", lw=1.8 if i % 3 == 0 else 0.39)
    for i in range(1, 6):
        ax.axhline(i, color="white", lw=0.4)
    assert min(contrast) >= 4.5

    # C. Plot T1 model predictions over time. A warning cannot precede year 2.
    c = table("c")
    cy, ch = BOTTOM + 28, PH
    split = 16.0
    cw = (AW - split) * 0.5
    for j, x in enumerate([LEFT + PAD, LEFT + PAD + cw + split]):
        ax = axis(x, cy, cw, ch)
        subset = c[c.cohort == cohorts[j + 1]]
        color = cols[j + 1]
        label(x + cw * 0.5, BOTTOM + 16, cohorts[j + 1] + " validation", 7.35, "bold", ink)
        warned = subset[subset.warning.eq(1)]
        assert len(warned) <= subset.curve.nunique()
        for val in [20, 40, 60, 80, 100]:
            ax.axhline(val, lw=0.45, color=grid, zorder=0, clip_on=False)
        if not warned.empty:
            ax.axvline(warned.month.median(), ls=(0, (1.05, 1.55)), lw=0.92, c=color, zorder=1)
        ax.axhline(selected, ls=(0, (3.6, 2.25)), lw=0.85, c="#404B55", zorder=2)
        for _, curve in subset.groupby("curve"):
            col = color if curve.warning.any() else "#8694A0"
            ax.plot(curve.month, curve.risk_pct, c=col, lw=0.8, alpha=0.85, zorder=3)
            ax.plot(
                0,
                curve.risk_pct.iloc[-1],
                marker="D",
                ms=3.45,
                ls="none",
                mew=0.27,
                mec="white",
                mfc=col,
                zorder=5,
                clip_on=False,
            )
        ax.scatter(
            warned.month,
            warned.risk_pct,
            s=14,
            edgecolors=color,
            facecolors="white",
            linewidths=0.9,
            zorder=6,
        )
        ax.set(
            xlim=(-36, 0.7),
            ylim=(0, 100),
            xticks=np.arange(-36, 1, 12),
            yticks=np.arange(0, 101, 20),
        )
        ax.set_xticks([-30, -18, -6], minor=True)
        ax.tick_params(axis="y", labelleft=not j)
        if not j:
            ax.set_ylabel("Predicted cumulative risk (%)")
    cx = LEFT + PAD + AW * 0.5
    label(cx, cy + ch + 17.8, "Time relative to MRI confirmation (months)", 7.6)
    ky = cy + ch + 32

    def key(x, y, desc, kind):
        if kind in ("o", "D"):
            artist = Line2D(
                [x / W],
                [1 - y / H],
                transform=fig.transFigure,
                marker=kind,
                ls="none",
                mec=ink,
                mfc="white" if kind == "o" else ink,
                mew=0.9 if kind == "o" else 0,
                ms=4.2 if kind == "o" else 4.0,
                clip_on=False,
            )
        else:
            artist = Line2D(
                [(x - 6) / W, (x + 6) / W],
                [1 - y / H] * 2,
                transform=fig.transFigure,
                lw=1.12 if kind == "line" else 1.0,
                c="#8694A0" if kind == "line" else ink,
                ls="-" if kind == "line" else (0, (1.05, 1.55)),
                clip_on=False,
            )
        fig.add_artist(artist)
        label(x + (7 if kind in ("o", "D") else 10), y, desc, 6.87, "normal", ink, "left")

    key(cx - 85, ky, "Warning", "o")
    key(cx - 85, ky + 10, "MRI confirmation", "D")
    key(cx - 12, ky, "Median warning time", "dot")
    key(cx - 12, ky + 10, "No warning before confirmation", "line")

    # D. Keep the cohort key in the column headers. The symbols also identify cohorts in grayscale.
    d = table("d")
    metric_pad = 9.0
    fw = AW - 112 - metric_pad
    ax = axis(RIGHT + PAD + metric_pad, cy, fw, ch)
    ax.set(xlim=(0, 100), ylim=(4.5, -0.5), xticks=[0, 25, 50, 75, 100])
    ax.set_yticks(np.arange(5), ["Sensitivity", "Specificity", "PPV", "NPV", "Warning rate"])
    ax.set_xlabel("Estimate (%)")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3.6, labelsize=6.95)
    for j, (role, color, m, x) in enumerate(
        zip(cohorts, cols, marks, [RIGHT + PW - 92, RIGHT + PW - 55.2, RIGHT + PW - 18.4])
    ):
        sub = d[d.cohort.eq(role)]
        assert sub.metric.tolist() == [
            "Sensitivity",
            "Specificity",
            "PPV",
            "NPV",
            "Observed warning rate",
        ]
        y = np.arange(5) + (j - 1) * 0.235
        ax.hlines(y, sub.lower_pct, sub.upper_pct, color=color, lw=1.05, clip_on=False, zorder=2)
        size = [4.7, 4.2, 4.08][j]
        ax.scatter(
            sub.estimate_pct,
            y,
            s=size**2,
            c=color,
            edgecolors="white",
            linewidths=0.33,
            marker=m,
            zorder=4,
        )
        mark(x - 14.65, BOTTOM + 16, color, m, size)
        label(x + 3.4, BOTTOM + 16, role, 6.8, "bold")
        for k, val in enumerate(sub.estimate_pct):
            label(x, cy + (k + 0.5) * ch / 5, f"{val:.1f}%", 7.15, "normal", color)

    export(fig, out, 5, synthetic, full)
