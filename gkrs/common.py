"""Common input and export helpers for all figure modules."""

import matplotlib

matplotlib.use("Agg")
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .models import CUTOFF as CUT
from .models import read

COHORTS = {
    "training_oof": "Training",
    "internal": "Internal validation",
    "fixed155": "External validation",
}
MODELS = {"rad_delta": "Model 1-Delta", "rad_pre": "Model 1-Pre", "clinical_semantic": "Model 2-CS"}


def cohort(inputs):
    p = read(inputs / "patients.csv").merge(
        read(inputs / "figure4_ruler_margins.csv"), on="case_id", validate="1:1"
    )
    p["time"] = p.followup_frozen_years
    train = p.cohort.eq("training_oof")
    p["risk"] = np.exp(-p.full_fit_log_time_margin)
    ref = np.sort(p.loc[train, "risk"].to_numpy())
    idx = int(CUT * len(ref))
    threshold = float(ref[idx])
    pos = (np.arange(len(ref)) + 0.5) / len(ref)
    pos[idx] = CUT
    p.loc[train, "risk"] = np.interp(p.loc[train, "risk_percentile_delta"], pos, ref)
    p["high"] = p.risk_percentile_delta.gt(CUT).astype(int)
    p["hi"] = p.high.eq(1)
    if not p.case_id.str.startswith("SIM").all():
        np.testing.assert_array_equal(p.hi, p.risk.gt(threshold))
    return p, threshold


def stamp(fig, synthetic):
    if synthetic:
        fig.text(
            0.992,
            0.997,
            "SYNTHETIC EXAMPLE",
            ha="right",
            va="top",
            fontsize=6,
            color="#8B381B",
            weight="bold",
            bbox={"facecolor": "#FEF3E9", "edgecolor": "none", "pad": 1.4},
        )


def export(fig, out, n, synthetic, full):
    out.mkdir(exist_ok=True, parents=True)
    stamp(fig, synthetic)
    stem = out / f"Figure_{n}"
    fig.savefig(str(stem) + "_preview.png", dpi={2: 144, 3: 160, 4: 170, 5: 210}[n])
    if full:
        fig.savefig(stem.with_suffix(".pdf"), dpi=600, metadata={"CreationDate": None})
        fig.savefig(stem.with_suffix(".svg"), dpi=300, metadata={"Date": None})
        with BytesIO() as buf:
            fig.savefig(buf, format="png", dpi=600)
            buf.seek(0)
            with Image.open(buf) as im:
                im.convert("RGB").save(
                    str(stem) + "_600dpi.tiff", compression="tiff_lzw", dpi=(600, 600)
                )
    plt.close(fig)
