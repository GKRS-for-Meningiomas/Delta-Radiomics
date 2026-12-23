"""Check figure calculations and cohort separation using synthetic data."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from gkrs.figure4 import progression
from gkrs.figure5 import calculate, km_probability, warning_metrics
from gkrs.models import (
    SETTINGS, TRAIN_ROLE, fit_state, probability, rank, read, run_models, save, transform,
)
from gkrs.simulate import simulate


class AnalysisTests(unittest.TestCase):
    def test_risk_mapping(self):
        mu = np.array([[2.0], [1.0]])
        p = probability(mu, 0.7, 1.1)
        np.testing.assert_allclose(p, progression(np.exp(-mu), np.arange(1, 6), 0.7, 1.1))
        self.assertTrue(np.all(np.diff(p, axis=1) > 0))
        self.assertTrue(np.all(p[1] > p[0]))

    def test_rank_ties(self):
        np.testing.assert_allclose(
            rank(np.array([1, 1, 2, 3]), np.array([1, 2, 3])), [0.75, 0.375, 0.125]
        )

    def test_km_censoring(self):
        t = np.array([1.0, 2.0, 3.0, 4.0])
        e = np.array([True, False, True, False])
        self.assertAlmostEqual(km_probability(t, e, 3), 0.625)
        self.assertTrue(np.isnan(km_probability(t, e, 5)))

    def test_warning_precedes_event(self):
        t = np.array([3.0, 4.0, 6.0, 7.0])
        e = np.array([True, True, False, False])
        np.testing.assert_allclose(warning_metrics(t, e, np.array([2.0, 4.0, 5.0, 8.0])), [0.5] * 5)

    def test_fold_transform(self):
        x = np.arange(20.0).reshape(10, 2)
        state = fit_state(x)
        z = transform(np.array([[np.nan, 900.0]]), state)
        self.assertTrue(np.isfinite(z).all())
        self.assertAlmostEqual(z[0, 1], transform(x, state)[-1, 1])

    def test_figure_models(self):
        features = SETTINGS["features"]
        self.assertEqual(set(features), {"rad_delta", "rad_pre", "clinical_semantic"})
        self.assertEqual(len(set(features["rad_delta"])), 14)
        self.assertEqual(len(set(features["rad_pre"])), 12)
        cs = features["clinical_semantic"]
        self.assertEqual(len(set(cs)), 12)
        self.assertEqual(sum(c.startswith(("BASE__", "CLIN__")) for c in cs), 4)
        self.assertEqual(sum(c.startswith("SEM_") for c in cs), 8)

    def test_training_outputs_unchanged_with_modified_validation_inputs(self):
        """Compare training outputs before and after changing the synthetic validation rows."""
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            simulate(data)
            outcomes = read(data / "outcomes.csv")
            features = read(data / "features.csv")
            hold = outcomes.cohort.ne(TRAIN_ROLE)
            train_ids = outcomes.loc[~hold, "case_id"]

            def fit(name):
                dest = data / name
                with contextlib.redirect_stdout(io.StringIO()):
                    run_models(data, dest, synthetic=True, threads=1)
                pred = read(dest / "predictions.csv")
                patients = read(dest / "patients.csv")
                warnings = read(dest / "warning_patients.csv").merge(
                    patients[["case_id", "early_days", "followup_current_days"]],
                    on="case_id",
                    validate="one_to_one",
                )
                search = calculate(warnings, n_boot=2)[4]
                return pred[pred.case_id.isin(train_ids)], search

            before, thresholds = fit("before")
            # Change both validation cohorts while leaving every training row intact.
            outcomes.loc[hold, "event"] = 1 - outcomes.loc[hold, "event"]
            outcomes.loc[hold, "followup_frozen_years"] += 1
            outcomes.loc[hold, "followup_current_days"] += 365
            cols = features.columns.drop("case_id")
            features.loc[hold, cols] = -features.loc[hold, cols]
            save(outcomes, data / "outcomes.csv")
            save(features, data / "features.csv")
            after, repeated = fit("after")
            self.assertEqual(len(before), 3 * len(train_ids))
            self.assertTrue(before.equals(after), "Training OOF predictions changed")
            self.assertTrue(thresholds.equals(repeated), "Warning threshold search changed")
            for name in ("delta.json", "delta.ubj"):
                self.assertTrue(
                    (data / "before" / name).read_bytes() == (data / "after" / name).read_bytes(),
                    f"Fitted model or parameters changed in {name}",
                )

    def test_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            simulate(p)
            a, b = read(p / "outcomes.csv"), read(p / "features.csv")
            self.assertEqual(
                a.cohort.value_counts().to_dict(),
                {"training_oof": 371, "internal": 93, "fixed155": 155},
            )
            self.assertTrue(a.case_id.equals(b.case_id))
            self.assertTrue(a.case_id.str.startswith("SIM").all())
            self.assertTrue((a.early_days < a.followup_current_days).all())


if __name__ == "__main__":
    unittest.main()
