# Verify corrected anomaly representations and target-free feature generation.
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from homecredit_extras.augment import deterministic_extra
from homecredit_extras.crossfit import anomaly_features, learned_regression, query_routes
from homecredit_extras.representation import DistanceRepresentation, cleaned_numeric


class ExtraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = pd.read_csv(ROOT / "input/train.csv", nrows=900)

    def test_distance_representation_excludes_ids_target_and_duplicate_missingness(self) -> None:
        representation = DistanceRepresentation().fit(self.raw.iloc[:600])
        self.assertNotIn("SK_ID_CURR", representation.columns)
        self.assertNotIn("TARGET", representation.columns)
        self.assertNotIn("FLAG_MOBIL", representation.columns)
        self.assertEqual(sum(name.startswith("AMT_REQ_CREDIT_BUREAU") for name in representation.indicators), 1)
        numeric = cleaned_numeric(self.raw)
        self.assertTrue(numeric.loc[self.raw.DAYS_EMPLOYED == 365243, "DAYS_EMPLOYED"].isna().all())
        self.assertTrue(np.isfinite(representation.transform(self.raw.iloc[600:])).all())

    def test_query_routing_is_batch_and_label_independent(self) -> None:
        expected = query_routes(self.raw, 2718)
        mutated = self.raw.copy()
        mutated["TARGET"] = 1 - mutated.TARGET
        np.testing.assert_array_equal(expected, query_routes(mutated, 2718))
        np.testing.assert_array_equal(expected[200:], query_routes(self.raw.iloc[200:], 2718))

    def test_anomaly_splits_and_calibration_are_disjoint(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "runs") as temporary:
            folder = Path(temporary)
            train, query = anomaly_features(self.raw.iloc[:600], self.raw.iloc[600:], "kmeans", folder, ROOT)
            self.assertEqual(train.shape, (600, 1))
            self.assertTrue(train.iloc[:, 0].between(0, 1).all())
            self.assertTrue(query.iloc[:, 0].between(0, 1).all())
            covered = []
            for part in range(3):
                with np.load(folder / f"part{part}/indices.npz", allow_pickle=False) as saved:
                    fit, cal, hold = (saved[key] for key in ("detector_fit_positions", "calibration_positions", "hold_positions"))
                    self.assertFalse(np.intersect1d(fit, cal).size)
                    self.assertFalse(np.intersect1d(np.concatenate([fit, cal]), hold).size)
                    covered.extend(hold.tolist())
            np.testing.assert_array_equal(np.sort(covered), np.arange(600))

    def test_learned_imputation_preserves_observed_values(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "runs") as temporary:
            train, query = learned_regression(self.raw.iloc[:600], self.raw.iloc[600:], ["EXT_SOURCE_3"], Path(temporary))
            observed = self.raw.iloc[:600].EXT_SOURCE_3.notna().to_numpy()
            np.testing.assert_array_equal(train.EXT_SOURCE_3_FILLED[observed], self.raw.iloc[:600].EXT_SOURCE_3.to_numpy()[observed])
            self.assertTrue(np.isfinite(train.to_numpy()).all())
            self.assertTrue(np.isfinite(query.to_numpy()).all())

    def test_deterministic_features_never_use_target_or_identifier(self) -> None:
        changed = self.raw.copy()
        changed["TARGET"] = 1 - changed.TARGET
        changed["SK_ID_CURR"] = np.arange(len(changed))
        for variant in ("clean_values", "ext_interactions", "family_bureau"):
            pd.testing.assert_frame_equal(deterministic_extra(self.raw, variant), deterministic_extra(changed, variant))


if __name__ == "__main__":
    unittest.main()
