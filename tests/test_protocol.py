# Check leakage boundaries, historical feature equivalence, and saved-state replay.
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "baseline/source"))

from homecredit_v8.evaluation import auc_influence, paired_comparison
from homecredit_v8.features import ContextFeatures
from homecredit_v8.training import split_indices
from reproduction_pipeline import add_relationship_block
from screen_product_relative_context import matrices


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = pd.read_csv(ROOT / "input/train.csv", nrows=1200)

    def test_control_matches_historical_features(self) -> None:
        train, valid = self.raw.iloc[:900].reset_index(drop=True), self.raw.iloc[900:].reset_index(drop=True)
        historical_train, historical_valid = matrices(train, valid)
        transformer = ContextFeatures()
        actual = [transformer.fit_transform(train), transformer.transform(valid)]
        for legacy, current in zip([historical_train, historical_valid], actual):
            legacy = add_relationship_block(legacy, "age_event_timing").rename(columns={"AGE_AT_FINAL_PAYMENT": "AGE_PLUS_TERM_INDEX"})
            pd.testing.assert_frame_equal(legacy, current, check_dtype=False, atol=1e-10, rtol=1e-10)

    def test_validation_and_labels_cannot_change_fit(self) -> None:
        train, valid = self.raw.iloc[:900].copy(), self.raw.iloc[900:].copy()
        transformer = ContextFeatures(stable_peers=True)
        expected = transformer.fit_transform(train)
        state = json.dumps(transformer.state, sort_keys=True)
        valid["AMT_CREDIT"] = 1e12
        valid["NAME_INCOME_TYPE"] = "UNSEEN_CATEGORY"
        transformed = transformer.transform(valid)
        self.assertEqual(state, json.dumps(transformer.state, sort_keys=True))
        self.assertTrue((transformed.NAME_INCOME_TYPE == "__MISSING__").all())
        train["TARGET"] = 1 - train.TARGET
        train["SK_ID_CURR"] = np.arange(len(train))
        pd.testing.assert_frame_equal(expected, ContextFeatures(stable_peers=True).fit_transform(train))

    def test_saved_state_replays_and_unknown_peers_are_finite(self) -> None:
        transformer = ContextFeatures(stable_peers=True)
        transformer.fit(self.raw.iloc[:900])
        valid = self.raw.iloc[900:].copy()
        valid["OCCUPATION_TYPE"] = "UNSEEN_OCCUPATION"
        valid["ORGANIZATION_TYPE"] = "UNSEEN_ORGANIZATION"
        expected = transformer.transform(valid)
        restored = ContextFeatures(stable_peers=True)
        restored.state = json.loads(json.dumps(transformer.state, allow_nan=False))
        pd.testing.assert_frame_equal(expected, restored.transform(valid))
        peers = expected.filter(regex="PRODUCT_PEER_OCCUPATION_ORG.*MEAN|PRODUCT_PEER_OCCUPATION_ORG.*ZSCORE")
        self.assertTrue(np.isfinite(peers.to_numpy()).all())

    def test_stable_peer_mean_excludes_own_value_and_prior(self) -> None:
        raw = self.raw.iloc[:900].copy()
        first = ContextFeatures(stable_peers=True).fit_transform(raw)
        raw.loc[raw.index[0], "AMT_CREDIT"] *= 10
        second = ContextFeatures(stable_peers=True).fit_transform(raw)
        columns = first.filter(regex="PRODUCT_PEER_.*CREDIT_TERM_MEAN").columns
        np.testing.assert_allclose(first.loc[0, columns].to_numpy(float), second.loc[0, columns].to_numpy(float), rtol=1e-10)

    def test_nested_indices_exclude_outer_rows(self) -> None:
        config = json.loads((ROOT / "configs/p1.json").read_text())
        seen = np.zeros(len(self.raw), dtype=int)
        for train, valid, inner_train, inner_valid in split_indices(self.raw.TARGET.to_numpy(), 0, config):
            np.testing.assert_array_equal(np.sort(np.concatenate([inner_train, inner_valid])), train)
            self.assertFalse(np.intersect1d(valid, np.concatenate([inner_train, inner_valid])).size)
            seen[valid] += 1
        self.assertTrue((seen == 1).all())

    def test_paired_auc_handles_ties(self) -> None:
        target = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        prediction = np.array([.2, .2, .3, .6, .5, .4, .1, .7])
        positive, negative = auc_influence(target, prediction)
        self.assertAlmostEqual(positive.mean(), roc_auc_score(target, prediction))
        self.assertAlmostEqual(negative.mean(), roc_auc_score(target, prediction))
        report = paired_comparison(target, prediction, prediction, np.repeat([1, 2], 4))
        self.assertEqual(report["paired_delong_95_interval"], [0., 0.])


if __name__ == "__main__":
    unittest.main()
