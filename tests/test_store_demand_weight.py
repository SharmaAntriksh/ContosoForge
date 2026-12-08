"""Tests for per-store demand weighting in sales store-sampling (Part 1).

`sales.store_demand_weight` makes bigger / higher-revenue stores more likely
among the stores near a customer. None (default) treats all stores the same.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.facts.sales.prep.shopping import build_store_choice


class TestStoreAttraction:
    """Larger stores attract more customers of the same city."""

    def _home_weight(self, weight):
        geography = pd.DataFrame({
            "GeographyKey": [1], "Country": ["A"], "Latitude": [50.0], "Longitude": [5.0],
        })
        keys = np.array([1, 2, 3])
        return build_store_choice(
            geography, keys, dict.fromkeys(keys.tolist(), 1), None, weight,
        )["store_home_weight"][1]

    def test_attraction_tracks_the_weights(self):
        got = self._home_weight(np.array([1.0, 2.0, 4.0]))
        np.testing.assert_allclose(got / got[0], [1.0, 2.0, 4.0])

    def test_without_weights_every_store_is_equal(self):
        got = self._home_weight(None)
        np.testing.assert_allclose(got, got[0])


class TestStoreDemandWeightConfig:
    """sales.store_demand_weight is a typed sub-model: valid shapes parse and
    stay dict-accessible; typos in the two top-level keys are rejected rather
    than silently ignored."""

    def test_valid_config_parses_and_is_dict_accessible(self):
        from src.engine.config.config_schema import SalesConfig, StoreDemandWeightConfig

        s = SalesConfig.model_validate(
            {"store_demand_weight": {"by_type": {"Hypermarket": 6.0}, "revenue_class": {"A": 1.5}}}
        )
        assert isinstance(s.store_demand_weight, StoreDemandWeightConfig)
        # _load_stores reads via .get() — must keep working on the model.
        assert s.store_demand_weight.get("by_type") == {"Hypermarket": 6.0}
        assert s.store_demand_weight.get("revenue_class") == {"A": 1.5}

    def test_default_is_none(self):
        from src.engine.config.config_schema import SalesConfig

        assert SalesConfig().store_demand_weight is None

    def test_top_level_key_typo_is_rejected(self):
        from pydantic import ValidationError

        from src.engine.config.config_schema import SalesConfig

        with pytest.raises(ValidationError):
            SalesConfig.model_validate({"store_demand_weight": {"by_typ": {"Hypermarket": 6.0}}})
