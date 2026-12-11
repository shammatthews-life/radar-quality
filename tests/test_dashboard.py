import importlib.util
import unittest

import numpy as np
import pandas as pd

from radar_quality.dashboard import _prepare_frame, _train_baselines


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "Install the dashboard extra.")
class DashboardTests(unittest.TestCase):
    def test_prepare_frame_parses_date_columns_without_changing_rows(self):
        source = pd.DataFrame(
            {
                "created_at": ["2024-01-01", "2024-01-02", "2024-01-03", "invalid"],
                "amount": [1, 2, 3, 4],
            }
        )

        prepared = _prepare_frame(source)

        self.assertEqual(len(prepared), 4)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(prepared["created_at"]))
        self.assertEqual(int(prepared["created_at"].isna().sum()), 1)

    def test_baselines_return_holdout_scores_and_comparison_metrics(self):
        rng = np.random.default_rng(42)
        amount = rng.normal(size=300)
        frame = pd.DataFrame(
            {
                "amount": amount,
                "channel": np.where(amount > 0, "online", "store"),
                "late": np.where(amount + rng.normal(scale=0.3, size=300) > 0, "yes", "no"),
            }
        )

        result = _train_baselines(
            frame,
            "late",
            "yes",
            ["amount", "channel"],
            None,
            10,
        )

        self.assertEqual(set(result["comparison"]["Model"]), {"Logistic Regression", "Random Forest"})
        self.assertEqual(len(result["test_scores"]), result["test_rows"])
        self.assertEqual(
            sum(
                result["metrics"][key]
                for key in ("true_positive", "false_positive", "false_negative", "true_negative")
            ),
            result["test_rows"],
        )


if __name__ == "__main__":
    unittest.main()
