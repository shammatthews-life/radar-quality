import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from radar_quality import generate_dashboard_report


class DashboardReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def sample_frame(self):
        rows = np.arange(120)
        frame = pd.DataFrame(
            {
                "order_id": [f"order-{row:03d}" for row in rows],
                "order_purchase_timestamp": pd.date_range(
                    "2024-01-01", periods=len(rows), freq="D"
                ),
                "amount": rows.astype(float) + 10,
                "segment": np.where(rows % 2, "north", "south"),
                "late_delivery": (rows % 5 == 0).astype(int),
                "customer_latitude": 20 + rows / 100,
                "customer_longitude": 70 + rows / 100,
            }
        )
        frame.loc[2, "segment"] = None
        frame.loc[3, "amount"] = np.nan
        frame.loc[4, "late_delivery"] = np.nan
        return frame

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "Install the report extra.")
    def test_generates_six_page_html_report_from_a_local_file(self):
        source = self.root / "orders.csv"
        output = self.root / "reports" / "delivery-risk.html"
        self.sample_frame().to_csv(source, index=False)

        generated = generate_dashboard_report(
            source,
            output,
            title="Delivery risk",
            target_column="late_delivery",
            positive_value=1,
            date_column="order_purchase_timestamp",
            latitude_column="customer_latitude",
            longitude_column="customer_longitude",
            model_features=["amount", "segment"],
            check_duplicates=True,
        )

        html = generated.read_text(encoding="utf-8")
        for page in (
            "Operations overview",
            "Risk queue",
            "Model lab",
            "Locations &amp; drivers",
            "Analyst workbench",
            "Data Quality Studio",
        ):
            self.assertIn(page, html)
        self.assertIn("Plotly.newPlot", html)
        self.assertIn("order-", html)
        self.assertIn("Numeric relationships", html)
        self.assertEqual(generated, output.resolve())

    def test_report_can_exclude_queue_rows_and_model_training(self):
        output = self.root / "quality-only-signals.html"
        report = generate_dashboard_report(
            self.sample_frame(),
            output,
            target_column="late_delivery",
            positive_value=1,
            model_features=[],
            include_queue_records=False,
        )

        html = report.read_text(encoding="utf-8")
        self.assertIn("include_queue_records=True", html)
        self.assertIn("at least one prediction-time feature", html)
        self.assertNotIn("order-000", html)

    def test_output_must_not_overwrite_source_data(self):
        source = self.root / "orders.html"
        source.write_text("existing report", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "must not overwrite"):
            generate_dashboard_report(source, source)


if __name__ == "__main__":
    unittest.main()
