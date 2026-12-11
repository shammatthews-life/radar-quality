import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd

from radar_quality import (
    aggregate_coordinates,
    clean_dataset,
    count_duplicate_rows,
    correlation_matrix,
    geographic_grid,
    profile_column,
    profile_dataset,
    profile_dataframe,
    profile,
    render_profile_report,
    write_profile_report,
)


class DataQualityTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.source = Path(self.temporary_directory.name) / "sample.csv"
        pd.DataFrame(
            {
                "amount": [1.0, 2.0, 10.0, 10.0, 3.0],
                "channel": [" Retail ", "   ", "online", "online", None],
            }
        ).to_csv(self.source, index=False)

    def test_profile_reports_nulls_blanks_types_and_numeric_statistics(self):
        report = profile_dataset(self.source)
        columns = report["profile"].set_index("column")

        self.assertEqual(report["rows"], 5)
        self.assertEqual(report["columns"], 2)
        self.assertEqual(int(columns.loc["channel", "nulls"]), 1)
        self.assertEqual(int(columns.loc["channel", "blanks"]), 1)
        self.assertEqual(columns.loc["amount", "dtype"], "DOUBLE")
        self.assertAlmostEqual(float(columns.loc["amount", "median"]), 3.0)

    def test_column_detail_and_exact_duplicate_count(self):
        self.assertEqual(count_duplicate_rows(self.source), 1)
        detail = profile_column(self.source, "channel")
        numeric_detail = profile_column(self.source, "amount")

        self.assertEqual(detail["kind"], "categorical")
        self.assertAlmostEqual(detail["dominant_share"], 200 / 3)
        self.assertIn("(blank)", detail["distribution"]["value"].tolist())
        self.assertEqual(numeric_detail["kind"], "numeric")
        self.assertGreater(len(numeric_detail["sample"]), 0)

    def test_parquet_and_excel_inputs(self):
        parquet = Path(self.temporary_directory.name) / "sample.parquet"
        workbook = Path(self.temporary_directory.name) / "sample.xlsx"
        with duckdb.connect() as connection:
            connection.from_csv_auto(str(self.source)).to_parquet(str(parquet))
        pd.read_csv(self.source).to_excel(workbook, index=False)

        self.assertEqual(profile_dataset(parquet)["rows"], 5)
        self.assertEqual(profile_dataset(workbook)["rows"], 5)

    def test_numeric_correlations_are_computed_in_duckdb(self):
        frame = pd.read_csv(self.source)
        frame["scaled_amount"] = frame["amount"] * 2
        correlated = Path(self.temporary_directory.name) / "correlated.csv"
        frame.to_csv(correlated, index=False)

        matrix, omitted = correlation_matrix(correlated)

        self.assertEqual(omitted, 0)
        self.assertAlmostEqual(matrix.loc["amount", "scaled_amount"], 1.0, places=6)

    def test_cleaning_is_opt_in_and_keeps_source_unchanged(self):
        output = Path(self.temporary_directory.name) / "cleaned.csv"
        result = clean_dataset(
            self.source,
            output,
            trim_text=True,
            blanks_to_null=True,
            drop_duplicates=True,
        )
        cleaned = pd.read_csv(output)
        original = pd.read_csv(self.source)

        self.assertEqual(result["rows_before"], 5)
        self.assertEqual(result["rows_after"], 4)
        self.assertEqual(len(original), 5)
        self.assertIn("Retail", cleaned["channel"].dropna().tolist())
        self.assertEqual(int(cleaned["channel"].isna().sum()), 2)

    def test_cleaning_can_write_parquet(self):
        output = Path(self.temporary_directory.name) / "cleaned.parquet"
        result = clean_dataset(
            self.source,
            output,
            trim_text=False,
            blanks_to_null=True,
            drop_duplicates=True,
        )

        self.assertEqual(result["rows_after"], 4)
        self.assertEqual(profile_dataset(output)["rows"], 4)

    def test_numeric_columns_report_negative_and_zero_counts(self):
        frame = pd.DataFrame({"value": [-2, 0, 3]})
        source = Path(self.temporary_directory.name) / "signed.csv"
        frame.to_csv(source, index=False)

        report = profile_dataset(source)

        self.assertEqual(int(report["profile"].loc[0, "negative"]), 1)
        self.assertEqual(int(report["profile"].loc[0, "zero"]), 1)

    def test_geographic_grid_aggregates_valid_coordinate_cells(self):
        frame = pd.DataFrame(
            {
                "lat": [-23.5505, -23.5506, 91.0, None],
                "lon": [-46.6333, -46.6332, -46.0, -46.0],
            }
        )

        grid = geographic_grid(frame, "lat", "lon", precision=2, max_cells=10)

        self.assertEqual(len(grid), 1)
        self.assertEqual(int(grid.loc[0, "observations"]), 2)
        self.assertAlmostEqual(float(grid.loc[0, "latitude"]), -23.55)
        self.assertAlmostEqual(float(grid.loc[0, "longitude"]), -46.63)

    def test_dashboard_coordinate_aggregation_rounds_and_counts_cells(self):
        frame = pd.DataFrame(
            {
                "lat": [-23.5505, -23.5510, 100.0],
                "lon": [-46.6333, -46.6331, 200.0],
                "late": ["yes", "no", "yes"],
                "score": [0.8, 0.2, 0.99],
            }
        )

        cells = aggregate_coordinates(
            frame,
            "lat",
            "lon",
            precision=2,
            target_column="late",
            positive_value="yes",
            score_column="score",
        )

        self.assertEqual(len(cells), 1)
        self.assertEqual(int(cells.loc[0, "observations"]), 2)
        self.assertAlmostEqual(float(cells.loc[0, "positive_rate"]), 0.5)
        self.assertAlmostEqual(float(cells.loc[0, "average_score"]), 0.5)

    def test_high_cardinality_categories_skip_unhelpful_frequency_breakdown(self):
        source = Path(self.temporary_directory.name) / "ids.csv"
        pd.DataFrame({"customer_id": [f"id-{index}" for index in range(100)]}).to_csv(
            source, index=False
        )

        detail = profile_column(source, "customer_id")

        self.assertEqual(detail["kind"], "high_cardinality")
        self.assertGreaterEqual(detail["unique_pct"], 95)

    def test_profile_report_is_standalone_and_does_not_embed_source_rows(self):
        report = profile_dataset(self.source)
        html = render_profile_report(report)
        output = Path(self.temporary_directory.name) / "report.html"

        written = write_profile_report(report, output)

        self.assertIn("Data quality report", html)
        self.assertIn("Not checked", html)
        self.assertIn("Executive overview", html)
        self.assertIn("Data health checks", html)
        self.assertIn("Column explorer", html)
        self.assertIn("Relationships & numeric profile", html)
        self.assertIn("column-search", html)
        self.assertIn("radar-quality-missingness-overview", html)
        self.assertIn("radar-quality-missingness-health", html)
        self.assertNotIn("Retail", html)
        self.assertEqual(written, output.resolve())
        self.assertEqual(written.read_text(encoding="utf-8"), html)

    def test_html_report_handles_categorical_only_data_without_correlations(self):
        report = profile(
            pd.DataFrame({"region": ["north", "south", "north"]}),
            include_correlations=False,
        )

        html = report.to_html()

        self.assertIn("No numeric fields in this dataset", html)
        self.assertIn("No pairwise correlation chart available", html)
        self.assertIn("Column explorer", html)

    def test_public_report_api_profiles_dataframes_and_exports_html_and_json(self):
        frame = pd.read_csv(self.source)
        frame["scaled_amount"] = frame["amount"] * 2
        report = profile(frame, title="Order quality")

        self.assertEqual(report.summary["rows"], 5)
        self.assertAlmostEqual(report.summary["completeness_pct"], 100 * 13 / 15)
        self.assertEqual(count_duplicate_rows(frame), 1)
        self.assertEqual(profile_column(frame, "channel")["kind"], "categorical")
        self.assertEqual(profile_dataframe(frame)["rows"], 5)

        html = report.to_html()
        json_text = report.to_json()
        self.assertIn("Order quality", html)
        self.assertIn("plotly.js", html)
        self.assertIn("Pearson correlation matrix", html)
        self.assertNotIn("Retail", html)
        self.assertNotIn("Retail", json_text)
        self.assertNotIn('"preview"', json_text)

        html_path = report.to_file(
            Path(self.temporary_directory.name) / "nested" / "report.html"
        )
        json_path = report.to_file(
            Path(self.temporary_directory.name) / "nested" / "report.json"
        )
        self.assertEqual(html_path.read_text(encoding="utf-8"), html)
        self.assertEqual(json_path.read_text(encoding="utf-8"), json_text)

    def test_public_report_api_accepts_a_supported_file(self):
        report = profile(self.source, include_correlations=False)

        self.assertEqual(report.summary["rows"], 5)
        self.assertEqual(report.data["format"], "csv")
        self.assertIsNone(report.data.get("correlations"))


if __name__ == "__main__":
    unittest.main()
